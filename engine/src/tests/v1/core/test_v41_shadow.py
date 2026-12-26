# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SHADOW without a card.

The search is compared with a plain one that tries every place. The rest runs the real scheduler with the engine's queue of two
steps and two played boards. The boards read nothing but the steps they are sent and the results the last one leaves, as the
workers do. A chat's true text is fixed beforehand: whatever is guessed, copied, run ahead or dropped, every chat must end up
with that text, and a round may only count as run already where both boards hold it, on the same six tokens."""

import pickle
import random
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.utils.hashing import sha256
from vllm.v1 import v41_shadow as shadow
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import v41_multi_seq as m
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.token_i32 import ChainCache

from .utils import EOS_TOKEN_ID, create_scheduler

CHUNK, DEAD = 4092, 129279
SIX = shadow.ROUND
STOP = 150  # quoting() has no word under 200
RING = ("lo", "end", "snap_lo", "snap_end")


# -- the search ----------------------------------------------------------------------------------------------------------------
def plain_search(words, last):
    """goes_on, by its own words: of all earlier places the one with the longest run alike (REACH at most), the latest of them,
    and that length."""
    best, where = 0, None
    for end in range(1, last):
        alike = 0
        while alike < min(end, shadow.REACH) and words[end - 1 - alike] == words[last - 1 - alike]:
            alike += 1
        if alike >= max(best, shadow.LEAST):
            best, where = alike, end
    return None if where is None else (where, best)


@pytest.mark.parametrize("letters", [1, 2, 3, 7])
def test_the_search_finds_what_a_plain_one_finds(letters):
    rng = np.random.default_rng(letters)
    found = 0
    for length in [*range(0, 30), *rng.integers(30, 260, 200)]:
        words = rng.integers(0, letters, length + 5).astype(np.int32)
        if length > 90 and length % 3 == 0:  # a long passage once more: longer than REACH
            words[length - 80 : length] = words[2:82].copy()
        place = shadow.goes_on(words, int(length))
        assert place == plain_search(words.tolist(), int(length))
        found += place is not None
    assert found


def test_a_copy_is_what_followed_and_runs_on_into_itself():
    text = shadow.Text([*range(100, 130)])
    text.extend(30, shadow.tokens([1, 2, 3]))
    assert text.copy(shadow.tokens([4, 5, 6, 7, 8]), DEAD) is None  # nothing like it before
    text = shadow.Text([50, *range(100, 130), 60, 100, 101])  # the round's token is 101
    copy = text.copy(shadow.tokens([102, 103, 104, 105, 106]), DEAD)
    assert copy.words.tolist() == [*range(107, 113)] and copy.alike == 7
    # The same with a word that is none, among the guesses and among what would be copied.
    assert text.copy(shadow.tokens([102, 103, DEAD, 105, 106]), DEAD) is None
    text = shadow.Text([1, 2, 3, 4, 5, 6, 7, DEAD, 9, 1])
    assert text.copy(shadow.tokens([2, 3, 4, 5, 6]), DEAD) is None
    # A text that repeats itself with a period of three: the copy ends in words it has itself just given.
    text = shadow.Text([9, 8, 7] * 4)
    assert text.copy(shadow.tokens([9, 8, 7, 9, 8]), DEAD).words.tolist() == [7, 9, 8, 7, 9, 8]
    assert text.known == 12  # looking changes nothing


def test_a_text_grows_and_refuses_a_gap():
    rng = np.random.default_rng(3)
    truth = rng.integers(0, 5, 60_000).astype(np.int32)
    text = shadow.Text(truth[:10].tolist())
    while text.known < len(truth) - 10:
        begins, more = text.known, int(rng.integers(1, 4000))
        text.extend(begins, truth[begins : begins + more])
        at = text.known
        guesses = truth[at : at + 5]
        if len(guesses) == 5:
            whole = np.concatenate([truth[: at + 5], np.zeros(6, np.int32)])
            copy = text.copy(guesses, DEAD)
            if at < 1500:
                place = plain_search(whole.tolist(), at + 5)
                assert (copy is None) == (place is None)
                assert copy is None or copy.words[0] == whole[place[0]]
        np.testing.assert_array_equal(text._words[: text.known], truth[: text.known])
    for begins in (text.known - 1, text.known + 1):
        with pytest.raises(RuntimeError, match="the text here ends"):
            text.extend(begins, truth[:3])


def test_a_hit_is_six_kept_tokens_and_the_copy_s_first():
    copy = shadow.Copy(shadow.tokens([5, 6, 7, 8, 9, 10]), 3)
    assert shadow.judged(None, 6, 5) is shadow.Answer.NONE
    assert shadow.judged(copy, 6, 5) is shadow.Answer.HIT
    assert shadow.judged(copy, 6, 6) is shadow.Answer.MISS
    assert shadow.judged(copy, 5, 5) is shadow.Answer.MISS


def test_a_step_that_was_to_be_run_ahead_and_is_not_there_stops_the_worker():
    side = shadow.Side(DEAD)
    side.started("a", [1, 2, 3] * 10)
    with pytest.raises(RuntimeError, match="none stands here"):
        side.taken(begun=True)
    side.runs(shadow.Offer("a", 30, 30, shadow.tokens([1])), None)
    for go in (shadow.Go("a", 31), shadow.Go("b", 30)):
        with pytest.raises(RuntimeError, match="behind"):
            side.ahead(go, lambda: shadow.tokens([2, 3, 1, 2, 3]))
    side.stands = side.ahead(shadow.Go("a", 30), lambda: shadow.tokens([2, 3, 1, 2, 3]))
    assert side.stands.at == 36 and side.stands.words.tolist() == [1, 2, 3, 1, 2, 3]
    with pytest.raises(RuntimeError, match="stands"):
        side.ahead(shadow.Go("a", 30), lambda: shadow.tokens([2, 3, 1, 2, 3]))


@pytest.mark.parametrize(
    "rule",
    [
        dict(presence_penalty=0.5), dict(frequency_penalty=-0.5), dict(repetition_penalty=1.1), dict(min_tokens=3),
        dict(logit_bias={5: 1.0}), dict(allowed_token_ids=[4, 5]), dict(bad_words=["no"]), dict(thinking_token_budget=100),
        dict(structured_outputs=StructuredOutputsParams(json_object=True)),
    ],
)  # fmt: skip
def test_rules_that_look_beyond_a_token_s_own_row_have_no_shadow(rule):
    assert shadow.plain(SamplingParams()) and shadow.plain(SamplingParams(temperature=0.6, top_p=0.95, top_k=20, seed=5, logprobs=3))
    assert not shadow.plain(SamplingParams(**rule)) and not shadow.plain(None)


# -- the real scheduler and two played boards --------------------------------------------------------------------------------------
def quoting(rng, length, phrases=6, own=0.35):
    """A text that says some of its phrases again and again, with words of its own in between."""
    said = [rng.integers(200, 60_000, int(rng.integers(12, 60))) for _ in range(phrases)]
    parts, total = [], 0
    while total < length:
        part = rng.integers(200, 60_000, int(rng.integers(1, 12))) if rng.random() < own else said[int(rng.integers(phrases))]
        parts.append(part)
        total += len(part)
    return np.concatenate(parts)[:length].astype(np.int32)


class Played:
    """One board. ``results``: what the last board has left, by turn: [five guesses]."""

    def __init__(self, results, last, slots):
        self.side, self.results, self.last = shadow.Side(DEAD), results, last
        self.rings = [m.RingTrack(3072, None, m.rounds_ahead()) for _ in range(slots)]
        self.turn = 0

    def execute(self, out, prompt):
        """Returns the six tokens a round had been run on, or None."""
        side, cached = self.side, out.scheduled_cached_reqs
        for request in out.finished_req_ids | (out.preempted_req_ids or set()):
            side.gone(request)
        for new in out.scheduled_new_reqs:
            side.started(new.req_id, new.prefill_token_ids)
            self.rings[out.v41_slots[new.req_id]].start(new.num_computed_tokens)
        if not out.num_scheduled_tokens:
            if out.v41_shadow is not None:
                assert isinstance(out.v41_shadow, shadow.Go)
                self.ahead(out.v41_shadow)
            return None
        ((request, count),) = out.num_scheduled_tokens.items()
        at = {**{n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}, **dict(zip(cached.req_ids, cached.num_computed_tokens))}[request]
        stood = side.taken(out.v41_begun)
        assert not out.v41_begun or (stood.request, stood.at, count) == (request, at, SIX)
        side.runs(out.v41_shadow, stood if out.v41_begun else None)
        slot = out.v41_slots[request]
        self.rings[slot].forward(at, count, prompt)
        self.turn, self.slot = len(self.results), slot  # the result before this round
        return stood.words if out.v41_begun else None

    def drafted(self):
        return shadow.tokens(self.results[self.turn - 1])

    def ahead(self, go):
        stands = self.side.ahead(go, self.drafted)
        if stands is None:
            return
        self.rings[self.slot].touched(stands.at + SIX)
        if not self.last or self.answer is shadow.Answer.HIT:
            self.side.stands = stands

    def sampled(self, kept, final):
        """The last board, when the round's tokens are chosen."""
        self.answer = shadow.judged(self.side.copy(self.drafted), kept, final) if self.side.offer is not None else None
        return self.answer


@dataclass
class Step:
    """What a step's rows are, for the pair of boards."""

    chat: "Chat"
    at: int
    count: int
    words: list[int] | None  # of a round: the token and the guesses it is asked to check


class PlayedPair:
    """Both boards, at once. Another pair (tests/v1/worker/test_v41_shadow_boards.py) has the workers' own code in it."""

    def __init__(self, monkeypatch, slots):
        self.results: list[list[int]] = []
        self.boards = [Played(self.results, last, slots) for last in (False, True)]

    def step(self, out, now):
        """The six tokens the step's round had been run on already, or None."""
        ran = [board.execute(pickle.loads(pickle.dumps(out)), now and now.chat.prompt) for board in self.boards]  # as the executor sends it
        assert (ran[0] is None) == (ran[1] is None) and (ran[0] is None or ran[0].tolist() == ran[1].tolist())
        self.now = now
        return ran[0]

    def chosen(self, tokens, guesses):
        """The last board gives these tokens, the drafter these guesses behind them. Returns what brings its answer."""
        name = self.now.chat.name
        answer = ModelRunnerOutput([name], {name: 0}, [tokens], None, {}, [])
        if tokens:
            answer.v41_shadow = self.boards[1].sampled(len(tokens), tokens[-1])
            self.results.append(guesses)
        for board in self.boards:
            knows_the_chat(board.side, self.now)
        return lambda: answer

    def rings(self):
        return [board.rings for board in self.boards]


def knows_the_chat(side, now):
    if (offer := side.offer) is not None:
        text = side._texts[now.chat.name]
        np.testing.assert_array_equal(text._words[: text.known], now.chat.truth[: now.at + 1])
        assert (offer.request, offer.at) == (now.chat.name, now.at)


class Chat:
    """``after``: the chat's next turn. Its prompt is that whole text and ``prompt`` tokens more, and it comes the moment the answer
    before it has ended. ``stop``: the answer ends at a stop token, which may be any token of a round, and not by its length."""

    def __init__(self, name, rng, prompt, answer, right=0.9, abort=None, params=None, after=None, stop=False):
        said = np.zeros(0, np.int32) if after is None else after.truth[: after.prompt + after.answer]
        self.after, self.stop = after, stop
        self.name, self.prompt = name, len(said) + prompt
        self.truth = np.concatenate([said, quoting(rng, prompt + answer + 40)])
        self.right, self.abort, self.answer = right, abort, answer
        self.params = params or SamplingParams(max_tokens=answer, ignore_eos=True)
        self.params.max_tokens = answer
        if stop:
            self.truth[self.prompt + answer - 1] = STOP
            self.params.stop_token_ids, self.params.max_tokens = [STOP], answer + 1000
        self.guesses = None


def serve(monkeypatch, chats, seed=0, on=True, twice=0.0, slots=4, pair=PlayedPair, look=1.0, window_blocks=0, round_ahead=False, rows=False):
    """chats: (steps sent before it arrives, Chat). The answers' texts and what was counted. ``look``: how often the boards are asked
    for their rings before a step is decided (a board that lags is brought up to date by the question). ``window_blocks``: the KV blocks
    are a window's, as in the server's scarcest pool, so many of them, and VLLM_V41_RESTING_CHAT is on. ``round_ahead``: with
    VLLM_V41_ROUND_AHEAD, by which the first board starts a next round of the drafter's guesses before its step too. ``rows``: with
    VLLM_V41_TOKEN_I32, _IDS_ONCE and _BLOCKS_I32: a request's text is one int32 row, and the workers get views of it.

    A chat that arrives, or is given up, at a whole number of steps does so behind a step with rows, and the scheduler then never says
    go. At a half (30.5) it does so behind the first empty step from there on that says go: a round may stand on both boards."""
    for knob, value in {
        m.KNOB: "1", m.DECODE_TURNS_KNOB: "16", m.PREFILL_BURST_KNOB: "2", m.PREFILL_CHUNK_KNOB: "0", m.SNAPSHOT_HIT_KNOB: "1",
        m.PROMPT_END_HOLD_KNOB: "128", "VLLM_V41_PREFILL_SKIP_ROWS": "3072", shadow.KNOB: str(int(on)),
    }.items():  # fmt: skip
        monkeypatch.setenv(knob, value)
    for knob in ("VLLM_V41_TOKEN_I32", "VLLM_V41_IDS_ONCE", "VLLM_V41_BLOCKS_I32"):
        monkeypatch.setenv(knob, str(int(rows)))
    chains = ChainCache(16) if rows else None
    monkeypatch.setattr("vllm.config.parallel.current_platform.device_count", lambda: 2)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap, device_id=0: cap == (7, 0))
    monkeypatch.setattr(current_platform, "device_type", "cuda")  # also where no driver is seen
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.multi_seq_decision", lambda config: (True, "test"))
    monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)
    monkeypatch.setattr(envs, "VLLM_V41_ROUND_AHEAD", round_ahead, raising=False)
    monkeypatch.setattr(envs, "VLLM_V41_RESTING_CHAT", bool(window_blocks), raising=False)
    monkeypatch.setattr(shadow, "require", lambda config: None)  # test_the_server_s_requirements
    window = SlidingWindowMLASpec(block_size=16, num_kv_heads=1, head_size=512, dtype=torch.float16, sliding_window=134)
    scheduler = create_scheduler(
        async_scheduling=False, pipeline_parallel_size=2, max_num_seqs=slots, num_speculative_tokens=5, max_num_batched_tokens=CHUNK,
        num_blocks=window_blocks or 60000, enable_prefix_caching=True, kv_cache_spec=window if window_blocks else None,
    )  # fmt: skip
    assert (scheduler.kv_cache_manager.resting is not None) == bool(window_blocks)
    scheduler.use_v2_model_runner, scheduler.max_model_len = True, 1 << 20
    scheduler.kv_cache_manager.max_model_len = 1 << 20
    scheduler.num_lookahead_tokens = SIX  # DSpark's: five guesses and one (VllmConfig.num_lookahead_tokens)
    assert (scheduler.v41_shadow is not None) == on
    rng = random.Random(seed)
    if twice:
        scheduler.v41_twice = SimpleNamespace(
            add=lambda request: None, step=lambda requests, rows: frozenset(rows) if rng.random() < twice else frozenset()
        )
    init_none_hash(sha256)
    hasher = get_request_block_hasher(16, sha256)
    waiting, by_name = deque(sorted((c for c in chats if c[1].after is None), key=lambda c: c[0])), {chat.name: chat for _, chat in chats}
    turns = [chat for _, chat in chats if chat.after is not None]
    boards = pair(monkeypatch, slots)
    counted = dict.fromkeys(("rounds", "offers", "copies", "hits", "begun", "went"), 0)
    texts, flight, sent, stood = {}, deque(), 0, False
    now = lambda step: sent >= step and (stood or step % 1 == 0)  # noqa: E731

    def steps(out):
        """Both boards run the step. What brings the last one's answer, if it has rows."""
        nonlocal sent
        counted["went"] += isinstance(out.v41_shadow, shadow.Go)
        if not out.num_scheduled_tokens:
            boards.step(out, None)
            return None
        sent += 1
        ((name, count),) = out.num_scheduled_tokens.items()
        chat, request = by_name[name], scheduler.requests[name]
        at, known = positions[name], request.num_tokens
        a_round = at >= chat.prompt
        words = [int(chat.truth[at]), *chat.guesses][:count] if a_round else None
        ran = boards.step(out, Step(chat, at, count, words))
        if at + count < known:
            return boards.chosen([], [0] * 5)
        kept = 1
        if a_round:
            counted["rounds"] += 1
            if out.v41_begun:
                counted["begun"] += 1
                words = ran.tolist()
                assert words[0] == chat.truth[at]
            kept = next((j for j in range(1, len(words)) if words[j] != chat.truth[at + j]), len(words))
        ends = at + kept if a_round else at + count
        tokens = chat.truth[ends + 1 - kept : ends + 1].tolist()
        # The drafter's next five, and now and then a word it has given up.
        nexts = [int(w) if rng.random() < chat.right else rng.randrange(200, 60_000) for w in chat.truth[ends + 1 : ends + 6]]
        if rng.random() < 0.1:
            first = rng.randrange(5)
            nexts[first:] = [DEAD] * (5 - first)
        chat.guesses = nexts
        return boards.chosen(tokens, nexts)

    while waiting or turns or scheduler.has_requests() or flight:
        come = [chat for chat in turns if hasattr(chat.after, "request") and chat.after.name not in scheduler.requests]
        turns = [chat for chat in turns if chat not in come]
        while waiting and (now(waiting[0][0]) or not (scheduler.has_requests() or flight or come)):
            come.append(waiting.popleft()[1])
        for chat in come:
            ids = chat.truth[: chat.prompt]
            taken = None if chains is None else chains.adopt(ids, None, True, False)[0]
            request = Request(
                request_id=chat.name, prompt_token_ids=ids.tolist() if taken is None else taken.tokens, sampling_params=chat.params,
                pooling_params=None, block_hasher=hasher, adopted=taken,
            )  # fmt: skip
            chat.params.update_from_generation_config({}, EOS_TOKEN_ID)
            scheduler.add_request(request)
            chat.request = request
        for chat in by_name.values():
            if chat.abort is not None and now(chat.abort) and chat.name in scheduler.requests:
                chat.abort = None
                scheduler.finish_requests(chat.name, RequestStatus.FINISHED_ABORTED)
                chat.aborted = True
        # One step of the engine's loop (EngineCore.step_with_batch_queue).
        if scheduler.has_requests():
            if look >= 1.0 or rng.random() < look:
                for theirs in boards.rings():  # nothing is decided on rings the boards do not have
                    for mine, its in zip(scheduler.v41_multi_seq.slots.rings, theirs, strict=True):
                        assert [getattr(mine, f) for f in RING] == [getattr(its, f) for f in RING]
            before = {name: r.num_computed_tokens for name, r in scheduler.requests.items()}
            out = scheduler.schedule()
            positions = {**before, **{n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}, **dict(zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.num_computed_tokens))}
            for new in out.scheduled_new_reqs:
                by_name[new.req_id].began = new.num_computed_tokens
                assert isinstance(new.prefill_token_ids, np.ndarray) == rows
            brings = steps(out)
            stood = isinstance(out.v41_shadow, shadow.Go)
            flight.append((out, brings))
            if brings is not None and len(flight) < 2 and rng.random() < 0.9:  # the oldest is not done yet
                continue
        elif not flight:
            continue
        out, brings = flight.popleft()
        answer = None if brings is None else brings()
        assert on or (out.v41_shadow, out.v41_begun, answer and answer.v41_shadow) == (None, False, None)
        if answer is not None:
            counted["offers"] += isinstance(out.v41_shadow, shadow.Offer)
            counted["copies"] += answer.v41_shadow in (shadow.Answer.MISS, shadow.Answer.HIT)
            counted["hits"] += answer.v41_shadow is shadow.Answer.HIT
        scheduler.update_from_output(out, answer or EMPTY_MODEL_RUNNER_OUTPUT)
        if answer is not None and answer.sampled_token_ids[0]:
            name = answer.req_ids[0]
            if name in scheduler.requests:
                scheduler.update_draft_token_ids(DraftTokenIds([name], [[1, 2, 3, 4, 5]]))
        assert sent < 60_000
    for chat in by_name.values():
        texts[chat.name] = list(chat.request.output_token_ids)
    return texts, counted, boards


def check(chats, texts):
    for _, chat in chats:
        got = texts[chat.name]
        assert got == chat.truth[chat.prompt : chat.prompt + len(got)].tolist()
        assert len(got) == chat.answer or getattr(chat, "aborted", False)


@pytest.mark.parametrize("seed", range(6))
def test_a_lone_chat_gets_its_text_and_its_shadows(monkeypatch, seed):
    chats = [(0, Chat("a-0", np.random.default_rng(seed), 700, 1500, right=0.95))]
    texts, counted, boards = serve(monkeypatch, chats, seed)
    check(chats, texts)
    assert counted["offers"] > 0.9 * counted["rounds"]  # all but the first and those at the end
    assert counted["hits"] > 0.1 * counted["rounds"]
    assert counted["begun"] == counted["hits"]  # alone, nothing comes in between: every hit is used
    assert counted["copies"] > counted["hits"]


@pytest.mark.parametrize("seed", range(6))
def test_chats_that_come_and_go_get_their_texts(monkeypatch, seed):
    """A second and a third chat come while a shadow stands, one is given up, a fourth finds a slot with an old window."""
    rng = np.random.default_rng(100 + seed)
    at = sorted(int(x) for x in rng.integers(40, 700, 5))
    chats = [(0, Chat("a-0", rng, 700, 1800, right=0.95))]
    chats += [(at[0], Chat("b-0", rng, 5000, 300)), (at[1], Chat("c-0", rng, 90, 400, abort=at[2])), (at[3], Chat("d-0", rng, 9000, 200)), (at[4], Chat("e-0", rng, 31, 250))]
    texts, counted, _ = serve(monkeypatch, chats, seed, slots=3, rows=seed >= 3)
    check(chats, texts)
    assert 0 < counted["begun"] <= counted["hits"] < counted["copies"] < counted["offers"] < counted["rounds"]


def turns_of_a_chat(rng, stop, others=True):
    """A chat of four turns, each at once behind the last, and others that write between them."""
    chats, before = [], None
    for n, (more, answer) in enumerate([(700, 150), (20, 90), (300, 200), (3, 41)]):
        before = Chat(f"a-{n}", rng, more + int(rng.integers(0, 17)), answer + int(rng.integers(0, 7)), right=0.95, after=before, stop=stop)
        chats.append((0, before))
    if others:
        chats += [(int(rng.integers(30, 120)), Chat("b-0", rng, 4500, 60)), (int(rng.integers(120, 200)), Chat("c-0", rng, 200, 300, right=0.95, stop=stop))]
    return chats


@pytest.mark.parametrize("stop, window_blocks", [(False, 0), (True, 0), (True, 1700)], ids=["by its length", "at a stop token", "resting"])
@pytest.mark.parametrize("seed", range(6))
def test_a_turn_right_after_goes_on_where_the_last_one_ended(monkeypatch, seed, stop, window_blocks):
    chats = turns_of_a_chat(np.random.default_rng(300 + seed), stop)
    texts, counted, _ = serve(monkeypatch, chats, seed, window_blocks=window_blocks, round_ahead=seed % 2 == 1, rows=seed >= 3)
    check(chats, texts)
    assert 0 < counted["begun"] <= counted["hits"]
    for _, chat in chats[1:4]:  # the rows a round run ahead has taken from the ring were not missed
        assert chat.after.prompt + chat.after.answer - 40 <= chat.began < chat.prompt, chat.name


def test_rounds_that_are_run_twice_have_no_shadow_and_are_none(monkeypatch):
    chats = [(0, Chat("a-0", np.random.default_rng(5), 700, 1500, right=0.95))]
    texts, counted, _ = serve(monkeypatch, chats, 5, twice=0.3)
    check(chats, texts)
    assert 0 < counted["begun"] < counted["hits"]  # a round run ahead is of no use where the step wants it twice
    assert counted["offers"] < 0.8 * counted["rounds"]


def test_a_grammar_has_no_shadow_and_log_probabilities_do(monkeypatch):
    for params, has in ((SamplingParams(ignore_eos=True, repetition_penalty=1.1), False), (SamplingParams(ignore_eos=True, logprobs=3, top_p=0.9), True)):
        chats = [(0, Chat("a-0", np.random.default_rng(7), 700, 600, right=0.95, params=params))]
        texts, counted, _ = serve(monkeypatch, chats, 7)
        check(chats, texts)
        assert (counted["begun"] > 0, counted["offers"] > 0) == (has, has)


def test_without_the_switch_no_step_says_a_word_of_it(monkeypatch):
    """serve() looks at every step."""
    chats = [(0, Chat("a-0", np.random.default_rng(2), 700, 700, right=0.95)), (90, Chat("b-0", np.random.default_rng(3), 300, 100))]
    texts, counted, _ = serve(monkeypatch, chats, 2, on=False)
    check(chats, texts)
    assert counted["rounds"] and not (counted["offers"] or counted["went"] or counted["begun"])


# -- the scheduler's book, step by step --------------------------------------------------------------------------------------------
def opened(touched):
    """A chat of 100 tokens whose second round, at 101, is offered."""
    book = shadow.Book(lambda slot, upto: touched.append((slot, upto)))
    text = list(range(1000))
    words = lambda begins, end: shadow.tokens(text[begins:end])  # noqa: E731
    book.admitted("a", 100)
    assert book.step(shadow.Rows("a", 2, 0, 100, True, False), None) == (False, None)
    begun, offer = book.step(shadow.Rows("a", 2, 100, SIX, True, False), words)
    assert not begun and (offer.request, offer.at, offer.begins, offer.tokens.tolist()) == ("a", 100, 100, [100])
    return book, offer, words


def test_a_hit_is_the_next_round_and_nothing_else_is():
    def after_a_hit(*rows, gone=False):
        touched = []
        book, offer, words = opened(touched)
        assert book.go() == shadow.Go("a", 100) and book.go() is None and not touched
        book.answered(offer, shadow.Answer.HIT)
        assert touched == [(2, 112)]
        if gone:
            book.gone("a")
        return book.step(shadow.Rows(*rows), words)

    begun, offer = after_a_hit("a", 2, 106, SIX, True, False)
    assert begun and (offer.at, offer.begins, offer.tokens.tolist()) == (106, 101, [101, 102, 103, 104, 105, 106])  # the next stands behind it
    assert not after_a_hit("a", 2, 106, 5, True, False)[0]
    assert not after_a_hit("a", 2, 106, SIX, True, True)[0]
    assert not after_a_hit("b", 1, 106, SIX, True, False)[0]
    assert not after_a_hit("a", 2, 106, SIX, True, False, gone=True)[0]


def test_the_book_without_a_hit():
    touched = []
    book, offer, words = opened(touched)
    with pytest.raises(RuntimeError, match="did not say how"):
        book.answered(offer, None)
    # The answer first: no shadow is started behind a round that has ended without a copy.
    book.answered(offer, shadow.Answer.NONE)
    assert book.go() is None and not touched
    book, offer, words = opened(touched)
    assert book.go() is not None
    with pytest.raises(RuntimeError, match="before the round at 100 has answered"):
        book.step(shadow.Rows("a", 2, 103, SIX, True, False), words)
    book, offer, words = opened(touched)
    assert book.go() is not None
    book.answered(offer, shadow.Answer.MISS)
    assert touched == [(2, 112)]  # its rows were written all the same
    begun, offer = book.step(shadow.Rows("a", 2, 103, SIX, True, False), words)
    assert not begun and offer.tokens.tolist() == [101, 102, 103]
    # Another chat's round in between: whose guesses came last is then another question.
    assert book.step(shadow.Rows("b", 1, 50, SIX, True, False), words) == (False, None)
    assert book.step(shadow.Rows("a", 2, 109, SIX, True, False), words) == (False, None)
    begun, offer = book.step(shadow.Rows("a", 2, 115, SIX, True, False), words)
    assert not begun and (offer.begins, len(offer.tokens)) == (104, 12)  # all the boards have not heard


# -- the switch ------------------------------------------------------------------------------------------------------------------------
GOOD = {
    "VLLM_V41_PP_HOP6": "1", "VLLM_V41_PP_LEAN_HANDOFF": "1", "VLLM_V41_INPUTS_AHEAD": "1", "VLLM_V41_ACCEPT_SHARD": "1",
    "VLLM_V41_READ_SLICES": "0", "VLLM_V41_ROUND_CLOCK": "", "VLLM_DSPARK_CUT_MODE": "off", "VLLM_V41_SNAPSHOT_HIT": "1",
}  # fmt: skip


def test_the_server_s_requirements(monkeypatch):
    def config(boards=2, ahead=6):
        return SimpleNamespace(parallel_config=SimpleNamespace(pipeline_parallel_size=boards), num_lookahead_tokens=ahead)

    monkeypatch.setattr(m, "multi_seq_decision", lambda config: (True, "test"))
    for knob, value in GOOD.items():
        monkeypatch.setenv(knob, value)
    shadow.require(config())
    for wrong, name in ((config(boards=3), "two boards"), (config(ahead=5), "blocks for 6 rows")):
        with pytest.raises(ValueError, match=name):
            shadow.require(wrong)
    for knob, value in {
        "VLLM_V41_PP_HOP6": "0", "VLLM_V41_PP_LEAN_HANDOFF": "0", "VLLM_V41_INPUTS_AHEAD": "0", "VLLM_V41_ACCEPT_SHARD": "0",
        "VLLM_V41_READ_SLICES": "15", "VLLM_V41_ROUND_CLOCK": "marks", "VLLM_DSPARK_CUT_MODE": "on", "VLLM_V41_SNAPSHOT_HIT": "0",
    }.items():  # fmt: skip
        monkeypatch.setenv(knob, value)
        with pytest.raises(ValueError, match=knob):
            shadow.require(config())
        monkeypatch.setenv(knob, GOOD[knob])
    monkeypatch.setattr(m, "multi_seq_decision", lambda config: (False, "test"))
    with pytest.raises(ValueError, match="VLLM_V41_MULTI_SEQ=1"):
        shadow.require(config())


def test_off_by_default_and_not_part_of_the_graph_key(monkeypatch):
    from vllm import envs

    monkeypatch.delenv(shadow.KNOB, raising=False)
    assert not envs.VLLM_V41_SHADOW
    monkeypatch.setenv(shadow.KNOB, "1")
    assert envs.VLLM_V41_SHADOW and shadow.KNOB not in envs.compile_factors()
