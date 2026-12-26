# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RESTING_CHAT: a chat that rests finds the window its next turn starts from, however much the others write meanwhile.

Real: KVCacheManager with its pool and queue, and V41SlotTable. Played: the scheduler's calls in its own order (Scheduler.schedule,
_update_after_schedule, update_from_output), two steps in flight, five guesses a round of which some are refused, and two boards, one
that computes a step when it is scheduled and one that computes it when its result comes back. A board's memory is a table of what was
written to each row: the running hash of the tokens up to there. What is expected comes from the rows themselves, and, for where a turn
starts, from the same requests on a pool so large that nothing is ever overwritten."""

import os
import random
from collections import deque

import pytest
import torch

from vllm import envs
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager as kv
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.v41_multi_seq import V41SlotTable
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, SlidingWindowMLASpec
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test
BLOCK, WINDOW, GUESSES, REACH, SLOTS = 16, 134, 5, 124, 4
LARGE = 1 << 20  # rows: no test here writes so many
CHUNK = 256
# What the promise needs: a slot's two chunks, its window, the blocks held behind it, its prompt's end and the guesses.
ENOUGH = SLOTS * (2 * CHUNK // BLOCK + 10 + 8 + 10 + 1) * BLOCK
SEEDS = int(os.environ.get("RESTING_SEEDS", 3))
init_none_hash(sha256)
hasher = get_request_block_hasher(BLOCK, sha256)
params = SamplingParams(max_tokens=100000)
params.update_from_generation_config({}, eos_token_id=1)


class Running:
    def __init__(self, request: Request, answer: int) -> None:
        self.r, self.answer, self.steps, self.marks = request, answer, 0, []
        self.extend()

    def extend(self) -> None:
        """marks[p]: the hash of the tokens up to and with position p."""
        tokens = self.r.all_token_ids
        for p in range(len(self.marks), len(tokens)):
            self.marks.append(hash((self.marks[-1] if p else 0, tokens[p])))


class World:
    def __init__(self, patch, on: bool, rows: int, chunk: int, skip: int = 0) -> None:
        patch.setattr(envs, "VLLM_V41_RESTING_CHAT", on, raising=False)
        patch.setattr(kv, "_V41_SESSION_PREFIX", True)
        patch.setattr(kv, "_V41_RING_REACH", REACH)
        patch.setattr(kv, "_V41_PREFILL_SKIP_ROWS", skip)
        spec = SlidingWindowMLASpec(block_size=BLOCK, num_kv_heads=1, head_size=512, dtype=torch.float16, sliding_window=WINDOW)
        config = KVCacheConfig(num_blocks=rows // BLOCK, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["window"], spec)])
        self.m = kv.KVCacheManager(config, max_model_len=LARGE, hash_block_size=BLOCK, max_in_flight_tokens=2 * chunk, use_eagle=True)
        self.slots = self.m.v41_multi_seq_slots = V41SlotTable(SLOTS, REACH, True, snapshot_hits=True, skip_rows=skip)
        (self.window,) = self.m.coordinator.single_type_managers
        self.chunk, self.flight, self.boards, self.starts, self.n = chunk, deque(), ({}, {}), [], 0

    # -- a request's life, as Scheduler has it ----------------------------------
    def admit(self, tokens: list[int], answer: int, salt: str | None = None) -> Running:
        self.n += 1
        r = Request(request_id=str(self.n), prompt_token_ids=list(tokens), sampling_params=params, pooling_params=None, cache_salt=salt, block_hasher=hasher)
        found, hit = self.m.get_computed_blocks(r)
        run = Running(r, answer)
        rows = min(self.chunk, r.num_tokens - hit)
        assert self.m.allocate_slots(r, rows, hit, found, GUESSES) is not None, "no room"
        by_snapshot = r.request_id in self.slots.snap_matched
        r.num_computed_tokens = hit
        self.starts.append((hit, self.slots.assign(r), by_snapshot))
        self.leaves(run, rows, 0)
        return run

    def may_step(self, run: Running) -> bool:
        """The next chunk leaves while the last one is on the boards; a round waits for the one before it."""
        r = run.r
        return len(self.flight) < 2 and (r.num_computed_tokens < r.num_prompt_tokens or not r.num_in_flight_tokens)

    def step(self, run: Running, kept: int) -> None:
        r = run.r
        reading = r.num_computed_tokens < r.num_prompt_tokens
        rows = min(self.chunk, r.num_prompt_tokens - r.num_computed_tokens) if reading else 1 + GUESSES
        assert self.m.allocate_slots(r, rows, num_lookahead_tokens=GUESSES) is not None, "no room"
        self.leaves(run, rows, kept)

    def leaves(self, run: Running, rows: int, kept: int) -> None:
        r = run.r
        first, low = r.num_computed_tokens, max(0, r.num_computed_tokens - WINDOW + 1)
        self.slots.forward(r.request_id, rows)
        ids = {p // BLOCK: b for p in range(low, first + rows) for b in [self.window.req_to_blocks[r.request_id][p // BLOCK]]}
        assert not any(b.is_null for b in ids.values()), "a row this step uses has no block"
        r.num_computed_tokens += rows
        r.num_in_flight_tokens += rows
        at = {p: (ids[p // BLOCK].block_id, p % BLOCK) for p in range(low, first + rows)}
        self.compute(0, run, at, first, rows)
        self.flight.append((run, at, first, rows, kept))

    def compute(self, board: int, run: Running, at: dict, first: int, rows: int) -> None:
        memory = self.boards[board]
        for p in range(min(at), first):
            assert memory.get(at[p]) == run.marks[p], f"board {board}: row {p} of request {run.r.request_id} was written over"
        for p in range(first, first + rows):
            memory[at[p]] = run.marks[p] if p < len(run.marks) else ("guess", run.r.request_id, p)

    def comes_back(self) -> Running | None:
        """The oldest step's result; the request, if that was its last."""
        run, at, first, rows, kept = self.flight.popleft()
        self.compute(1, run, at, first, rows)
        r = run.r
        r.num_in_flight_tokens -= rows
        if run.answer < 0:  # ended meanwhile
            return None
        if first + rows < r.num_prompt_tokens:
            return None
        if first >= r.num_prompt_tokens:  # a round: the guesses that were kept, and one more token
            r.num_computed_tokens -= GUESSES - kept
        new = min(kept + 1 if first >= r.num_prompt_tokens else 1, run.answer - r.num_output_tokens)
        r.append_output_token_ids([self.says(run, j) for j in range(new)])
        run.extend()
        for p in range(first + 1, min(first + rows, r.num_tokens - 1)):  # a kept guess was this token
            for memory in self.boards:
                if p < r.num_computed_tokens and p in at:
                    memory[at[p]] = run.marks[p]
        if r.num_output_tokens < run.answer:
            return None
        self.end(run)
        return run

    def says(self, run: Running, j: int) -> int:
        return hash((run.r.request_id, run.r.num_tokens + j)) % 100000 + 10

    def end(self, run: Running) -> None:
        run.answer = -1
        self.m.free(run.r)

    def whole(self) -> None:
        """Every block is in the queue once, when nobody runs."""
        ids = [b.block_id for b in self.m.block_pool.free_block_queue.get_all_free_blocks()]
        assert len(ids) == len(set(ids)) == self.m.block_pool.num_gpu_blocks - 1

    # -- one request; `arrives`: a stranger's question comes while its last round is on the boards, and takes blocks ---
    def turn(self, tokens: list[int], answer: int, rng: random.Random, arrives: bool = False) -> list[int]:
        run = self.admit(tokens, answer)
        while run.answer >= 0:
            if self.may_step(run):
                kept = rng.choice([0, 0, 1, 1, 2, 3, 4, 5])
                self.step(run, kept)
                if arrives and run.r.num_output_tokens + kept + 1 >= answer:
                    self.admit(text(rng, 300), 1)
            else:
                self.comes_back()
        return list(run.r.all_token_ids)


def text(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(10, 100000) for _ in range(n)]


# -- the test that failed on 2026-11-06 ------------------------------------------------
@pytest.mark.parametrize("keep", [None, 7, 0], ids=["as built", "one block less", "nothing held behind the window"])
def test_a_follow_up_finds_the_last_blocks_of_the_reply_before_it(monkeypatch, keep):
    """With a reply's passed blocks handed out first, all of them, replies over 146 tokens lost the follow-up.
    Here from the last place it can start, the whole reply repeated, and from the first, where the slot's rings just reach."""
    rng, missed = random.Random(7), {"last": set(), "first": set()}
    for reply in (100, 128, 150, 300, 1000):
        for more in range(0, 32, 5):
            w = World(monkeypatch, True, 65536, 4092)
            assert w.window.keep_behind == 8
            if keep is not None:
                w.window.keep_behind = keep
            for which in missed:
                said = w.turn(text(rng, 3000 + more), reply, rng, arrives=True)
                (_, done) = w.slots.records[w.starts[-2][1]]
                first = -(-(done - REACH) // BLOCK) * BLOCK
                # The last whole block that both share is read again, for the drafter (use_eagle).
                w.turn((said if which == "last" else said[: first + BLOCK]) + text(rng, 40), 1, rng)
                at = w.starts[-1][0]
                if not (done - REACH <= at <= done if which == "last" else at == first):
                    missed[which].add(reply)
    if keep is None:
        assert missed == {"last": set(), "first": set()}
    elif keep:
        assert missed["first"]
    else:
        assert missed["first"] >= {300, 1000} and missed["last"] >= {300, 1000}


# -- drawn traffic -----------------------------------------------------------------------
def traffic(w: World, seed: int, events: int, longest: int, in_prompt: bool) -> None:
    """Two to four chats that go on, ask again, change their last question or a part of the reply, or are ended early, also inside their
    prompt if ``in_prompt``; the first one rests long between its turns; now and then a stranger."""
    rng = random.Random(seed)
    chats = [dict(said=[], asked=text(rng, rng.randrange(200, longest)), run=None) for _ in range(rng.randrange(2, 5))]
    strangers, back = [], 0
    for now in range(events):
        running = [c for c in chats + strangers if c["run"]]
        idle = [c for c in chats if not c["run"] and (c is not chats[0] or now >= back)]
        what = rng.choices(["turn", "stranger", "gone", "step", "result"], [120, 0.4, 10 if in_prompt else 2, 470, 400])[0]
        if what in ("turn", "stranger") and (len(running) == SLOTS or len(w.flight) == 2):
            continue
        if what == "turn":
            if not idle:
                continue
            c = rng.choice(idle)
            if c is chats[0]:
                back = now + 4000
            how = rng.random()
            if c["said"] and how < 0.6:
                c["asked"] = c["said"] + text(rng, rng.randrange(1, rng.choice([900, longest])))  # the chat goes on
            elif c["said"] and how < 0.7:
                c["asked"] = c["asked"][: len(c["asked"]) - rng.randrange(1, 60)] + text(rng, rng.randrange(1, 300))  # another question
            elif c["said"] and how < 0.8:
                cut = rng.randrange(1, len(c["said"]) - len(c["asked"]) + 2)
                c["asked"] = c["said"][: max(len(c["asked"]), len(c["said"]) - cut)] + text(rng, 25)  # a reply without its end
            # else the same question again
            c["run"] = w.admit(c["asked"], rng.choice([1, 40, 150, 205, 300, 600]))
        elif what == "stranger":
            same = running and rng.random() < 0.5  # two clients ask the same thing at once
            asked = rng.choice(running)["asked"] if same else text(rng, rng.randrange(100, 2000))
            strangers.append(dict(said=[], asked=asked, run=None))
            strangers[-1]["run"] = w.admit(strangers[-1]["asked"], rng.choice([1, 30, 300]))
        elif what == "gone" and running:
            c = rng.choice(running)  # its client has gone
            if not in_prompt and not c["run"].r.num_output_tokens:
                continue
            c["said"], ended = list(c["run"].r.all_token_ids), c["run"]
            c["run"] = None
            w.end(ended)
        elif what == "step" and (ready := [c for c in running if w.may_step(c["run"])]):
            w.step(rng.choice(ready)["run"], rng.choice([0, 1, 2, 3, 4, 5, 5]))
        elif what in ("step", "result") and w.flight:
            done = w.comes_back()
            for c in running:
                if c["run"] is done:
                    c["said"], c["run"] = list(done.r.all_token_ids), None
    for c in chats + strangers:
        if c["run"]:
            w.end(c["run"])
    while w.flight:
        w.comes_back()
    w.whole()


def starts(patch, on: bool, rows: int, seed: int, skip: int, in_prompt: bool) -> list:
    w = World(patch, on, rows, CHUNK, skip)
    traffic(w, seed, 12000, 5000 if skip else 3000, in_prompt)
    return w.starts


@pytest.mark.parametrize("skip", [0, 3072])
def test_every_turn_starts_where_it_would_on_an_endless_pool(monkeypatch, skip):
    lost = turns = snapshots = 0
    for seed in range(SEEDS):
        endless, small, before = (starts(monkeypatch, on, rows, seed, skip, False) for on, rows in ((False, LARGE), (True, ENOUGH), (False, ENOUGH)))
        assert small == endless, f"seed {seed}"
        turns += len(endless)
        snapshots += sum(s for _, _, s in endless)
        lost += next((1 for a, b in zip(endless, before, strict=False) if a != b), 0)
    assert turns > 50 * SEEDS and snapshots > 3 * SEEDS
    assert lost, "without the switch this pool loses nothing: the traffic asks nothing"
    print(f"{turns} turns, {snapshots} of them from a snapshot; without the switch {lost} of {SEEDS} seeds lose a turn")


def test_a_question_ended_while_it_is_read_leaves_the_one_before_it(monkeypatch):
    """The slot's snapshot stands then. Without the switch its blocks are at the queue's old end already, on any pool."""
    better = 0
    for seed in range(20, 20 + SEEDS):
        endless, small = (starts(monkeypatch, on, rows, seed, 0, True) for on, rows in ((False, LARGE), (True, ENOUGH)))
        first = next(((a, b) for a, b in zip(endless, small, strict=False) if a != b), None)
        if first is not None:
            (was, _, _), (now, _, _) = first
            assert was == 0 < now, f"seed {seed}: {first}"
            better += 1
    assert better


# -- how long ----------------------------------------------------------------------------
def others_write(w: World, answer: int, turns: int, rng: random.Random) -> None:
    others = [w.turn(text(rng, 6000), 1, rng) for _ in range(3)]
    for n in range(turns):
        others[n % 3] = w.turn(others[n % 3] + text(rng, 20), answer, rng)
        assert w.starts[-1][0]


@pytest.mark.parametrize("answer, turns", [(205, 330), (1020, 90), (4000, 30)])
def test_a_resting_chat_outlasts_the_others_answers(monkeypatch, answer, turns):
    """The served pool, 65,536 rows. Without the switch the resting chat is lost inside this number of turns."""
    found = {}
    for on in (True, False):
        rng = random.Random(3)
        w = World(monkeypatch, on, 65536, 4092)
        rest = w.turn(text(rng, 6000), 205, rng)
        others_write(w, answer, turns, rng)
        w.turn(rest + text(rng, 877), 1, rng)
        found[on] = w.starts[-1][0]
        w.whole()
    assert 6205 - REACH <= found[True] <= 6205 and found[False] == 0


def test_the_question_before_one_that_was_ended_while_it_was_read_lasts_too(monkeypatch):
    """The slot keeps the snapshot at the end of its last whole prompt; so must the pool."""
    found = {}
    for on in (True, False):
        rng = random.Random(4)
        w = World(monkeypatch, on, ENOUGH, CHUNK)
        question = text(rng, 6000)
        said = w.turn(question, 205, rng)
        cut = w.admit(said + text(rng, 9000), 1)
        w.comes_back()
        w.end(cut)
        others_write(w, 40, 60, rng)
        w.turn(question, 1, rng)
        found[on] = w.starts[-1]
    assert found[True] == (5984 - BLOCK, 0, True) and found[False][0] == 0


def test_a_block_that_a_running_request_holds_stays_where_it_is(monkeypatch):
    """Two clients ask the same: the slot that rests names blocks the other one still reads."""
    w = World(monkeypatch, True, 65536, 4092)
    asked = text(random.Random(5), 3000)
    long, short = w.admit(asked, 400), w.admit(asked, 1)
    while short.answer >= 0:
        w.comes_back()
    (rest,) = (w.m.resting.rests[w.starts[1][1], 0],)
    held = {b.block_id for b in w.window.req_to_blocks[long.r.request_id] if not b.is_null}
    named = {b.block_id for h in rest.snapshot for b in w.m.block_pool.get_cached_block(h, [0]) or []}
    assert named & held  # or this asks nothing
    assert not held & {b.block_id for b in w.m.block_pool.free_block_queue.get_all_free_blocks()}
    w.end(long)
    w.whole()


def test_who_rested_longest_goes_first(monkeypatch):
    rng = random.Random(6)
    w = World(monkeypatch, True, 65536, 4092)
    for _ in range(SLOTS):
        w.turn(text(rng, 2000), 205, rng)
    order = [b.block_id for b in w.m.block_pool.free_block_queue.get_all_free_blocks()]
    places = [
        [order.index(b.block_id) for h in {*rest.snapshot, *rest.record} for b in w.m.block_pool.get_cached_block(h, [0])]
        for (_, _), rest in sorted(w.m.resting.rests.items())
    ]
    assert all(max(a) < min(b) for a, b in zip(places, places[1:], strict=False)) and max(places[-1]) == len(order) - 1


# -- the switch ----------------------------------------------------------------------------
def test_it_is_off_by_default_and_refused_where_a_turn_may_start_anywhere(monkeypatch):
    read = envs.environment_variables["VLLM_V41_RESTING_CHAT"]
    monkeypatch.delenv("VLLM_V41_RESTING_CHAT", raising=False)
    assert read() is False
    w = World(monkeypatch, False, 65536, 4092)
    assert w.m.resting is None and w.window.keep_behind is None
    w = World(monkeypatch, True, 65536, 4092)
    monkeypatch.setattr(kv, "_V41_SESSION_PREFIX", False)
    with pytest.raises(ValueError, match="needs VLLM_V41_SESSION_PREFIX=1"):
        kv.KVCacheManager(w.m.kv_cache_config, max_model_len=LARGE, hash_block_size=BLOCK, use_eagle=True)
