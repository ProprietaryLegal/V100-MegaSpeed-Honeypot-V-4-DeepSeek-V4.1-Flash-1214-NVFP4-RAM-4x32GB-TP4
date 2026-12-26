# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INPUTS_AHEAD, VLLM_V41_ROUND_AHEAD and VLLM_V41_RAM_ROUND_READY on one stage, without a card (run with TRITON_INTERPRET=1).

The engine's own core takes the steps (EngineCore.step, post_step), its scheduler decides them, and the worker's side is the real GPUModelRunner with
V4.1's slots, ring positions, commits, tables and kernels: the board of test_v41_shadow_boards.py, here first and last at once. Played: the layers
(they leave their rows, ring, Engram history and compressor behind and compare everything they read with the text), the choice, the drafter. The
experts in host memory are test_v41_ram_ask.py's pool behind the real Asking and Lease.

A chat's true text is fixed beforehand. Whatever is prepared, run ahead or dropped, every chat must end up with that text."""

import inspect
import pickle
import queue
import random
from concurrent.futures import Future
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.models.test_v41_ram_ask import frame
from tests.v1.core import test_v41_shadow as core
from tests.v1.core.utils import EOS_TOKEN_ID, create_scheduler
from tests.v1.worker import test_v41_shadow_boards as boards
from tests.v1.worker.test_v41_shadow_boards import LENGTH, SIX, Round, host  # noqa: F401
from vllm import envs
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import v41_multi_seq as m
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.request import Request, RequestStatus
from vllm.v1.v41_round_clock import RoundClock
from vllm.v1.worker.gpu import async_utils, v41_inputs_ahead, v41_round_ahead
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBuffers, combine_sampled_and_draft_tokens, prepare_pos_seq_lens
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

GROW = 40  # rows of pages a chat gets beyond what it needs
ROUNDS = ("round", "check", "ready", "laps")  # the ways in which a round runs ahead of its step


class Pages:
    """The packed store's pages of each slot: a row may only be written where they reach."""

    def __init__(self, slots, count, longest):
        self.slots, self.end, self.longest = slots, [0] * count, longest

    def ensure(self, tokens):
        assert tokens <= self.longest, f"pages for {tokens} of {self.longest} tokens"
        if tokens > self.end[self.slots.current]:
            self.end[self.slots.current] = min(self.longest, tokens + GROW)

    def start_request(self, length):
        self.end[self.slots.current] = length


class Only(boards.Board):
    """The one board."""

    early: Round | None = None  # the round that runs ahead of its step
    running: list[int] | None = None  # the tokens of the graph launched last, until the card is through with it
    beside = False  # what is launched now goes to a stream of its own
    unknown = False  # a round is made ready whose length nobody knows
    read = False  # this step's tokens are on the host
    readied = 0
    undecided = 0  # rounds that could not be made ready: their tokens say which graph they are
    made = False  # the next round is made ready, and not launched yet
    wide_from = 1 << 30  # from this length on a chat's graph would be another one

    def __init__(self, slots, blocks, longest: int, ahead: str, round_module: ModuleType, inputs_module: ModuleType):
        self.longest, self.ahead_as, self.round_module, self.inputs_module = longest, ahead, round_module, inputs_module
        super().__init__(True, slots, boards.Wires(), blocks)

    def _runner(self, slots) -> GPUModelRunner:
        self.inner.stage, self.inner.stage_commit = NS(commits=True, is_first=True, is_last=True), None
        self.inner.v41_slots = boards.V41Slots(self.inner, slots, None)
        r = super()._runner(slots)
        r.shadow = r.pp_handler = r._pp_stage_hooks = r.inputs_ahead = r.round_ahead = None
        r.use_pp, r.is_first_pp_rank, r.is_last_pp_rank = False, True, True
        self._last_board(r)
        r.max_model_len = self.longest
        pages = Pages(self.inner.v41_slots, slots, self.longest)
        r.model_state._paged_store, self.pages = NS(pages=pages, start_request=pages.start_request), pages
        r.v41_ram, _ = frame()
        self.mover, self.begun = r.v41_ram.lease.mover, 0
        if self.ahead_as != "off":
            r.inputs_ahead = self.inputs_module.InputsAhead(r, check=self.ahead_as == "check")
        if self.ahead_as in ROUNDS:
            r.round_ahead = self.round_module.RoundAhead(r, r.inputs_ahead)
            self._watch(r.round_ahead)
        return r

    def _watch(self, ahead) -> None:
        """What the graph is asked to run ahead is the round behind this one. What is made ready for it before the tokens are read knows only between
        which lengths the chat will lie."""
        prepare, go = ahead._prepare, ahead._go

        def prepared(kept):
            step = self.now
            self.now, self.unknown = (step, True) if kept is None else (self._next(kept), False)
            assert kept is not None or not self.read, "made ready behind the tokens"
            assert not self.made, "made ready twice: the work behind the tokens is what the switch takes away"
            begins = self.mover.steps
            desc = prepare(kept)
            assert self.mover.steps - begins == (desc is not None), "the table of a round that does not run ahead"
            self.now, self.unknown = step, False
            self.made = kept is None and desc is not None
            self.readied += self.made
            self.undecided += kept is None and desc is None
            return desc

        def gone(desc):
            assert self.read, "launched before the tokens are read"
            self.made = False
            step, self.now = self.now, self._next(len(self.says[0]))
            go(desc)
            self.early, self.now = self.now, step

        ahead._prepare, ahead._go = prepared, gone

    def _next(self, kept) -> Round:
        now, (tokens, guesses) = self.now, self.says
        assert kept == len(tokens)
        before = np.concatenate([now.before, now.words[:kept]]).astype(np.int32)
        return Round(now.chat, now.slot, now.at + kept, [tokens[-1], *guesses], before)

    def _select(self, desc, upper):
        if self.unknown:  # the running round keeps one to six rows
            assert upper.tolist()[0] in (self.now.at + 1 + SIX, self.now.at + 2 * SIX), "the host's shortest or longest length"
        else:
            assert upper.tolist() == [self.now.at + desc.num_tokens], "the host's length"
        return desc if upper.item() < self.wide_from else replace(desc, attention_context_bucket=1 << 20)

    def _graph(self, desc):
        self.settle()
        if len(self.now.words) == 1:  # a chat's last row under the model's length has no guess to give up
            assert self.expects is False
            self.expects = True
        given = super()._graph(desc)
        self.running = list(self.now.words)
        return given

    def settle(self) -> None:
        """The card has come to the end of what stands on the stream that computes. Until then the last layers' ask reads the running round's own tokens
        (csrc/v41ram/card.cu, ``counts``): what goes to that stream comes behind it, what goes to another one may come before."""
        words, self.running = self.running, None
        if words is not None:
            assert self.runner.input_buffers.input_ids[: len(words)].tolist() == words, "the running round's tokens were written over"

    def _rows(self, now, prefill, *a) -> None:
        assert self.pages.end[now.slot] >= now.at + len(now.words), "a row without a page"
        assert self.mover.steps > self.begun, "a forward with the table of the one before it"
        self.begun = self.mover.steps
        super()._rows(now, prefill, *a)

    def _gives(self, now):
        return self.hidden[: len(now.words)].copy_(torch.from_numpy(self._sum(now, 2)))

    def _propose(self, batch, attention, *a, **k):
        attention["layer"].upper = batch.seq_lens_cpu_upper_bound  # the played metadata's own; V4.1's (V41CacheMetadata) holds no length of the host's
        return super()._propose(batch, attention, *a, **k)

    # --- the worker's two calls
    def execute(self, out, now: Round | None) -> None:
        self.now, began, begins, self.read, self.made = now, self.replays, self.mover.steps, False, False
        early, self.early = self.early, None
        given = self.runner.execute_model(out)
        ran = early is not None and now is not None and (early.chat, early.at, early.words) == (now.chat, now.at, list(now.words))
        taken = self.runner.round_ahead is not None and early is not None and self.mover.steps == begins
        if taken:
            assert ran, "a round was taken for a step that is not its own"
            np.testing.assert_array_equal(early.before, now.before)
        if now is None:
            assert self.replays == began and given is not None
            return
        assert given is None
        assert self.replays - began == int(now.graph and not taken), "a round is run once"
        self.used += taken


class Launch:
    """A kernel that writes what a round reads."""

    def __init__(self, board: Only, kernel):
        self.board, self.kernel = board, kernel

    def __getitem__(self, grid):
        def launch(*a, **k):
            if not self.board.beside:
                self.board.settle()
            self.kernel[grid](*a, **k)

        return launch


@contextmanager
def another_stream(board: Only):
    board.beside = True
    yield
    board.beside = False


class Machine:
    """In the executor's place: the board, and the truth it is measured by."""

    def __init__(self, test: "Test", slots, longest, ahead, modules):
        self.test, self.blocks = test, {}
        self.board = Only(slots, self.blocks, longest, ahead, *modules)

    def execute_model(self, out, non_block):
        assert non_block
        out = pickle.loads(pickle.dumps(out))
        for new in out.scheduled_new_reqs:
            self.blocks[new.req_id] = list(new.block_ids[0])
        for name, fresh in zip(out.scheduled_cached_reqs.req_ids, out.scheduled_cached_reqs.new_block_ids):
            self.blocks[name] += [] if fresh is None else fresh[0]
        now, answer = self.test.what_runs(out), Future()
        self.board.execute(out, now)
        answer.set_result(self.test.nothing if now is None else None)
        return answer

    def sample_tokens(self, grammar):
        self.board.says = self.test.said
        output = self.board.runner.sample_tokens(grammar)
        assert output.sampled_token_ids == [self.board.says[0]]
        return output

    def take_draft_token_ids(self):
        return self.board.runner.take_draft_token_ids()


class Test:
    """The engine's loop over chats of a fixed text. ``chats``: (steps with rows sent before it comes, core.Chat)."""

    __test__ = False

    def __init__(self, monkeypatch, chats, seed=0, ahead="round", slots=4, window_blocks=0, longest=LENGTH, modules=(v41_round_ahead, v41_inputs_ahead)):
        for knob, value in {
            m.KNOB: "1", m.DECODE_TURNS_KNOB: "16", m.PREFILL_BURST_KNOB: "2", m.PREFILL_CHUNK_KNOB: "0", m.SNAPSHOT_HIT_KNOB: "1",
            m.PROMPT_END_HOLD_KNOB: "128", "VLLM_V41_PREFILL_SKIP_ROWS": "3072", "VLLM_V41_SHADOW": "0", "VLLM_V41_KEPT_FIRST": "0",
            v41_inputs_ahead.SWITCH: "0" if ahead == "off" else "1", v41_round_ahead.SWITCH: str(int(ahead in ROUNDS)),
            v41_round_ahead.READY: {"ready": "1", "laps": "laps"}.get(ahead, "0"),
        }.items():  # fmt: skip
            monkeypatch.setenv(knob, value)
        monkeypatch.setattr(current_platform, "is_device_capability", lambda cap, device_id=0: cap == (7, 0))
        monkeypatch.setattr(current_platform, "device_type", "cuda")
        monkeypatch.setattr("vllm.v1.core.sched.scheduler.multi_seq_decision", lambda config: (True, "test"))
        monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)
        monkeypatch.setattr(envs, "VLLM_V41_RESTING_CHAT", bool(window_blocks), raising=False)
        window = SlidingWindowMLASpec(block_size=16, num_kv_heads=1, head_size=512, dtype=torch.float16, sliding_window=134)
        s = create_scheduler(
            async_scheduling=False, max_num_seqs=slots, num_speculative_tokens=5, max_num_batched_tokens=core.CHUNK,
            num_blocks=window_blocks or 60000, enable_prefix_caching=True, kv_cache_spec=window if window_blocks else None,
        )  # fmt: skip
        s.use_v2_model_runner, s.max_model_len, s.kv_cache_manager.max_model_len = True, longest, longest
        s.num_lookahead_tokens = SIX if ahead in ROUNDS else SIX - 1  # DSpark's: VllmConfig.num_lookahead_tokens
        self.scheduler, self.random, self.nothing = s, random.Random(seed), core.EMPTY_MODEL_RUNNER_OUTPUT
        self.chats, self.by_name = chats, {chat.name: chat for _, chat in chats}
        self.sent = self.rounds = self.alone = 0
        self.began: dict[str, int] = {}  # where a chat's first step began: how much of its prompt was found
        self.machine = Machine(self, slots, longest, ahead, modules)
        self.board = self.machine.board
        self.board.window_only = bool(window_blocks)  # then the rows before a chat's window belong to others
        self._in_the_cards_time(monkeypatch, modules[1])
        e = self.engine = EngineCore.__new__(EngineCore)
        e.scheduler, e.model_executor, e.batch_queue, e.async_scheduling, e.use_spec_decode = s, self.machine, None, False, True
        e.aborts_queue, e._v41_round_clock = queue.Queue(), None
        e.vllm_config, e.log_error_detail = NS(observability_config=NS(enable_logging_iteration_details=False)), lambda out: nullcontext()

    def _in_the_cards_time(self, monkeypatch, inputs_module) -> None:
        """Who writes tokens for a next round: this stream's writers come behind the running graph, and the host's wait for the tokens ends behind it too."""
        board, runner = self.board, self.board.runner
        monkeypatch.setattr(inputs_module, "_following_kernel", Launch(board, inputs_module._following_kernel))
        monkeypatch.setattr(torch.cuda, "stream", lambda stream: another_stream(board))
        prepare, wait = runner.prepare_inputs, async_utils.AsyncOutput.get_output

        def prepared(*a, **k):
            board.settle()
            return prepare(*a, **k)

        def waited(output):
            board.settle()
            board.read = True
            return wait(output)

        monkeypatch.setattr(runner, "prepare_inputs", prepared)
        monkeypatch.setattr(async_utils.AsyncOutput, "get_output", waited)

    def what_runs(self, out) -> Round | None:
        """The rows of a step, by the truth, and what the choice and the drafter will say behind them."""
        if not out.num_scheduled_tokens:
            return None
        ((name, count),) = out.num_scheduled_tokens.items()
        cached = out.scheduled_cached_reqs
        at = {**{n.req_id: n.num_computed_tokens for n in out.scheduled_new_reqs}, **dict(zip(cached.req_ids, cached.num_computed_tokens))}[name]
        chat, known = self.by_name[name], self.scheduler.requests[name].num_tokens
        self.began.setdefault(name, at)
        self.sent += 1
        a_round, truth = at >= chat.prompt, chat.truth
        words = [int(truth[at]), *chat.guesses][:count] if a_round else truth[at : at + count].tolist()
        if at + count < known:
            self.said = [], [0] * 5
        else:
            kept = next((j for j in range(1, len(words)) if words[j] != truth[at + j]), len(words)) if a_round else 1
            ends = at + kept if a_round else at + count
            nexts = [int(w) if self.random.random() < chat.right else self.random.randrange(200, 60_000) for w in truth[ends + 1 : ends + 6]]
            chat.guesses = nexts
            self.said = truth[ends + 1 - kept : ends + 1].tolist(), nexts
            self.rounds += a_round
            self.alone += a_round and count == SIX and not out.v41_concurrent and not out.has_structured_output_requests
        return Round(name, out.v41_slots[name], at, words, truth[:at].copy(), graph=a_round)

    def come(self, chat) -> None:
        chat.params.update_from_generation_config({}, EOS_TOKEN_ID)
        chat.request = Request(
            request_id=chat.name, prompt_token_ids=chat.truth[: chat.prompt].tolist(), sampling_params=chat.params, pooling_params=None,
            block_hasher=self.hasher,
        )  # fmt: skip
        self.scheduler.add_request(chat.request)

    def run(self) -> "Test":
        init_none_hash(sha256)
        self.hasher = get_request_block_hasher(16, sha256)
        s, waiting = self.scheduler, sorted((c for c in self.chats if c[1].after is None), key=lambda c: c[0])
        turns = [chat for _, chat in self.chats if chat.after is not None]
        while waiting or turns or s.has_requests():
            ready = [chat for chat in turns if hasattr(chat.after, "request") and chat.after.name not in s.requests]
            turns = [chat for chat in turns if chat not in ready]
            while waiting and (self.sent >= waiting[0][0] or not (s.has_requests() or ready)):
                ready.append(waiting.pop(0)[1])
            for chat in ready:
                self.come(chat)
            for chat in self.by_name.values():  # the front end has seen a stop string, or the client is gone
                if chat.abort is not None and self.sent >= chat.abort and chat.name in s.requests:
                    chat.abort, chat.aborted = None, True
                    s.finish_requests(chat.name, RequestStatus.FINISHED_ABORTED)
            for mine, its in zip(s.v41_multi_seq.slots.rings, self.board.runner.model_state._ring_tracks, strict=True):
                assert [getattr(mine, f) for f in core.RING] == [getattr(its, f) for f in core.RING]
            _, executed = self.engine.step()
            self.engine.post_step(executed)
            assert self.sent < 60_000
        core.check(self.chats, {chat.name: list(chat.request.output_token_ids) for _, chat in self.chats})
        return self


def lone(seed, answer=900, **more):
    return [(0, core.Chat("a-0", np.random.default_rng(seed), 700, answer, right=0.95, **more))]


def many(seed):
    """Chats that come while others write, one of them given up, one behind a long prompt."""
    rng = np.random.default_rng(100 + seed)
    at = sorted(int(x) for x in rng.integers(40, 400, 5))
    chats = [(0, core.Chat("a-0", rng, 700, 900, right=0.95)), (at[0], core.Chat("b-0", rng, 5000, 200)), (at[1], core.Chat("c-0", rng, 90, 400, abort=at[2]))]
    return chats + [(at[3], core.Chat("d-0", rng, 9000, 200, stop=True)), (at[4], core.Chat("e-0", rng, 31, 250))]


@pytest.mark.parametrize("ahead", ["off", "inputs", *ROUNDS])
@pytest.mark.parametrize("stop", [False, True], ids=["by its length", "at a stop token"])
def test_a_lone_chat(monkeypatch, ahead, stop) -> None:
    for seed in range(2):
        test = Test(monkeypatch, lone(seed, stop=stop), seed, ahead).run()
        r = test.board.runner
        if ahead == "off":
            continue
        assert r.inputs_ahead.taken >= test.alone - 1  # all but the first
        if ahead == "inputs":
            continue
        assert r.round_ahead.taken == test.board.used >= test.alone - 1 > 100
        assert r.round_ahead.launched == r.round_ahead.taken  # the worker saw the end: nothing ran for nobody
        ready = {"ready": r.round_ahead.taken, "laps": sum(n // v41_round_ahead.LAP % 2 == 0 for n in range(r.round_ahead.taken))}.get(ahead, 0)
        assert ready <= test.board.readied <= ready + 1 and r.round_ahead.ready is None  # one more: for the round behind the chat's last


def test_a_chat_that_comes_to_a_wider_graph(monkeypatch) -> None:
    """Where the tokens decide which graph the next round is, it is made ready behind them, as without the switch."""
    test = Test(monkeypatch, lone(6), 6, "ready")
    test.board.wide_from = 1000
    board = test.run().board
    ahead = board.runner.round_ahead
    assert 1 <= board.undecided <= 6 and ahead.launched == ahead.taken >= test.alone - 1
    assert ahead.taken <= board.readied + board.undecided <= ahead.taken + 1  # one more: for the round behind the chat's last


def test_old_and_new_in_laps(monkeypatch, tmp_path) -> None:
    """VLLM_V41_ROUND_CLOCK_LAPS: one server measures the old round and the new one in turns."""
    test = Test(monkeypatch, lone(5))
    clock = test.board.runner.round_clock = RoundClock(tmp_path / "clock", "pp0tp0", 16)
    monkeypatch.setattr(clock, "card", lambda mark: None)
    assert (r := test.run().board.runner).round_ahead.taken == r.inputs_ahead.taken
    laps = [16 if (n // 16) % 2 == 0 else 0 for n in range(0, test.alone + 1, 16)]
    marks = [line.split(",")[1] for line in clock.file.read_text().splitlines()] + [mark for mark, _ in clock._host]
    assert abs(r.round_ahead.taken - sum(laps)) <= 16 and marks.count("ahead") == r.round_ahead.launched and marks.count("enter") >= test.alone


@pytest.mark.parametrize("ahead", ["inputs", "round", "ready"])
@pytest.mark.parametrize("seed", range(4))
def test_chats_that_come_and_go(monkeypatch, seed, ahead) -> None:
    test = Test(monkeypatch, many(seed), seed, ahead, slots=3).run()
    r = test.board.runner
    assert r.inputs_ahead.taken and r.inputs_ahead.unused
    if ahead != "inputs":
        assert r.round_ahead.taken > 0.8 * test.alone and 0 < r.round_ahead.dropped <= 8


@pytest.mark.parametrize("ahead", ["round", "ready"])
@pytest.mark.parametrize("stop, window_blocks", [(False, 0), (True, 0), (True, 1700)], ids=["by its length", "at a stop token", "resting"])
def test_a_turn_right_after(monkeypatch, stop, window_blocks, ahead) -> None:
    for seed in range(2):
        chats = core.turns_of_a_chat(np.random.default_rng(300 + seed), stop)
        test = Test(monkeypatch, chats, seed, ahead, window_blocks=window_blocks).run()
        assert test.board.runner.round_ahead.taken > 20
        for _, chat in chats[1:4]:  # the rows a round ahead has taken from the ring were not missed
            assert chat.after.prompt + chat.after.answer - 40 <= test.began[chat.name] < chat.prompt, chat.name


@pytest.mark.parametrize("ahead", ["round", "ready"])
def test_a_stop_string(monkeypatch, ahead) -> None:
    """The front end finds it in the text and cancels the request some steps later: a round is running ahead every time."""
    chats = [(9 * n, core.Chat(f"s-{n}", np.random.default_rng(n), 60 + n, 400, right=0.95, abort=9 * n + 7)) for n in range(12)]
    test = Test(monkeypatch, chats, ahead=ahead).run()
    assert test.board.runner.round_ahead.dropped == 12


@pytest.mark.parametrize("ahead", ["round", "ready"])
def test_the_longest_chat(monkeypatch, ahead) -> None:
    """Up to the model's length, where the scheduler cuts the last guesses off."""
    for longest in range(1000, 1007):
        test = Test(monkeypatch, [(0, chat := core.Chat("a-0", np.random.default_rng(longest), 700, 400, right=0.95))], ahead=ahead, longest=longest)
        chat.aborted = True  # it ends before its answer's length
        test.run()
        assert chat.request.num_tokens == longest


def test_penalties_and_fewest_tokens(monkeypatch) -> None:
    params = SamplingParams(max_tokens=900, ignore_eos=True, repetition_penalty=1.1, min_tokens=50)
    test = Test(monkeypatch, lone(7, params=params)).run()
    assert test.board.runner.round_ahead.taken >= test.alone - 1


OTHERS = 77_777_777  # a block number that no table holds


def test_one_launch_gives_what_the_engines_three_give() -> None:
    """``following`` against prepare_pos_seq_lens, combine_sampled_and_draft_tokens and compute_slot_mappings, over cache groups of three block sizes."""
    rng, cpu, slots, longest = np.random.default_rng(3), torch.device("cpu"), 4, 5000
    sizes = [16, 128, 64]
    tables = BlockTables(sizes, slots, 64, [longest // b + 2 for b in sizes], cpu, sizes, slot_mapping_enabled=[True, False, True])
    for table in tables.block_tables:  # behind the last slot's blocks lies memory of others
        rows = torch.full((slots * table.gpu.shape[1] + 64,), OTHERS, dtype=torch.int32)
        table.gpu = rows[:-64].view(table.gpu.shape)
        table.gpu.copy_(torch.from_numpy(rng.integers(0, 9000, tuple(table.gpu.shape), dtype=np.int32)))
    tables.init_block_table_layout_tensors()
    states = NS(
        num_computed_tokens=NS(gpu=torch.zeros(slots, dtype=torch.int32)), last_sampled_tokens=torch.zeros((slots, 1), dtype=torch.int64),
        draft_tokens=torch.zeros((slots, 5), dtype=torch.int64), prefill_len=NS(gpu=torch.full((slots,), 20, dtype=torch.int32)),
    )  # fmt: skip
    buffers = InputBuffers(slots, 64, cpu)
    starts = torch.tensor([0, SIX, SIX, SIX, SIX], dtype=torch.int32)
    ends = [table.gpu.shape[1] * size for table, size in zip(tables.block_tables, sizes)]
    for trial in range(48):
        # The last eight stand at the end of a group's blocks, in the last slot: there the engine's own launch reads past them, so only the count tells.
        slot, at = (int(rng.integers(slots)), int(rng.integers(21, longest - 20))) if trial < 40 else (slots - 1, ends[2 * (trial % 2)] - trial // 2 % 4 - 1)
        states.num_computed_tokens.gpu.copy_(torch.from_numpy(rng.integers(21, longest - 20, slots, dtype=np.int32)))
        states.num_computed_tokens.gpu[slot] = at
        states.last_sampled_tokens.copy_(torch.from_numpy(rng.integers(0, 129_000, (slots, 1))))
        states.draft_tokens.copy_(torch.from_numpy(rng.integers(0, 129_000, (slots, 5))))
        places, given = torch.tensor([slot], dtype=torch.int32), []
        buffers.query_start_loc.copy_(starts)
        batch = NS(idx_mapping=places, num_tokens=SIX, num_reqs=1)
        for ordinary in (True, False)[trial >= 40 :]:
            for buffer in (buffers.input_ids, buffers.positions, tables.slot_mappings):
                buffer[..., :SIX] = -7
            if ordinary:
                prepare_pos_seq_lens(places, buffers.query_start_loc, states.num_computed_tokens.gpu, buffers.positions, buffers.seq_lens)
                combine_sampled_and_draft_tokens(
                    buffers.input_ids, places, states.last_sampled_tokens, buffers.query_start_loc, buffers.seq_lens, states.prefill_len.gpu,
                    states.draft_tokens, torch.tensor([0, SIX], dtype=torch.int32), SIX,
                )  # fmt: skip
                tables.compute_slot_mappings(places, buffers.query_start_loc[:2], buffers.positions, SIX)
            else:
                v41_inputs_ahead.following(NS(req_states=states, input_buffers=buffers, block_tables=tables), NS(batch=batch))
            given.append([x.clone() for x in (buffers.input_ids, buffers.positions, buffers.seq_lens, tables.slot_mappings)])
        assert given[0][1][:SIX].tolist() == list(range(at, at + SIX)) and int(given[0][2][0]) == at + SIX
        for a, b in zip(given[0], given[-1], strict=True):
            assert torch.equal(a, b), trial
        for group, (table, size, on) in enumerate(zip(tables.block_tables, sizes, (True, False, True), strict=True)):
            row = table.gpu[slot].tolist()
            places = [(row[p // size] if p // size < len(row) else 0) * size + p % size if on else -1 for p in range(at, at + SIX)]
            assert given[-1][3][group, :SIX].tolist() == places, (trial, group)


def test_where_the_worker_sees_an_end() -> None:
    of = v41_round_ahead.End.of
    params = SamplingParams(max_tokens=20, stop_token_ids=[7], min_tokens=3)
    params.update_from_generation_config({}, 1)
    end = of(params, 100, 1000)
    assert not end.reached([5, 6], 110) and end.reached([5, 6], 120) and end.reached([7, 6], 110) and end.reached([1], 103)
    assert not end.reached([1, 7], 102) and end.reached([1, 7], 103)  # the first of them may not count yet
    free = SamplingParams(max_tokens=None, ignore_eos=True)
    free.update_from_generation_config({}, 1)
    assert not of(free, 100, 1000).reached([1], 999) and of(free, 100, 1000).reached([1], 1000)


# -- builds broken on purpose ---------------------------------------------------------------------------------------------------------------
def mutated(folder: Path, module: ModuleType, *changes: tuple[str, str]) -> ModuleType:
    """The module with other words in it. It stands in a file: Triton's interpreter reads a kernel's source from there."""
    source = inspect.getsource(module)
    for before, after in changes:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    broken = ModuleType("broken")
    broken.__dict__.update(__name__=module.__name__)
    (file := folder / "broken.py").write_text(source)
    exec(compile(source, str(file), "exec"), broken.__dict__)
    return broken


BROKEN = {
    "the note stays": ("torch._foreach_zero_(begun.pending)", "pass"),
    "a turn's prompt takes it": ("is_round(schedule) == begun.request and not schedule.scheduled_new_reqs", "begun.request in schedule.num_scheduled_tokens"),
    "any round takes it": ("is_round(schedule) == begun.request", "is_round(schedule) is not None"),
    "pages for the round before": ("state.before_round_ahead(most)", "state.before_round_ahead(before + ROWS)"),
    "past the longest chat": ("if most > runner.max_model_len:", "if False:"),
    "the length a token short": ("(before + kept + ROWS,) * 2", "(before + kept + ROWS - 1,) * 2"),
    "the table of the round before": ("ram.begins_ahead()", "pass"),
    "run a second time": ("if begun is None:\n            return None\n", "return None\n"),
    "beside other chats, taken by them": ("if ahead is None or ahead.round.schedule.v41_concurrent:", "if ahead is None:"),
}


BROKEN_READY = {
    "kept for the round after": ("ready, self.ready = self.ready, None", "ready = self.ready"),
    "pages for the running round": BROKEN["pages for the round before"],
    "past the longest chat, made ready": BROKEN["past the longest chat"],
    "the table of the round before": BROKEN["the table of the round before"],
    "gone though the chat has ended": ("if self.ends[request].reached(tokens, length):\n            return\n", "pass\n"),
    "made ready twice": ("if ready is None:", "if True:"),
    "the note stays": BROKEN["the note stays"],
}


@pytest.mark.parametrize("name", BROKEN_READY)
def test_a_broken_ready_round_is_caught(name, monkeypatch, tmp_path) -> None:
    ahead = "laps" if name == "kept for the round after" else "ready"  # with every round made ready the next one's takes its place, and it does no harm
    modules = mutated(tmp_path, v41_round_ahead, BROKEN_READY[name]), v41_inputs_ahead
    with pytest.raises((AssertionError, RuntimeError, IndexError, ValueError)) as caught:
        for seed in range(2):
            Test(monkeypatch, many(seed), seed, ahead, slots=3, modules=modules).run()
        for longest in range(1000, 1007):
            chat = core.Chat("a-0", np.random.default_rng(longest), 700, 400, right=0.95)
            chat.aborted = True
            Test(monkeypatch, [(0, chat)], ahead=ahead, longest=longest, modules=modules).run()
        for seed in range(2):
            test = Test(monkeypatch, lone(seed, stop=True), seed, ahead, modules=modules).run()
            assert test.board.runner.round_ahead.launched == test.board.runner.round_ahead.taken, "a round for nobody"
    print(name, "->", " ".join(str(caught.value).split())[:160])


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_round_is_caught(name, monkeypatch, tmp_path) -> None:
    changes = [BROKEN[name]]
    if name == "beside other chats, taken by them":  # each guard holds without the other
        changes.append(BROKEN["any round takes it"])
    if name == "any round takes it":
        changes.append(BROKEN["beside other chats, taken by them"])
    modules = mutated(tmp_path, v41_round_ahead, *changes), v41_inputs_ahead
    with pytest.raises((AssertionError, RuntimeError, IndexError, ValueError)) as caught:
        for seed in range(4):
            Test(monkeypatch, many(seed), seed, slots=3, modules=modules).run()
        for longest in range(1000, 1007):
            chat = core.Chat("a-0", np.random.default_rng(longest), 700, 400, right=0.95)
            chat.aborted = True
            Test(monkeypatch, [(0, chat)], longest=longest, modules=modules).run()
    print(name, "->", " ".join(str(caught.value).split())[:160])


BROKEN_INPUTS = {
    "the positions of the round before": ("tl.store(positions_ptr + row, position, mask=row < ROWS)", "pass"),
    "the length of the round before": ("tl.store(length_ptr, computed + ROWS)", "pass"),
    "the token of the round before": ("tl.where(row == 0, sampled, guess)", "guess"),
    "guesses one place on": ("guesses_stride + row - 1", "guesses_stride + row"),
    "the places of the round before": ("tl.store(slot_mappings_ptr + group * slot_mappings_stride + row, place, mask=row < ROWS)", "pass"),
    "another slot's blocks": ("table + of_slot + at", "table + at"),
    "on another stream than the running round": (
        "    _following_kernel[(tables.num_kv_cache_groups,)](", "    with torch.cuda.stream(None): _following_kernel[(tables.num_kv_cache_groups,)](",
    ),
    "new blocks passed over": ("        if moved:\n", "        if False:\n"),
    "another chat's round takes them": ("is_round(schedule) != ahead.round.request", "is_round(schedule) is None"),
}
# Alone neither does harm: chats that write side by side take turns, and only the second of a chat's rounds in a row prepares another.
EVERY_ROUND = ("schedule.v41_concurrent and request != before", "False")


def test_a_launch_that_reads_past_the_blocks_is_caught(monkeypatch, tmp_path) -> None:
    broken = mutated(tmp_path, v41_inputs_ahead, ("mask=(row < ROWS) & (at < wide)", "mask=row < ROWS"))
    monkeypatch.setattr(v41_inputs_ahead, "following", broken.following)
    with pytest.raises(AssertionError, match=str(OTHERS * 16)[:6]):
        test_one_launch_gives_what_the_engines_three_give()


@pytest.mark.parametrize("name", BROKEN_INPUTS)
def test_broken_inputs_are_caught(name, monkeypatch, tmp_path) -> None:
    changes = [BROKEN_INPUTS[name]] + [EVERY_ROUND] * (name == "another chat's round takes them")
    modules = v41_round_ahead, mutated(tmp_path, v41_inputs_ahead, *changes)
    with pytest.raises((AssertionError, RuntimeError, IndexError, ValueError)) as caught:
        for seed in range(4):
            Test(monkeypatch, many(seed), seed, "inputs", slots=3, modules=modules).run()
    print(name, "->", " ".join(str(caught.value).split())[:160])
