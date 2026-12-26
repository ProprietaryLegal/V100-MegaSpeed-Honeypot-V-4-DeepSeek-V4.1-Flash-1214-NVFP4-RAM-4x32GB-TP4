# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SHADOW on both boards, without a card (run with TRITON_INTERPRET=1), or with V41_SHADOW_CARD=1 on one: then the kernels
are the compiled ones, each board has a stream of its own, and the host runs ahead of a card that is kept busy (``Card``).

The real scheduler sends the steps (tests/v1/core/test_v41_shadow.py: serve). Each board is the real GPUModelRunner with V4.1's
slots, ring positions, commits and tables, and every kernel that prepares a round, takes its result or commits its state is the
real one. Played: the layers, the graph replays, the choice, the drafter and the wires.

In place of the layers stands what they leave behind: the rows at their KV addresses, the window's ring, the Engram history and
the two-row compressor. Before a forward runs, everything it would read there is compared with the text it stands for. So a round
that ran ahead and is not used may leave nothing behind that a later one reads.

The last board lags: it runs a round only when somebody asks for the result. The first one's round ahead is therefore launched
before the round it follows is judged, as on the cards."""

import os
import pickle
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
import pytest
import torch
from torch import nn

from tests.v1.core import test_v41_shadow as core
from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels import deepseek_v41_compression as compression
from vllm.model_executor.layers import deepseek_v41_engram as engram
from vllm.models.deepseek_v41 import shadow_commit
from vllm.models.deepseek_v41.model import DeepseekV41Model
from vllm.models.deepseek_v41.pp_commit import StageCommit
from vllm.models.deepseek_v41.slots import V41Slots
from vllm.sequence import IntermediateTensors
from vllm.v1 import v41_shadow as shadow
from vllm.v1.outputs import DraftTokenIds
from vllm.v1.worker.gpu import async_utils, buffer_utils, model_runner, pp_utils
from vllm.v1.worker.gpu import v41_shadow as worker
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.kv_connector import KVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.spec_decode.dspark.v41 import Alone
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.v41_hop import SLOTS, BackSend, BackTake
from vllm.v1.worker.gpu.v41_inputs_ahead import InputsAhead
from vllm.v1.worker.gpu.v41_multi_seq import V41MultiSeqRunner
from vllm.v1.worker.gpu.v41_round_ahead import RoundAhead
from vllm.v1.worker.gpu.v41_multi_seq_state import SlotOwners

ON_CARD = os.environ.get("V41_SHADOW_CARD") == "1"
DEVICE, BLOCK, LENGTH, VOCAB = torch.device("cuda", 0) if ON_CARD else torch.device("cpu"), 16, 16384, 129280
RING, WINDOW = 256, 127
SIX = shadow.ROUND


class Card:
    """What is compared on a card is copied behind the kernels that wrote it and looked at later, so that the host is as far ahead
    of the card as in the server."""

    later: list[tuple[torch.Tensor, np.ndarray, str]] = []
    load: torch.Tensor | None = None

    @classmethod
    def busy(cls) -> None:
        """The time a board's layers take, about."""
        if cls.load is None:
            cls.load = torch.full((3072, 3072), 1e-3, device=DEVICE)
        torch.mm(cls.load, cls.load)

    @classmethod
    def look(cls) -> None:
        later, cls.later = cls.later, []
        for there, expected, what in later:
            np.testing.assert_array_equal(there.cpu().numpy(), expected, what)


def same(there: torch.Tensor, expected, what: str) -> None:
    expected = np.array(expected)
    if ON_CARD:
        Card.later.append((there.clone(), expected, what))
    else:
        np.testing.assert_array_equal(there.numpy(), expected, what)


def here(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).to(DEVICE)


class NoKernel:
    """The rows' hashes: nobody here reads them, and the interpreter is slow at them."""

    def __getitem__(self, grid):
        return lambda *a, **k: None


@pytest.fixture(autouse=True)
def host(monkeypatch):
    """Without a card: plain host buffers, one stream, every tensor passes for a card's."""

    class Buffer:
        def __init__(self, size, dtype) -> None:
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np, self.uva = self.cpu.numpy(), self.cpu

        def mark(self):
            return NS(query=lambda: True)

    monkeypatch.setattr(model_runner, "set_forward_context", lambda *a, **k: nullcontext())
    monkeypatch.setattr(worker, "require", lambda config: None)  # the core test has it
    if ON_CARD:
        return
    monkeypatch.setattr(worker, "WAIT_SECONDS", 0.0)  # what is not there now does not come
    monkeypatch.setattr(buffer_utils, "UvaBuffer", Buffer)
    monkeypatch.setattr(buffer_utils, "async_tensor_h2d", lambda data, dtype, device: torch.tensor(data, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.cuda, "Event", lambda: NS(record=lambda stream=None: None, synchronize=lambda: None))
    monkeypatch.setattr(async_utils, "stream", lambda to, back: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda tensor: True))
    monkeypatch.setattr(engram, "_hash_rows", NoKernel())
    monkeypatch.setattr(compression.tldevice, "exp", lambda x: compression.tl.exp(x))  # the interpreter has no device library


# -- what the layers leave behind ------------------------------------------------------------------------------------------------------
@dataclass
class Round:
    """Rows a board runs, and the text they stand on."""

    chat: str
    slot: int
    at: int
    words: list[int]
    before: np.ndarray = field(repr=False)  # the tokens at 0 .. at-1, as this forward must find them
    graph: bool = True


class Attention(nn.Module):
    """The two-row compressors all lie on the first board."""

    def __init__(self, first: bool) -> None:
        super().__init__()
        self.shared = NS(store=None)
        self.compressor = nn.Module()
        self.compressor.ratio = 2 if first else 1
        if first:
            self.compressor.state = compression.V41C2State(torch.ones(512))
        self.window = nn.Module()
        self.window.layer = 0
        self.window.register_buffer("window_ring", torch.full((RING, 2), -1, dtype=torch.int64))


class Inner(nn.Module):
    """A stage's own state of each chat: the real slots, commits and commit kernels, no layers. As in the server the last board
    has nothing to commit: no Engram history and no two-row compressor (contract.StagePlan.commits)."""

    commit, _commit = DeepseekV41Model.commit, DeepseekV41Model._commit
    pp_before_forward, pp_after_forward = DeepseekV41Model.pp_before_forward, DeepseekV41Model.pp_after_forward
    _ratio2_states, restore_prefix = DeepseekV41Model._ratio2_states, DeepseekV41Model.restore_prefix
    uncommitted, leaves6 = DeepseekV41Model.uncommitted, None
    v41_bind_slot = DeepseekV41Model.v41_bind_slot

    def __init__(self, first: bool, slots: int) -> None:
        super().__init__()
        self.stage = NS(commits=first, is_first=first, is_last=not first)
        self.start_layer, self.end_layer, self.tail_side, self._v41_skip_rows, self.v41_plan = 0, 1, None, 3072, None
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].attn = Attention(first)
        for name, start in (("pending_length", 0), ("pending_position", 0), ("stage_commit_count", 0)):
            self.register_buffer(name, torch.full((1,), start, dtype=torch.int64))
        self.register_buffer("pending_prefill", torch.ones(1, dtype=torch.bool))
        ones = torch.ones(2, 24, dtype=torch.int64)
        self.hash_state = (
            engram.V41EngramHashState(torch.arange(VOCAB) * 7 % 100_003, ones, ones, torch.ones(2, 4, dtype=torch.int64), max_tokens=core.CHUNK, max_context=1 << 20)
            if first
            else None
        )
        self.stage_commit = StageCommit() if first else None
        self.v41_slots = V41Slots(self, slots, None)

    # What a forward reads, and what it leaves.
    @staticmethod
    def pair(words: np.ndarray, places: np.ndarray) -> np.ndarray:
        """The compressor's two inputs of each row: any numbers that only this token at this place gives."""
        first = ((words.astype(np.int64) * 8191 + places) % 1_000_003).astype(np.float32)
        return first[:, None] + np.arange(512, dtype=np.float32)

    def reads(self, now: Round) -> None:
        at, before = now.at, now.before
        assert self.v41_slots.current == now.slot
        ring, places = self.layers[0].attn.window.window_ring, np.arange(max(0, at - WINDOW), at)
        same(ring[here(places % RING)], np.stack([places, before[places]], axis=1), "the window")
        if at == 0:
            return
        if self.hash_state is not None:
            last = [int(before[p]) * 7 % 100_003 if p >= 0 else -1 for p in range(at - 3, at)]
            same(self.hash_state.history, [*last, at], "the Engram history")
            same(self.hash_state.metadata[2], 0, "the Engram history is committed")
        for state in self._ratio2_states():
            same(torch.cat([state.position.view(-1), state.metadata[2:]]), (at, 0), "the compressor is committed")
            odd = self.pair(before[at - 1 : at], np.array([at - 1]))[0] if at % 2 else np.zeros(512, np.float32)
            same(state.partial, np.stack([odd, -odd]), "the compressor's odd row")

    def leaves(self, now: Round, prefill: bool, ids: torch.Tensor, positions: torch.Tensor) -> None:
        rows, words = len(now.words), np.asarray(now.words, np.int32)
        places = np.arange(now.at, now.at + rows)
        ring, last = self.layers[0].attn.window.window_ring, places[-RING:]
        ring[here(last % RING)] = here(np.stack([last, words[-RING:]], axis=1).astype(np.int64))
        self.pending_prefill.fill_(prefill)
        self.pending_length.fill_(rows)
        if self.hash_state is None:
            assert not [*self._ratio2_states()] and not self.stage.commits
            return
        pairs = here(self.pair(words, places) if rows <= SIX else self.pair(words[-1:], places[-1:]))
        (state,) = self._ratio2_states()
        if rows <= SIX:
            self.hash_state(ids, positions)
            state(pairs, -pairs, positions)
            return
        # A prompt chunk is committed whole: only its end counts, and the interpreter is slow.
        self.hash_state.metadata[:] = torch.tensor([now.at, rows, 1], device=DEVICE)
        self.hash_state.candidates[rows] = self.hash_state.token_map[ids[-3:].long()]
        odd = torch.zeros(512, device=DEVICE) if (now.at + rows) % 2 == 0 else pairs[-1]
        state.metadata[:] = torch.tensor([now.at, rows, 1], device=DEVICE)
        state.candidates[6] = torch.stack([odd, -odd])


# -- the wires ---------------------------------------------------------------------------------------------------------------------------
class Wires:
    """What the first board's cards have sent, in order, and the results the last one's have written into host memory."""

    def __init__(self) -> None:
        self.sent: deque[tuple[str, int, bool, torch.Tensor]] = deque()
        self.results = np.zeros((SLOTS, 32), np.int32)
        self.until = lambda turn: None  # lets the last board work until that result is there
        self.kept: Wires | None = None  # VLLM_V41_KEPT_FIRST: the results without their guesses


class Left(BackSend):
    def __init__(self, wires: Wires) -> None:
        self.wires, self.turns = wires, NS(number=0)

    def left(self, turn: int) -> np.ndarray:
        return self.wires.results[turn % SLOTS]

    def __call__(self, chosen, drafts, sampled, rejected) -> None:
        self.turns.number += 1
        words = self.wires.results[self.turns.number % SLOTS]
        six = torch.full((6,), -1, dtype=torch.int64)
        six[: chosen.shape[1]] = chosen[0].cpu()
        words[:22] = torch.cat([six, drafts[0].cpu()]).numpy().view(np.int32)
        words[22:25] = int(sampled), int(rejected), self.turns.number


class Take(BackTake):
    def __init__(self, wires: Wires) -> None:
        self.wires, self.turns, self.looks = wires, NS(number=0), 0

    def left(self, turn: int) -> np.ndarray:
        """Who looks for a result in host memory before its launch has waited for it lets the last board work."""
        self.looks += 1
        self.wires.until(turn)
        return self.wires.results[turn % SLOTS]

    def __call__(self, packet, counts) -> None:
        self.turns.number += 1
        words = self.left(self.turns.number)
        assert words[24] == self.turns.number
        packet[0] = torch.from_numpy(words[:22].copy().view(np.int64))
        counts[:, 0] = torch.from_numpy(words[22:24].copy())


class Wire:
    """The part of LeanHandoff a round ahead uses. The real one: test_v41_shadow_wire.py, and with PP_EARLY6 tests/models/test_deepseek_v41_pp_early6.py."""

    six_bulk = False
    hop_send = hop_take = object()
    early6_send = early6_take = None

    def __init__(self, wires: Wires) -> None:
        self.wires = wires

    @staticmethod
    def _round(schedule) -> tuple[str, int]:
        ((name, rows),) = schedule.num_scheduled_tokens.items()
        cached = schedule.scheduled_cached_reqs
        assert rows == SIX
        return name, dict(zip(cached.req_ids, cached.num_computed_tokens))[name] + SIX

    def shadow_send(self, schedule, output) -> None:
        self.wires.sent.append((*self._round(schedule), True, output.tensors["hidden"].clone()))

    def shadow_take(self, schedule, wanted, place):
        name, at, ahead, hidden = self.wires.sent.popleft()
        assert ahead and (name, at) == self._round(schedule)
        return {"hidden": hidden} if wanted else None


# -- a board -----------------------------------------------------------------------------------------------------------------------------
class State(DeepseekV41ModelState):
    """V4.1's state of the runner, of a model that is not there."""

    def __init__(self, inner: Inner, slots: int) -> None:
        self.rope_state, self.supports_mm_inputs, self.device = None, False, DEVICE
        self._v41_inner, self._commit, self._commit_group = inner, inner.commit, None
        self._restore_prefix, self._stage_commit = inner.restore_prefix, inner.stage_commit
        self._paged_store = self._ring_tracks = self._opens_bind = self._last_rows = self._bind_last_rows = self._prefill_skip = None
        self._snapshot_hit, self._ring_copies = True, [0, 0]
        self._rings_beside = self._rings_wait_for_drafts = self._run_ahead = self._keys_dirty = False
        self._prompt_logprobs = np.zeros(slots, np.bool_)
        self.keys_np, self.keys_gpu = np.zeros(slots, np.int64), torch.zeros(slots, dtype=torch.int64, device=DEVICE)
        self.temperature_np, self._engine_seed = np.zeros(slots, np.float32), 0

    def prepare_attn(self, batch, mode, tables, places, groups, config, for_capture=False, ubatch_id=0) -> dict[str, Any]:
        return {"layer": NS(table=tables[0], places=places[0], lengths=batch.seq_lens, upper=batch.seq_lens_cpu_upper_bound)}

    def preprocess_state(self, *a) -> None: ...

    def prepare_inputs(self, batch, states) -> dict[str, Any]:
        return {}


class Outer:
    """The model as the runner calls it."""

    def __init__(self, board: "Board", inner: Inner) -> None:
        self.model, self.v41_bind_slot, self.forward = inner, inner.v41_bind_slot, board.eager
        self.compute_logits = lambda hidden: hidden

    def __call__(self, **inputs):
        return self.forward(**inputs)


class Launches(RoundAhead):
    """VLLM_V41_ROUND_AHEAD's, and the board knows that what it is asked to run now is a round of the drafter's guesses."""

    def launch(self) -> None:
        board = self.runner.board
        board.shadow_round, board.now = board.now, board.next_round()
        super().launch()
        board.prelaunched, board.now = (None if self.begun is None else board.now), board.shadow_round


class Board:
    def __init__(self, first: bool, slots: int, wires: Wires, blocks: dict[str, list[int]]) -> None:
        self.first, self.wires, self.blocks = first, wires, blocks
        with DEVICE:
            self.inner = Inner(first, slots)
        self.stream = torch.cuda.Stream() if ON_CARD else NS(wait_stream=lambda stream: None, wait_event=lambda event: None)
        self.kv = np.full(60_001 * BLOCK, -1, np.int32)
        self.hidden = torch.zeros(core.CHUNK, 2, dtype=torch.int64, device=DEVICE)  # what a graph gives lies in one place
        self.now: Round | None = None  # the step's round, then the one ahead of it
        self.last: Round | None = None
        self.ahead: Round | None = None  # the last round run in an empty step
        self.expects: bool | None = None
        self.says: tuple[list[int], list[int]] = ([], [])
        self.replays, self.window_only = 0, False
        self.prelaunched: Round | None = None  # VLLM_V41_ROUND_AHEAD's, until its step
        self.used = 0  # of those, by their step
        self.runner = self._runner(slots)

    def _runner(self, slots: int) -> GPUModelRunner:
        r = GPUModelRunner.__new__(GPUModelRunner)
        r.device, r.max_num_reqs, r.num_speculative_steps = DEVICE, slots, 5
        r.req_states = RequestState(slots, LENGTH, core.CHUNK, 5, VOCAB, DEVICE)
        r.input_buffers = InputBuffers(slots, core.CHUNK, DEVICE)
        r.block_tables = BlockTables([BLOCK], slots, core.CHUNK, [LENGTH // BLOCK], DEVICE, [BLOCK])
        r.kv_cache_config = NS(kv_cache_groups=[NS(layer_names=["layer"])])
        r.kv_connector, r.attn_groups, r.vllm_config = KVConnector(), [], NS(kernel_config=NS(sm70_greedy_verify=False))
        r.mixed_prefill_timer = NS(begin=lambda output: None, mark_cuda_graph=lambda: None, finish=lambda: None)
        r._step_profiler = NS(enabled=False, start_context=lambda context: None, finish_context=lambda *a: None, report=lambda context: None)
        r.eplb, r.lora_state = NS(step=lambda **k: None), NS(add_request=lambda *a: None, remove_request=lambda name: None)
        for name in (
            "encoder_cache lookup_drafts sampler prompt_logprobs_worker lora_config prefix_anchor_lens_buffer _ple_offload_connector "
            "prefill_overlap _pp_stage_hooks v41_forward_launched execute_model_state inputs_ahead speculator structured_outputs_worker "
            "_ple_draft_ring _sm70_v2_mtp_profile_pending intermediate_tensors round_ahead round_clock"
        ).split():
            setattr(r, name, None)
        r.use_pp, r.is_first_pp_rank, r.is_last_pp_rank = True, self.first, not self.first
        r.use_dcp = r.is_encoder_decoder = r.supports_mm_inputs = r.v41_run_ahead = r.v41_in_place = r.use_async_scheduling = False
        r.use_aux_hidden_state_outputs = r._sm70_greedy_capability = False
        r.dp_size, r.dp_rank = 1, 0
        r.main_stream, r.output_copy_stream = self.stream, torch.cuda.Stream() if ON_CARD else self.stream
        r.model = Outer(self, self.inner)
        r.model_state = State(self.inner, slots)
        r.model_state._ring_slots()  # every slot's track, from the start
        r._live_rows = NS(expect=self._expect)
        r.cudagraph_manager = NS(dispatch=self._dispatch, select_attention_graph=self._select, run_fullgraph=self._graph)

        handler = pp_utils.PPHandler.__new__(pp_utils.PPHandler)
        handler.is_last_rank, handler.last_rank = not self.first, 1
        handler.max_sample_len, handler.max_draft_len, handler.packet_width, handler.device = 6, 5, 11, DEVICE
        handler.main_stream = self.stream
        handler.broadcast_stream = torch.cuda.Stream() if ON_CARD else NS(wait_stream=lambda stream: None, record_event=lambda: object())
        handler.queue = pp_utils.deque([None] * 2 if self.first else [])
        handler.req_idx_gen_np, handler.broadcast_group = np.zeros(slots, dtype=np.int32), None
        handler.back, handler.back_late = (Take(self.wires), True) if self.first else (Left(self.wires), False)
        if self.wires.kept is not None:
            handler.kept = Take(self.wires.kept) if self.first else Left(self.wires.kept)
            handler.no_drafts = torch.full((1, 5), -1, dtype=torch.int64, device=DEVICE)
        r.pp_handler = handler

        adapter = V41MultiSeqRunner.__new__(V41MultiSeqRunner)
        adapter.runner, adapter.state, adapter.capacity, adapter.owners = r, r.model_state, slots, SlotOwners(slots)
        adapter.managers, adapter._store_checked = [], True
        r.v41_multi_seq = adapter
        if self.first:
            r._pp_stage_hooks = (self._hook, self.inner.pp_after_forward)
            r.inputs_ahead = InputsAhead(r, check=False)
            r.board, r.max_model_len = self, LENGTH
            if envs.VLLM_V41_ROUND_AHEAD:
                r.round_ahead = Launches(r, r.inputs_ahead)
        else:
            self._last_board(r)
        r.shadow = worker.Shadow(r, Wire(self.wires))
        return r

    # --- steps
    def step(self, out, now: Round | None, received: torch.Tensor | None = None):
        """One step: the six tokens it had run ahead on, or None, and what a forward gives to hand on."""
        self.now = now
        if now is None and self.last is not None:  # an empty step: at most the round behind the last one
            last = self.last
            self.now = replace(last, at=last.at + SIX, words=[], before=np.concatenate([last.before, last.words]).astype(np.int32))
        began, ran = self.replays, None
        if out.v41_begun:
            ran = self.ahead
            assert ran is not None and (ran.chat, ran.slot, ran.at) == (now.chat, now.slot, now.at)
            np.testing.assert_array_equal(ran.before, now.before)
            self.now = ran
        early, self.prelaunched = self.prelaunched, None
        if self.runner.round_ahead is not None:  # Worker.execute_model
            self.runner.round_ahead.step(out)
            if self.runner.round_ahead.begun is not None:
                assert (early.chat, early.slot, early.at, early.words) == (now.chat, now.slot, now.at, list(now.words)) and ran is None
                np.testing.assert_array_equal(early.before, now.before)
            else:
                early = None
        output = self.runner.execute_model(out, None if received is None else IntermediateTensors({"hidden": received}))
        if now is None:
            self.ahead = self.now if self.replays - began > (self.prelaunched is not None) else None
            return None, None
        self.used += early is not None
        assert self.replays - began == int(now.graph and ran is None and early is None), "a round is run once"
        self.last = self.now
        return ran and ran.words, output.tensors["hidden"].clone() if self.first and ran is None else None

    def next_round(self) -> Round:
        """What follows the last round on the drafter's guesses, from its result."""
        last, words = self.last, self.wires.results[self.runner.pp_handler.back.turns.number % SLOTS]
        kept = int(words[22])
        before = np.concatenate([last.before, last.words[:kept]]).astype(np.int32)
        return replace(last, at=last.at + kept, words=[int(words[2 * (kept - 1)]), *words[12:22:2].tolist()], before=before)

    # --- the graphs and the layers
    def _dispatch(self, num_reqs: int, num_tokens: int, uniform: int | None) -> BatchExecutionDescriptor:
        return BatchExecutionDescriptor(CUDAGraphMode.NONE if uniform is None else CUDAGraphMode.FULL, num_tokens, num_reqs, uniform)

    def _select(self, desc: BatchExecutionDescriptor, upper: torch.Tensor) -> BatchExecutionDescriptor:
        if upper.dtype == torch.int32 and self.runner.round_ahead is not None and self.now is not self.last:
            assert self.last.at + 1 + SIX <= int(upper) <= self.last.at + 2 * SIX or self.now.at + SIX == int(upper), "the length it may have"
            return desc
        assert upper.tolist() == [self.now.at + desc.num_tokens], "the host's length"
        return desc

    def _hook(self, names: list[str], computed: list[int]) -> None:
        assert (names, computed) == ([self.now.chat], [self.now.at]), "the host's count"
        self.inner.pp_before_forward(names, computed)

    def _expect(self, on: bool) -> None:
        self.expects = on

    def _graph(self, desc: BatchExecutionDescriptor):
        now, buffers = self.now, self.runner.input_buffers
        if not now.words:  # the round ahead: what it is to be run on both boards found by themselves
            now.words = self.runner.shadow.side.copy(None).words.tolist()
        assert self.expects is True and desc.num_tokens == len(now.words)
        self.expects = None
        self.replays += 1
        same(buffers.seq_lens[:1], [now.at + len(now.words)], "the length")
        same(buffers.query_start_loc[:2], [0, len(now.words)], "the rows")
        table = self.runner.block_tables.input_block_tables[0][0]
        self._rows(now, False, buffers.input_ids[: len(now.words)], buffers.positions[: len(now.words)], self.runner.block_tables.slot_mappings[0], table)
        return self._gives(now)

    def eager(self, input_ids, positions, inputs_embeds, intermediate_tensors=None):
        now = self.now
        buffers, tables = self.runner.input_buffers, self.runner.block_tables
        ids = buffers.input_ids[: len(now.words)]
        assert (input_ids is not None) == self.first
        self._rows(now, not now.graph, ids, positions, tables.slot_mappings[0], tables.input_block_tables[0][0])
        return self._gives(now)

    def _rows(self, now: Round, prefill: bool, ids: torch.Tensor, positions: torch.Tensor, places: torch.Tensor, table: torch.Tensor) -> None:
        rows, blocks = len(now.words), np.asarray(self.blocks[now.chat])
        at = np.arange(now.at + rows)
        address = blocks[at // BLOCK] * BLOCK + at % BLOCK
        if ON_CARD:
            Card.busy()
        same(ids, now.words, "the tokens")
        same(positions, at[now.at :], "the positions")
        same(places[:rows], address[now.at :], "where the rows go")
        same(table[: len(blocks)], blocks, "the blocks")
        low = max(0, now.at - WINDOW) if self.window_only else 0
        np.testing.assert_array_equal(self.kv[address[low : now.at]], now.before[low:], "the rows before")
        self.inner.reads(now)
        if not self.first:
            handed = self.runner.intermediate_tensors.tensors["hidden"][:rows]
            same(handed, self._sum(now, 1), "what the first board handed on")
        self.kv[address[now.at :]] = now.words
        self.inner.leaves(now, prefill, ids, positions)

    @staticmethod
    def _sum(now: Round, stage: int) -> np.ndarray:
        """A stage's hidden rows: this token at this place."""
        return np.stack([np.asarray(now.words, np.int64) * 4 + stage, np.arange(now.at, now.at + len(now.words))], axis=1)

    def _gives(self, now: Round):
        out = self.hidden[: len(now.words)].copy_(torch.from_numpy(self._sum(now, 1 if self.first else 2)))
        return IntermediateTensors({"hidden": out}) if self.first else out

    # --- the last board's choice and drafter
    def _last_board(self, r: GPUModelRunner) -> None:
        r.intermediate_tensors = IntermediateTensors({"hidden": torch.zeros(core.CHUNK, 2, dtype=torch.int64, device=DEVICE)})
        board = self

        class Sampler:
            penalties_state = NS(output_bin_counts=None)
            sampling_states = NS(temperature=NS(gpu=torch.zeros(1)), seeds=NS(gpu=torch.zeros(1)))
            add_request = apply_staged_writes = staticmethod(lambda *a: None)

            def __call__(self, logits, batch) -> SamplerOutput:
                return board._choice(logits, batch, 1)

        r.sampler, r.rejection_sampler = Sampler(), object()
        r.speculator = NS(
            draft_logits=None, supports_mm_inputs=False, prepare_target_context=lambda *a: None, trace_target_output=lambda *a: None,
            rejected_later=lambda batch: None, keep_books=lambda *a: False,  # the runner keeps the books
            chosen_alone=lambda batch: Alone(int(batch.idx_mapping_np[0]), None) if batch.num_draft_tokens else None,
            try_sample_target=lambda model, sampler, hidden, batch, grammar, allow_graph: self._choice(hidden, batch, SIX), propose=self._propose,
        )  # fmt: skip
        r.prompt_logprobs_worker = NS(add_request=lambda *a: None, remove_request=lambda name: None, compute_prompt_logprobs=lambda *a: {})
        r.draft_tokens_handler = NS(
            set_draft_tokens=lambda batch, drafts, num_draft_tokens: None,
            get_draft_tokens=lambda: DraftTokenIds([self.now.chat], [self.says[1]]),
        )

    def _its_round(self, batch) -> None:
        """The batch and the buffers still hold the round that is judged."""
        now, rows = self.now, len(self.now.words)
        assert batch.req_ids == [now.chat] and batch.num_computed_tokens_np.tolist() == [now.at]
        assert batch.copied == (now is self.ahead)
        same(batch.input_ids[:rows], now.words, "the judged tokens")
        same(batch.positions[:rows], range(now.at, now.at + rows), "their positions")
        same(self.hidden[:rows], self._sum(now, 2), "what the round gave")

    def _choice(self, hidden: torch.Tensor, batch, width: int) -> SamplerOutput:
        self._its_round(batch)
        tokens, rows = self.says[0], self._sum(self.now, 2)
        same(hidden, rows if batch.num_draft_tokens else rows[-1:], "the rows to choose from")
        chosen = torch.full((1, width), -1, dtype=torch.int64)
        chosen[0, : len(tokens)] = torch.tensor(tokens, dtype=torch.int64)
        return SamplerOutput(chosen.to(DEVICE), None, None, torch.tensor([max(1, len(tokens))], dtype=torch.int32, device=DEVICE))

    def _propose(self, batch, attention, places, hidden, aux, sampled, rejected, last_sampled, next_prefill, *a, **k) -> torch.Tensor:
        self._its_round(batch)
        now, blocks = self.now, self.blocks[self.now.chat]
        meta = attention["layer"]
        assert meta.upper.tolist() == [now.at + len(now.words)]
        same(meta.table[0, : len(blocks)], blocks, "the drafter's blocks")
        at = np.arange(now.at, now.at + len(now.words))
        same(places["layer"][: len(now.words)], np.asarray(blocks)[at // BLOCK] * BLOCK + at % BLOCK, "where the drafter's rows go")
        if tokens := self.says[0]:
            index, end = int(batch.idx_mapping_np[0]), now.at + (len(tokens) if now.graph else len(now.words))
            text = self.runner.req_states.all_token_ids.gpu[index]
            same(text[: now.at + 1], [*now.before, now.words[0]], "the chat's text")
            same(text[end + 1 - len(tokens) : end + 1], tokens, "its new end")
            same(last_sampled[index].view(-1), tokens[-1:], "its last token")
        guesses = torch.tensor([self.says[1]], dtype=torch.int64, device=DEVICE)
        if self.runner.copied_guesses is not None and batch.num_draft_tokens:
            guesses[0, 1:] = 0  # the drafter knows the first one only
        return guesses


class Copies:
    """In CopiedGuesses' place on the last board: brings the four guesses the drafter there does not know (Board._propose)."""

    def __init__(self, board: Board) -> None:
        self.board, self.new, self.brought = board, set(), 0

    def started(self, slot: int) -> None:
        self.new.add(slot)

    def __call__(self, slot: int, bound: int, guesses: torch.Tensor, coupling) -> None:
        now, says, total = self.board.now, self.board.says, int(self.board.runner.req_states.total_len.gpu[slot])
        assert slot in self.new and self.board.runner.req_states.index_to_req_id[slot] == now.chat
        assert now.at + 1 + len(says[0]) == total <= bound <= now.at + 1 + SIX, "the text's length and its bound"
        guesses[1:] = torch.tensor(says[1][1:])
        self.brought += 1


# -- both ----------------------------------------------------------------------------------------------------------------------------------
@dataclass
class Job:
    """A step the last board has still to run."""

    out: bytes
    now: Round | None
    ran: list[int] | None
    says: tuple[list[int], list[int]] | None = None
    answer: Any = None
    done: bool = False


class Pair:
    """core.serve's two boards, with the workers' own code in them."""

    def __init__(self, monkeypatch, slots: int) -> None:
        self.wires, self.blocks, self.jobs = Wires(), {}, deque()
        if envs.VLLM_V41_KEPT_FIRST:
            self.wires.kept = Wires()
            self.wires.kept.until = partial(self._until, self.wires.kept)
        self.first, self.last = Board(True, slots, self.wires, self.blocks), Board(False, slots, self.wires, self.blocks)
        self.wires.until = partial(self._until, self.wires)
        self.early = 0  # rounds run ahead before the one before them was judged

    def _until(self, wires: Wires, turn: int) -> None:
        while wires.results[turn % SLOTS][24] != turn:
            self._work()

    def _work(self) -> None:
        """The last board runs its next step."""
        self.last.stream.wait_stream(self.first.stream)
        with torch.cuda.stream(self.last.stream):
            self._its_step(self.jobs.popleft())

    def _its_step(self, job: Job) -> None:
        board, out, received = self.last, pickle.loads(job.out), None
        if job.now is not None and not out.v41_begun:
            name, at, ahead, received = self.wires.sent.popleft()
            assert (name, at, ahead) == (job.now.chat, job.now.at, False)
        ran, _ = board.step(out, job.now, received)
        assert ran == job.ran, "both boards ran the same tokens"
        if job.now is not None:
            assert job.says is not None
            board.says = job.says
            job.answer = board.runner.sample_tokens(None)
            assert job.answer.sampled_token_ids == [job.says[0]] and job.answer.req_ids == [job.now.chat]
        job.done = True

    def catch_up(self) -> None:
        while self.jobs:
            self._work()

    def step(self, out, now):
        with torch.cuda.stream(self.first.stream):
            return self._step(out, now)

    def _step(self, out, now):
        if now is not None:
            self.catch_up()
            if len(Card.later) > 4000:
                Card.look()
        for new in out.scheduled_new_reqs:
            self.blocks[new.req_id] = list(new.block_ids[0])
        cached = out.scheduled_cached_reqs
        for name, fresh in zip(cached.req_ids, cached.new_block_ids):
            self.blocks[name] += [] if fresh is None else fresh[0]
        sent, round_ = pickle.dumps(out), None
        if now is not None:
            truth, name = now.chat.truth, now.chat.name
            words = truth[now.at : now.at + now.count].tolist() if now.words is None else now.words
            round_ = Round(name, out.v41_slots[name], now.at, words, truth[: now.at].copy(), graph=now.words is not None)
        waits = len(self.jobs)
        ran, hidden = self.first.step(pickle.loads(sent), round_)
        if self.first.ahead is not None and now is None:
            self.early += waits > 0
        if hidden is not None:
            self.wires.sent.append((round_.chat, round_.at, False, hidden))
        if round_ is not None:
            assert self.first.runner.sample_tokens(None) is not None
        self.jobs.append(Job(sent, None if round_ is None else replace(round_), ran))
        return None if ran is None else np.asarray(ran, np.int32)

    def chosen(self, tokens, guesses):
        job = self.jobs[-1]
        job.says = tokens, guesses

        def brings():
            while not job.done:
                self._work()
            return job.answer

        return brings

    def rings(self):
        self.catch_up()
        return [board.runner.model_state._ring_tracks for board in (self.first, self.last)]


def run(monkeypatch, chats, seed, pair=Pair, kept_first=False, **options):
    monkeypatch.setenv("VLLM_V41_KEPT_FIRST", str(int(kept_first)))
    texts, counted, pair = core.serve(monkeypatch, chats, seed, pair=pair, look=0.5, **options)
    core.check(chats, texts)
    pair.catch_up()
    Card.look()
    return counted, pair


@pytest.mark.parametrize("round_ahead", [False, True], ids=["", "round ahead"])
@pytest.mark.parametrize("seed", range(3))
def test_a_lone_chat(monkeypatch, seed, round_ahead) -> None:
    lines: list[str] = []
    monkeypatch.setattr(worker.logger, "info", lambda text, *values: lines.append(text % values))
    counted, pair = run(monkeypatch, [(0, core.Chat("a-0", np.random.default_rng(seed), 700, 900, right=0.95))], seed, round_ahead=round_ahead, kept_first=round_ahead and seed > 0)
    assert counted["begun"] == counted["hits"] > 0.1 * counted["rounds"] and counted["copies"] > counted["hits"]
    if (kept := pair.first.runner.pp_handler.kept) is not None:  # looked at in the empty steps that found a shadow standing, and taken once a round
        assert kept.looks - kept.turns.number >= counted["copies"] and kept.turns.number == pair.first.runner.pp_handler.back.turns.number
    assert pair.early > 0.3 * counted["copies"]  # the first board did not wait for the answer
    for board in (pair.first, pair.last):
        said = board.runner.shadow.counted
        assert (said.offers, said.taken) == (counted["offers"], counted["begun"])
    # The log: each board's own count at every power of two, the first line after one round.
    first, offers = pair.first.runner.shadow.counted, counted["offers"]
    ended = [line for line in lines if "started ahead here" in line]
    assert ended[0].split(": ")[1].startswith("1 rounds") and len(ended) == (first.taken + first.dropped).bit_length()
    assert sum("rounds looked for a copy" in line for line in lines) == offers.bit_length()
    # Only the first board runs a round for nothing: a copy that was not right, and with round_ahead one behind the chat's end.
    assert pair.first.replays - pair.last.replays - (counted["copies"] - counted["hits"]) in ((0, 1) if round_ahead else (0,))
    if round_ahead:  # a round is run ahead of its step either way: on copied words, or on the guesses once the copy was wrong
        assert pair.first.used > 0.9 * (counted["offers"] - counted["begun"])


@pytest.mark.parametrize("seed", range(4))
def test_chats_that_come_and_go(monkeypatch, seed) -> None:  # the odd ones with VLLM_V41_ROUND_AHEAD
    """Another chat's steps while a round stands, a chat given up, slots with an old window, answers that end inside a round."""
    rng = np.random.default_rng(200 + seed)
    at = sorted(int(x) for x in rng.integers(20, 330, 5))
    chats = [(0, core.Chat("a-0", rng, 700, 900, right=0.95))]
    chats += [(at[0], core.Chat("b-0", rng, 4500, 150, right=0.95)), (at[1], core.Chat("c-0", rng, 90, 400, abort=at[2]))]
    chats += [(at[3], core.Chat("d-0", rng, 300, 120)), (at[4], core.Chat("e-0", rng, 31, 150, right=0.95))]
    counted, _ = run(monkeypatch, chats, seed, slots=3, round_ahead=seed % 2 == 1, kept_first=seed > 1)
    assert 0 < counted["begun"] <= counted["hits"] < counted["copies"] < counted["offers"] < counted["rounds"]


@pytest.mark.parametrize("round_ahead", [False, True], ids=["", "round ahead"])
@pytest.mark.parametrize("ends", [False, True], ids=["another chat", "given up"])
def test_the_last_board_throws_a_round_away(monkeypatch, ends, round_ahead) -> None:
    """It runs a round ahead only when that is the chat's next one. Still another step may come first: the prompt of another chat, or
    the chat is given up and a new one takes its slot in the same step. A lone chat never shows it; two ended the server on 2026-12-26."""
    rng = np.random.default_rng(400)
    if ends:
        chats = [(at - 24.5, core.Chat(f"a{at}-0", rng, 60 + 2 * at, 400, right=0.95, abort=at + 0.5)) for at in range(25, 126, 25)]
        chats += [(125.5, core.Chat("b-0", rng, 90, 60))]
    else:
        chats = [(0, core.Chat("a-0", rng, 300, 420, right=0.95))]
        chats += [(15.5 + 12 * k, core.Chat(f"b{k}-0", rng, 20 + 9 * k, 7)) for k in range(5)]
    _, pair = run(monkeypatch, chats, int(ends), slots=1 if ends else 2, round_ahead=round_ahead, kept_first=round_ahead)
    assert pair.last.runner.shadow.counted.dropped > 2


@pytest.mark.parametrize("round_ahead", [False, True], ids=["", "round ahead"])
@pytest.mark.parametrize("stop, window_blocks", [(False, 0), (True, 0), (True, 1700)], ids=["by its length", "at a stop token", "resting"])
def test_a_turn_right_after(monkeypatch, stop, window_blocks, round_ahead) -> None:
    """The next turn comes while a round of the last one may still stand, and starts in the state it left."""
    monkeypatch.setattr(Board, "window_only", property(lambda board: bool(window_blocks), lambda board, value: None), raising=False)
    chats = core.turns_of_a_chat(np.random.default_rng(300 + stop), stop)
    counted, _ = run(monkeypatch, chats, int(stop), window_blocks=window_blocks, round_ahead=round_ahead, kept_first=round_ahead)
    assert 0 < counted["begun"] <= counted["hits"]
    assert all(chat.began >= chat.after.prompt + chat.after.answer - 40 for _, chat in chats[1:4])


class Copying(Pair):
    def __init__(self, monkeypatch, slots: int) -> None:
        super().__init__(monkeypatch, slots)
        self.last.runner.copied_guesses = Copies(self.last)


@pytest.mark.parametrize("on, round_ahead", [(True, False), (True, True), (False, False)], ids=["", "round ahead", "no shadow"])
def test_guesses_copied_from_the_chat(monkeypatch, on, round_ahead) -> None:
    """VLLM_V41_COPY_GUESSES: what it puts in the drafter's place is what both boards run next, what is judged, and what a shadow is looked for behind."""
    chats = [(0, core.Chat("a-0", np.random.default_rng(1), 700, 600, right=0.95)), (60, core.Chat("b-0", np.random.default_rng(2), 90, 200, right=0.95))]
    counted, pair = run(monkeypatch, chats, 1, pair=Copying, slots=2, on=on, round_ahead=round_ahead, kept_first=round_ahead)
    assert pair.last.runner.copied_guesses.brought > 0.9 * counted["rounds"]
    assert (counted["hits"] > 0.1 * counted["rounds"]) == on


def test_without_the_switch_nothing_is_run_ahead(monkeypatch) -> None:
    counted, pair = run(monkeypatch, [(0, core.Chat("a-0", np.random.default_rng(2), 700, 300, right=0.95))], 2, on=False)
    assert pair.first.replays == pair.last.replays == counted["rounds"] and pair.first.ahead is None


# -- builds that are broken ----------------------------------------------------------------------------------------------------------------
def broken():
    commit, held = shadow_commit.ShadowCommit, worker.Shadow
    run_ahead, late, taken = held._run, commit.put_by, held.take

    def only_held(self):
        self.hold()
        self._late = [self.model._commit]

    def old_count(self, offered, stands, received):
        states = self.runner.req_states
        prepared, before = worker.prepared, states.num_computed_tokens_np.copy()

        def other(runner, schedule, desc):
            states.num_computed_tokens_np[:] = before
            return prepared(runner, schedule, desc)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(worker, "prepared", other)
            return run_ahead(self, offered, stands, received)

    def drafters_tokens(self, offered, stands, received):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(worker, "async_copy_to_gpu", lambda x, out: out)
            return run_ahead(self, offered, stands, received)

    def old_blocks(self, out):
        ran = self._ran
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(worker, "with_attention", lambda runner, batch, desc: ran.inputs)
            return taken(self, out)

    def early_late(self):
        late(self)
        self._late = self._late[1:]  # the Engram history is forgotten

    def stays(self):
        self.state.late_commit = None

    yield "a round behind a dropped one", held, "drop", stays
    yield "a right copy is taken for a wrong one", held, "is_next", lambda self: False
    yield "the count that comes late is taken from the round ahead", commit, "put_by", only_held
    yield "the history's late count is not taken", commit, "put_by", early_late
    yield "a dropped round stays pending", commit, "drop", lambda self: None
    yield "the host's count is the round's before", held, "_run", old_count
    yield "the drafter's guesses instead of the copy", held, "_run", drafters_tokens
    yield "the ring's low end stays", State, "ring_touched", lambda self, upto: None
    yield "new blocks are not seen", held, "take", old_blocks


@pytest.mark.parametrize("name, where, part, value", list(broken()), ids=lambda x: x if isinstance(x, str) and " " in x else "")
def test_a_broken_build_is_caught(name, where, part, value, monkeypatch) -> None:
    monkeypatch.setattr(where, part, value)
    with pytest.raises(Exception):  # noqa: B017: an assertion here, or one of the engine's own
        for seed in range(3):
            run(monkeypatch, [(0, core.Chat("a-0", np.random.default_rng(seed), 700, 900, right=0.95))], seed, round_ahead=where is held and part in ("drop", "is_next"))
