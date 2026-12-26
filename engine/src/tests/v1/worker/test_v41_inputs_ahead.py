# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INPUTS_AHEAD: a stage's own steps, through GPUModelRunner's execute_model and sample_tokens.

The runner's tables, its ring of results and every kernel are the real ones (Triton's interpreter; run with TRITON_INTERPRET=1). Played: the
model, the graph, the last stage's answer, and the scheduler. The scheduler of this file keeps the truth itself (which tokens a chat has,
where its blocks are), so a graph's inputs are compared with that and not with what the other way of preparing them gives."""

import importlib.util
from collections.abc import Callable, Iterator
from contextlib import nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.sequence import IntermediateTensors
from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
from vllm.v1.worker.gpu import block_table, buffer_utils, model_runner, pp_utils
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBuffers
from vllm.v1.worker.gpu.kv_connector import KVConnector
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.gpu.v41_inputs_ahead import InputsAhead
from vllm.v1.worker.gpu.v41_multi_seq import V41MultiSeqRunner
from vllm.v1.worker.gpu.v41_multi_seq_state import SlotOwners

CPU, CHATS, LENGTH, CHUNK, BLOCK = torch.device("cpu"), 4, 4096, 64, 16


@pytest.fixture(autouse=True)
def host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a card: plain host buffers, one stream."""

    class Buffer:
        def __init__(self, size, dtype) -> None:
            self.cpu = torch.zeros(size, dtype=dtype)
            self.np, self.uva = self.cpu.numpy(), self.cpu

        def mark(self) -> SimpleNamespace:
            return SimpleNamespace(query=lambda: True)

    monkeypatch.setattr(buffer_utils, "UvaBuffer", Buffer)
    monkeypatch.setattr(buffer_utils, "async_tensor_h2d", lambda data, dtype, device: torch.tensor(data, dtype=dtype))
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: None)
    monkeypatch.setattr(model_runner, "set_forward_context", lambda *a, **k: nullcontext())


@dataclass
class Chat:
    """The truth about one chat."""

    name: str
    slot: int
    tokens: list[int]
    prompt: int
    limit: int
    computed: int = 0
    drafts: list[int] = field(default_factory=lambda: [0] * 5)
    blocks: list[int] = field(default_factory=list)
    free_at: int = 0  # the step it may be scheduled in again
    known: bool = False  # the workers have it
    given: int = 0  # blocks the workers know

    @property
    def writes(self) -> bool:
        return self.computed >= self.prompt


class Stage:
    """The first of ``stages`` boards: real steps, played model. ``wrong`` holds what a graph was given otherwise than the truth says."""

    lookahead = 0  # rows behind a step's own that its blocks reach

    def __init__(self, stages: int, seed: int, switch: str) -> None:
        self.stages, self.random = stages, np.random.default_rng(seed)
        self.chats: dict[str, Chat] = {}
        self.slots: dict[str, int] = {}  # of every chat there was
        self.step = self.rounds = self.names = self.next_block = 0
        self.done: list[str] = []
        self.running: Chat | None = None
        self.answer: tuple[list[int], list[int]] | None = None
        self.runner = self._runner(switch)

    def _runner(self, switch: str) -> GPUModelRunner:
        r = GPUModelRunner.__new__(GPUModelRunner)
        r.device, r.max_num_reqs, r.num_speculative_steps = CPU, CHATS, 5
        r.req_states = RequestState(CHATS, LENGTH, CHUNK, 5, 50_000, CPU)
        r.input_buffers = InputBuffers(CHATS, CHUNK, CPU)
        r.block_tables = BlockTables([BLOCK], CHATS, CHUNK, [LENGTH // BLOCK], CPU, [BLOCK])
        r.block_tables.init_block_table_layout_tensors()
        r.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(layer_names=["layer"])])
        r.kv_connector, r.attn_groups = KVConnector(), []
        r.mixed_prefill_timer = SimpleNamespace(begin=lambda output: None, mark_cuda_graph=lambda: None)
        r._step_profiler = SimpleNamespace(enabled=False, start_context=lambda context: None, finish_context=lambda *a: None)
        r.eplb = SimpleNamespace(step=lambda **k: None)
        r.lora_state = SimpleNamespace(add_request=lambda *a: None, remove_request=lambda name: None)
        r.vllm_config, r.model = None, self._eager
        r.model_state = SimpleNamespace(
            add_request=lambda index, request: None,
            apply_staged_writes=lambda: None,
            preprocess_state=lambda *a: None,
            postprocess_state=self._committed,
            prepare_inputs=lambda batch, states: {},
            prepare_attn=lambda batch, mode, tables, slots, groups, config: {},
            supports_early_input_preparation=False,
        )
        for name in (
            "encoder_cache lookup_drafts sampler prompt_logprobs_worker lora_config prefix_anchor_lens_buffer _ple_offload_connector "
            "prefill_overlap _pp_stage_hooks _live_rows v41_forward_launched execute_model_state inputs_ahead round_ahead"
        ).split():
            setattr(r, name, None)
        r.use_pp = r.is_first_pp_rank = True
        r.use_dcp = r.is_last_pp_rank = r.is_encoder_decoder = r.supports_mm_inputs = r.v41_run_ahead = False
        r.use_async_scheduling, r.dp_size, r.dp_rank = False, 1, 0
        r.get_model = lambda: SimpleNamespace(model=SimpleNamespace())  # type: ignore[method-assign]
        r._pp_stage_hooks = (self._before, lambda *a: None)
        r.cudagraph_manager = SimpleNamespace(
            dispatch=self._dispatch, select_attention_graph=self._select, run_fullgraph=self._graph
        )

        handler = pp_utils.PPHandler.__new__(pp_utils.PPHandler)
        handler.is_last_rank, handler.last_rank = False, self.stages - 1
        handler.max_sample_len, handler.max_draft_len, handler.packet_width, handler.device = 6, 5, 11, CPU
        handler.main_stream = SimpleNamespace(wait_event=lambda event: None)
        handler.broadcast_stream = SimpleNamespace(wait_stream=lambda stream: None, record_event=lambda: object())
        handler.queue = pp_utils.deque([None] * self.stages)
        handler.req_idx_gen_np = np.zeros(CHATS, dtype=np.int32)
        handler.back, handler.kept, handler.back_late, handler.broadcast_group = None, None, False, None
        r.pp_handler = handler

        slots = V41MultiSeqRunner.__new__(V41MultiSeqRunner)
        slots.runner, slots.capacity, slots.owners = r, CHATS, SlotOwners(CHATS)
        slots.state, slots._store_checked = SimpleNamespace(v41_store_worker=None), True
        slots.bind = self._bind  # type: ignore[method-assign]
        r.v41_multi_seq = slots
        if switch != "0":
            r.inputs_ahead = InputsAhead(r, check=switch == "check")
        return r

    # --- what the step asks of the played parts

    def _bind(self, slot: int, *, fresh: bool = False) -> None:
        self.bound = slot

    def _committed(self, index: torch.Tensor, sampled: torch.Tensor | int, computed: torch.Tensor) -> None:
        """A round's result is committed in the slot of its chat."""
        if isinstance(sampled, int):
            return
        for i in index.tolist():
            if i >= 0:
                name = self.runner.req_states.index_to_req_id[i]
                assert self.bound == self.slots[name], f"step {self.step}: {name} committed in slot {self.bound}"

    def _dispatch(self, num_reqs: int, num_tokens: int, uniform: int | None) -> BatchExecutionDescriptor:
        mode = CUDAGraphMode.FULL if uniform == 6 else CUDAGraphMode.NONE
        return BatchExecutionDescriptor(mode, num_tokens, num_reqs, uniform)

    def _select(self, desc: BatchExecutionDescriptor, upper: torch.Tensor) -> BatchExecutionDescriptor:
        chat = self.running
        assert chat is not None and upper.tolist() == [chat.computed + 6], f"step {self.step}: the host's length of {chat}"
        return desc

    def _before(self, names: list[str], computed: list[int]) -> None:
        chat = self.running
        assert chat is not None and (names, computed) == ([chat.name], [chat.computed]), f"step {self.step}: the host's count"

    def _graph(self, desc: BatchExecutionDescriptor) -> IntermediateTensors:
        """What the graph of a round reads, against the truth."""
        chat, buffers, tables = self.running, self.runner.input_buffers, self.runner.block_tables
        assert chat is not None
        places = list(range(chat.computed, chat.computed + 6))
        want = {
            "tokens": [chat.tokens[chat.computed], *chat.drafts],
            "positions": places,
            "length": chat.computed + 6,
            "rows": [0, 6],
            "blocks": chat.blocks,
            "slots": [chat.blocks[p // BLOCK] * BLOCK + p % BLOCK for p in places],
        }
        got = {
            "tokens": buffers.input_ids[:6].tolist(),
            "positions": buffers.positions[:6].tolist(),
            "length": buffers.seq_lens[0].item(),
            "rows": buffers.query_start_loc[:2].tolist(),
            "blocks": tables.input_block_tables[0][0, : len(chat.blocks)].tolist(),
            "slots": tables.slot_mappings[0, :6].tolist(),
        }
        assert got == want, f"step {self.step}, {chat.name}: {[k for k in want if got[k] != want[k]]}"
        self.rounds += 1
        return IntermediateTensors({})

    def _eager(self, **inputs: Any) -> IntermediateTensors:
        chat = self.running
        assert chat is not None
        rows = self.runner.execute_rows
        assert self.runner.input_buffers.input_ids[:rows].tolist() == chat.tokens[chat.computed : chat.computed + rows]
        return IntermediateTensors({})

    # --- the scheduler and the last stage

    def token(self) -> int:
        return int(self.random.integers(1, 50_000))

    def run(self, plan: Callable[["Stage"], tuple[Chat, int] | None], steps: int, monkeypatch: pytest.MonkeyPatch) -> None:
        def broadcast(tensor: torch.Tensor, src: int, group: Any) -> None:
            assert self.answer is not None
            sampled, drafts = self.answer
            if tensor.shape[-1] == 11:
                tensor[:] = torch.tensor([sampled + [-1] * (6 - len(sampled)) + drafts])
            else:
                rows = self.runner.execute_rows
                tensor[:] = torch.tensor([[len(sampled)], [rows - len(sampled) if rows == 6 and self.was_round else 0]])

        monkeypatch.setattr(torch.distributed, "broadcast", broadcast)
        for _ in range(steps):
            self.one(plan(self))

    def one(self, work: tuple[Chat, int] | None) -> None:
        """One step of the engine: ``rows`` rows of a chat, or nothing."""
        new, cached, counts, drafts, slots = [], CachedRequestData.make_empty(), {}, {}, {}
        if work is not None:
            chat, rows = work
            fresh = []
            while len(chat.blocks) * BLOCK < chat.computed + rows + self.lookahead:
                self.next_block += 1
                chat.blocks.append(self.next_block)
                fresh.append(self.next_block)
            counts, slots = {chat.name: rows}, {chat.name: chat.slot}
            if chat.known:
                cached = CachedRequestData(
                    [chat.name], set(), [], {}, [(fresh,) if fresh else None], [chat.computed], [len(chat.tokens) - chat.prompt]
                )
            else:
                prompt = chat.tokens[: chat.prompt]
                sampling = SimpleNamespace(max_tokens=chat.limit)
                new = [NewRequestData(chat.name, prompt, [], sampling, None, (list(chat.blocks),), chat.computed, None, prefill_token_ids=prompt)]
                chat.known = True
            if chat.writes:
                drafts = {chat.name: [-1] * 5}
            self.running, self.was_round, self.runner.execute_rows = chat, chat.writes, rows
            self.answer = self._answer(chat, rows)
        finished, self.done = set(self.done), []
        output = SchedulerOutput(
            scheduled_new_reqs=new, scheduled_cached_reqs=cached, num_scheduled_tokens=counts, total_num_scheduled_tokens=sum(counts.values()),
            scheduled_spec_decode_tokens=drafts, scheduled_encoder_inputs={}, num_common_prefix_blocks=[], finished_req_ids=finished,
            free_encoder_mm_hashes=[], v41_slots=slots,
        )  # fmt: skip
        self.runner.execute_model(output)
        if work is not None:
            self.runner.sample_tokens(None)
            self._apply(*work)
        self.step += 1

    def _answer(self, chat: Chat, rows: int) -> tuple[list[int], list[int]]:
        kept = int(self.random.integers(1, 7)) if chat.writes else 1
        return [self.token() for _ in range(kept)], [self.token() for _ in range(5)]

    def _apply(self, chat: Chat, rows: int) -> None:
        assert self.answer is not None
        sampled, drafts = self.answer
        if chat.writes:
            chat.computed += len(sampled)
        else:
            chat.computed += rows
            if not chat.writes:
                chat.free_at = self.step + 1
                return
        chat.tokens += sampled
        chat.drafts, chat.free_at = drafts, self.step + self.stages

    def start(self, prompt: int) -> Chat:
        self.names += 1
        slot = next(s for s in range(CHATS) if s not in {c.slot for c in self.chats.values()})
        chat = Chat(f"chat-{self.names}", slot, [self.token() for _ in range(prompt)], prompt, 2000)
        self.chats[chat.name], self.slots[chat.name] = chat, slot
        return chat

    def end(self, chat: Chat) -> None:
        del self.chats[chat.name]
        self.done.append(chat.name)


def alone(stage: Stage) -> tuple[Chat, int] | None:
    """One chat: its prompt, then rounds with empty steps between them; after about 30 rounds it ends and the next one starts."""
    chat = next(iter(stage.chats.values()), None)
    if chat is not None and chat.free_at <= stage.step and chat.writes and stage.random.random() < 0.03:
        stage.end(chat)
        chat = None
        if stage.random.random() < 0.5:
            return None  # an empty step carries the end
    if chat is None:
        chat = stage.start(int(stage.random.integers(1, 200)))
    if chat.free_at > stage.step:
        return None
    return chat, 6 if chat.writes else min(CHUNK, chat.prompt - chat.computed)


def several(stage: Stage) -> tuple[Chat, int] | None:
    """Up to three chats that start, write and end as they like, with empty steps among them."""
    if len(stage.chats) < 3 and stage.random.random() < 0.1:
        stage.start(int(stage.random.integers(1, 200)))
    ready = [chat for chat in stage.chats.values() if chat.free_at <= stage.step]
    for chat in ready:
        if chat.writes and stage.random.random() < 0.03:
            stage.end(chat)
            ready.remove(chat)
            break
    if not ready or stage.random.random() < 0.3:
        return None
    chat = ready[int(stage.random.integers(len(ready)))]
    return chat, 6 if chat.writes else min(CHUNK, chat.prompt - chat.computed)


@pytest.mark.parametrize("switch", ["0", "1", "check"])
@pytest.mark.parametrize("stages", [2, 3])
@pytest.mark.parametrize("plan", [alone, several])
def test_every_round_reads_the_truth(plan, stages: int, switch: str, monkeypatch: pytest.MonkeyPatch) -> None:
    for seed in range(3):
        stage = Stage(stages, seed, switch)
        stage.run(plan, 400, monkeypatch)
        ahead = stage.runner.inputs_ahead
        if ahead is None:
            continue
        assert ahead.moved > 0 and ahead.unused > 0, "the test never met new blocks, or never another step"
        if plan is alone:  # every round but a chat's first
            assert ahead.taken > 0.9 * (stage.rounds - stage.names)


def broken() -> Iterator[tuple[str, dict[str, Any]]]:
    launch, take = InputsAhead.launch, InputsAhead.take

    def no_turn(self) -> None:
        turn, self.runner.turn_ring = self.runner.turn_ring, lambda later=None: None
        try:
            launch(self)
        finally:
            self.runner.turn_ring = turn

    def anybody(self, ahead, schedule, desc):
        monkey = SimpleNamespace(**{**ahead.round.__dict__, "request": next(iter(schedule.num_scheduled_tokens))})
        return take(self, SimpleNamespace(round=monkey, inputs=ahead.inputs), schedule, desc)

    def old_blocks(self, ahead, schedule, desc):
        kept, self._attention = self._attention, lambda batch, desc: ahead.inputs
        try:
            return take(self, ahead, schedule, desc)
        finally:
            self._attention = kept

    yield "the ring not turned", {"launch": no_turn}
    yield "the host's counts of the round before", {"_counted": lambda self, batch: batch}
    yield "taken for any chat", {"take": anybody}
    yield "new blocks not seen", {"take": old_blocks}


@pytest.mark.parametrize("name, parts", list(broken()), ids=lambda x: x if isinstance(x, str) else "")
def test_a_broken_build_is_caught(name: str, parts: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    for part, value in parts.items():
        monkeypatch.setattr(InputsAhead, part, value)
    with pytest.raises(AssertionError, match="step "):
        for seed in range(3):
            Stage(2, seed, "1").run(several, 400, monkeypatch)


@pytest.mark.parametrize("name", ["the host's counts of the round before", "new blocks not seen"])
def test_check_names_what_differs(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    parts = dict(broken())[name]
    for part, value in parts.items():
        monkeypatch.setattr(InputsAhead, part, value)
    with pytest.raises(RuntimeError, match="was given other inputs"):
        for seed in range(3):
            Stage(2, seed, "check").run(several, 400, monkeypatch)


# --- the longest chat: behind the last slot's blocks lies memory of others

OTHERS = 77_777_777  # a block number that no table holds


def poisoned(tables: BlockTables) -> BlockTables:
    """Every table at the front of a larger piece, whose rest belongs to others."""
    for table in tables.block_tables:
        piece = torch.full((table.gpu.numel() + 64,), OTHERS, dtype=torch.int32)
        shape, piece[: table.gpu.numel()] = table.gpu.shape, table.gpu.reshape(-1)
        table.gpu = piece[:-64].view(shape)
    tables.init_block_table_layout_tensors()
    return tables


def unguarded(folder: Path) -> ModuleType:
    """block_table.py as it was: the load without its mask."""
    source, guard = Path(block_table.__file__).read_text(), "            mask=block_indices < block_table_stride,\n            other=0,\n"
    assert source.count(guard) == 1
    (folder / "unguarded_block_table.py").write_text(source.replace(guard, ""))
    spec = importlib.util.spec_from_file_location("unguarded_block_table", folder / "unguarded_block_table.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ends_at_the_longest(seed: int, monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    """A chat in the last slot writes until its length is full, through the runner's own steps. (position, place) of the
    rows that were prepared for it after its last round."""
    stage = Stage(2, seed, "1")
    poisoned(stage.runner.block_tables)
    prompt = LENGTH - 30
    chat = Chat("the longest", CHATS - 1, [stage.token() for _ in range(prompt)], prompt, 2000, computed=LENGTH - CHUNK)
    stage.runner.req_states.free_indices[:] = [CHATS - 1]  # the last row of every table
    stage.chats[chat.name], stage.slots[chat.name] = chat, chat.slot

    def to_its_end(stage: Stage) -> tuple[Chat, int] | None:
        if chat.free_at > stage.step or (chat.writes and chat.computed + 6 > LENGTH - 1):
            return None  # the scheduler gives no whole round up to the last position (max_model_len - 1)
        return chat, 6 if chat.writes else min(CHUNK, chat.prompt - chat.computed)

    stage.run(to_its_end, 40, monkeypatch)
    ahead, positions = stage.runner.inputs_ahead, stage.runner.input_buffers.positions[:6].tolist()
    assert ahead is not None and ahead.taken > 0 and chat.computed + 6 > LENGTH - 1
    assert stage.runner.req_states.req_id_to_index[chat.name] == CHATS - 1 and positions[0] == chat.computed
    return list(zip(positions, stage.runner.block_tables.slot_mappings[0, :6].tolist(), strict=True))


def test_nothing_is_read_behind_the_last_slots_blocks(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    behind = 0
    for seed in range(6):
        rows = ends_at_the_longest(seed, monkeypatch)
        assert all(place < OTHERS for _, place in rows), (seed, rows)
        assert all(place == at % BLOCK for at, place in rows if at >= LENGTH), (seed, rows)
        behind += sum(at >= LENGTH for at, _ in rows)
    assert behind > 0, "no chat's prepared rows went past its length: the test shows nothing"
    # As it was, the same chats read what lies behind the table.
    monkeypatch.setitem(globals(), "BlockTables", unguarded(tmp_path).BlockTables)
    read = [place for seed in range(6) for at, place in ends_at_the_longest(seed, monkeypatch) if at >= LENGTH]
    assert len(read) == behind and all(place // BLOCK == OTHERS for place in read)


def test_the_guard_changes_no_place_inside_the_table(tmp_path: Path) -> None:
    """Three groups of other block sizes, one without places, requests in every slot, up to the last position: as the arithmetic says."""
    random, sizes, on, longest = np.random.default_rng(5), [16, 128, 64], [True, False, True], 4096
    for build in (block_table, unguarded(tmp_path)):
        tables = build.BlockTables(sizes, CHATS, 2048, [longest // b for b in sizes], CPU, sizes, slot_mapping_enabled=on)
        for table in tables.block_tables:
            table.gpu.copy_(torch.from_numpy(random.integers(0, 9000, tuple(table.gpu.shape), dtype=np.int32)))
        poisoned(tables)
        for trial in range(12):
            slots = random.permutation(CHATS)[: int(random.integers(1, CHATS + 1))]
            rows = [int(r) for r in random.integers(1, 400, len(slots))]
            firsts = [longest - r if trial % 3 == 0 else int(random.integers(0, longest - r + 1)) for r in rows]
            starts = np.cumsum([0, *rows])
            positions = torch.cat([torch.arange(f, f + r) for f, r in zip(firsts, rows)])
            tables.slot_mappings.fill_(-7)
            tables.compute_slot_mappings(
                torch.from_numpy(slots.astype(np.int32)), torch.from_numpy(starts.astype(np.int32)), positions, int(starts[-1])
            )
            for group, (table, size) in enumerate(zip(tables.block_tables, sizes)):
                want = [
                    int(table.gpu[slot, p // size]) * size + p % size if on[group] else -1
                    for slot, f, r in zip(slots, firsts, rows) for p in range(f, f + r)
                ]  # fmt: skip
                assert tables.slot_mappings[group].tolist() == want + [-1] * (2048 - len(want)), (trial, group)
