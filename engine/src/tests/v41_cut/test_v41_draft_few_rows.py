# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DRAFT_FEW_ROWS: V41DSparkSpeculator's own __init__ and propose, with buffers for rounds instead of chunks.

Played: the drafter's arithmetic and the kernel that prepares a round's inputs. What the drafter is given must be the same bytes either
way, and at the same address wherever a captured graph reads it."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v41.draft_context import LastRows
from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash
from vllm.v1.worker.gpu.spec_decode.dspark import v41

ROWS, WIDTH, CHATS, BLOCK, KEEP = 4096, 64, 4, 5, 134


class Drafter:
    """Notes what it is given."""

    rounds_have_a_tail = False
    prompts_have_one_matrix = False

    def __init__(self) -> None:
        self.seen: list[tuple] = []

    def combine_hidden_states(self, taps):
        return taps[:, :WIDTH] * 2 + taps[:, 2 * WIDTH :]

    def precompute_and_store_context_kv(self, hidden, positions, slots=None):
        self.seen.append(("whole", hidden.clone(), positions.clone(), hidden.data_ptr()))

    def store_prompt_context(self, taps, positions, slots, share):
        part = slice(share.begin, share.end)  # as dspark.py's own reads them
        self.seen.append(("share", torch.cat([tap[part] for tap in taps], 1), positions.clone(), 0))

    def embed_input_ids(self, ids):
        return torch.stack([ids.half() / (k + 1) for k in range(WIDTH)], 1)

    def __call__(self, *, input_ids, positions, inputs_embeds):
        self.seen.append(("drafts", inputs_embeds.clone(), positions.clone(), inputs_embeds.data_ptr()))
        return inputs_embeds


def speculator(monkeypatch: pytest.MonkeyPatch, on: bool) -> v41.V41DSparkSpeculator:
    def base(self, config, device):
        self.speculative_config = NS(dspark_confidence_threshold=0.0, dspark_max_verification_tokens=None)
        self.draft_model_config = NS(get_hidden_size=lambda: WIDTH)
        self.max_num_tokens, self.max_num_reqs, self.dtype = ROWS, CHATS, torch.float16
        self.draft_block = self.num_speculative_steps = BLOCK

    monkeypatch.setenv("VLLM_V41_DRAFT_FEW_ROWS", str(int(on)))
    monkeypatch.setattr(dflash.DFlashSpeculator, "__init__", base)
    monkeypatch.setattr(dflash, "prepare_dflash_inputs", lambda *_: None)
    monkeypatch.setattr(dflash, "set_forward_context", lambda *_, **__: nullcontext())
    monkeypatch.setattr(dflash, "build_slot_mappings_by_layer", lambda *_: {})
    monkeypatch.setattr(
        dflash, "dispatch_cg_and_sync_dp",
        lambda manager, reqs, tokens, **_: (NS(num_reqs=reqs, num_tokens=tokens, cg_mode=CUDAGraphMode.NONE), None),
    )  # fmt: skip
    monkeypatch.setattr(v41, "get_tensor_model_parallel_rank", lambda: 1)
    s = v41.V41DSparkSpeculator(None, torch.device("cpu"))
    s.model, s.vllm_config, s.max_model_len, s.dp_size, s.dp_rank = Drafter(), None, 524288, 1, 0
    s._model_state = NS(temperature_np=np.zeros(CHATS), group_plan=None)
    s._context_keep = KEEP
    s.context_positions = torch.arange(ROWS)
    s._context_slot_mappings, s._layer_group_idx = [torch.arange(ROWS)], None
    s.draft_kv_cache_group_ids, s.draft_kv_cache_group_id, s._group_causal = [], 0, None
    s._query_slot_mappings, s.kv_cache_config, s.query_cudagraph_manager = torch.zeros(1, ROWS), None, None
    s._context_only_prefill_logged, s._tensor_dump = True, NS(policy=NS(directory=None))
    s.input_buffers = NS(input_ids=torch.arange(ROWS), positions=torch.arange(ROWS) + 7)
    s.draft_tokens = torch.zeros(CHATS, BLOCK, dtype=torch.int64)
    monkeypatch.setattr(s, "_build_draft_attn_metadata", lambda **_: {}, raising=False)
    monkeypatch.setattr(s, "_generate_draft", lambda reqs, tokens, *_, **__: s._run_model(tokens, None, None, None), raising=False)
    monkeypatch.setattr(s, "_slots_by_layer", lambda slots: None if slots is None else [slots] * 3, raising=False)
    return s


def step(s, rows: int, *, reqs: int = 1, inside: bool = False, kept: int | None = None, **more) -> None:
    """One proposal behind a step of ``rows`` rows; ``inside``: a chunk that is not the prompt's last."""
    batch = NS(
        num_reqs=reqs, num_tokens=rows, seq_lens_cpu_upper_bound=torch.full((reqs,), 5000), idx_mapping_np=np.arange(reqs),
        idx_mapping=torch.arange(reqs), is_incomplete_prefilling_np=np.full(reqs, inside),
    )  # fmt: skip
    taps = [(torch.arange(rows * WIDTH).view(rows, WIDTH) % 97 + k).half() / 8 for k in range(3)]
    first, nothing = taps[0], torch.zeros(reqs)
    if kept is not None and rows >= 768:  # VLLM_V41_TAP_ROWS: what the model then hands over
        taps = [LastRows(tap[-kept:].clone(), rows) for tap in taps]
    s.propose(batch, None, None, first, taps, *[nothing] * 6, **more)
    s.store_late_context()


STEPS = [
    dict(rows=4092, inside=True), dict(rows=4096, inside=True), dict(rows=877), dict(rows=80), dict(rows=79), dict(rows=6), dict(rows=1),
    dict(rows=24, reqs=4), dict(rows=4096, dummy_run=True, skip_attn_for_dummy_run=True), dict(rows=4096, reqs=4, dummy_run=True),
]  # fmt: skip


def test_the_drafter_is_given_the_same(monkeypatch):
    seen = {}
    for on in (False, True):
        with monkeypatch.context() as patch:
            s = speculator(patch, on)
            for rows in STEPS:
                step(s, **rows)
            seen[on] = s.model.seen
            size = [t.untyped_storage().nbytes() for t in (s.hidden_states, s.inputs_embeds)]
            # FP16: a chunk's rows twice, or the fewest a chunk is divided from and a round's draft rows
            assert size == ([80 * WIDTH * 2, CHATS * BLOCK * WIDTH * 2] if on else [ROWS * WIDTH * 2] * 2)
            here = (s.hidden_states.data_ptr(), s.inputs_embeds.data_ptr())
            for kind, hidden, _, place in s.model.seen:
                if kind == "drafts" or kind == "whole" and len(hidden) <= CHATS * (BLOCK + 1):
                    assert place == here[kind == "drafts"]  # a graph's address
    assert [k for k, *_ in seen[True]] == [k for k, *_ in seen[False]]
    assert {k for k, *_ in seen[True]} == {"share", "whole", "drafts"}
    for (_, a, p, _), (_, b, q, _) in zip(seen[True], seen[False], strict=True):
        assert torch.equal(a, b) and torch.equal(p, q)


@pytest.mark.parametrize("window_first", [False, True])
@pytest.mark.parametrize("few", [False, True])
def test_kept_rows_of_the_taps_are_all_the_drafter_is_given(monkeypatch, few, window_first):
    """VLLM_V41_TAP_ROWS beside DRAFT_FEW_ROWS and DRAFT_WINDOW_FIRST, by the speculator's own propose: the same bytes as with whole taps."""
    s, seen = speculator(monkeypatch, few), {}
    s._context_keep, s._window_first_on = 320, window_first
    for kept in (None, 320):
        s.model.seen = []
        for rows in [*STEPS, dict(rows=768), dict(rows=4092), dict(rows=2169, inside=True)]:
            step(s, **rows, kept=kept)
        seen[kept] = s.model.seen
    kinds = [k for k, *_ in seen[None]]
    assert [k for k, *_ in seen[320]] == kinds and kinds.count("share") == 7 + 3 * window_first
    trials = 0
    for (kind, a, p, _), (_, b, q, _) in zip(seen[None], seen[320], strict=True):
        assert torch.equal(p, q)
        if kind == "whole" and len(a) == 4096:  # a trial run at start: zeros where nothing was kept
            trials += 1
            assert torch.equal(a[-320:], b[-320:]) and not b[:-320].any()
        else:
            assert torch.equal(a, b)
    assert trials == sum(rows["rows"] == 4096 and "dummy_run" in rows for rows in STEPS)


def test_a_step_that_wants_a_row_not_kept_stops(monkeypatch):
    s = speculator(monkeypatch, True)
    s._context_keep = 448  # the drafter would read more than the model kept
    with pytest.raises(IndexError, match="TAP_ROWS"):
        step(s, 4092, kept=320)


def test_more_draft_rows_than_there_is_room_for_stop(monkeypatch):
    s = speculator(monkeypatch, True)
    with pytest.raises(RuntimeError):
        s._run_model(CHATS * BLOCK + 1, None, None, None)


# -- with VLLM_V41_DRAFT_WINDOW_FIRST: the rows before the window are read again after the drafts -------------------------


def _prompt_end(monkeypatch, few: bool, first: bool, fault: str = "") -> dict[int, torch.Tensor]:
    """What the drafter's cache is given for a prompt's last 900 rows, by slot. Once the drafts are made, everything that the
    drafts, a later round or the next chunk's arrival writes is overwritten: every tensor of the speculator but the context's
    positions and slots, which only the next proposal writes, and the buffers of the stage that made the taps."""
    rows, keep = 877, 896
    s = speculator(monkeypatch, few)
    s._context_keep, s._window_first_on = keep, first
    arrives = torch.zeros(3, 4096, WIDTH, dtype=torch.float16)  # where the stage takes a chunk in
    taps = [(torch.arange(rows * WIDTH).view(rows, WIDTH) % 97 + k).half() / 8 for k in range(3)]
    if fault == "the taps lie in the stage's buffer":
        taps = [room[:rows].copy_(tap) for room, tap in zip(arrives, taps)]
    s._context_slot_mappings = [torch.randperm(ROWS, generator=torch.Generator().manual_seed(3))]
    cache: dict[int, torch.Tensor] = {}

    def store(taps, positions, slots, share):  # all four cards' rows, as the gather brings them
        part = slice(share.first, share.tokens)
        for slot, row in zip(slots[0][part].tolist(), torch.cat([*(t[part] for t in taps), positions[part, None]], 1)):
            assert slot not in cache  # each row once
            cache[slot] = row

    s.model.store_prompt_context = store
    drafts = s._generate_draft

    def generate(*args, **more):
        drafts(*args, **more)
        spared = {"context_positions"} - ({"context_positions"} if fault == "the positions are written over" else set())
        mine = [t for name, t in vars(s).items() if isinstance(t, torch.Tensor) and name not in spared]
        for t in (*mine, *vars(s.input_buffers).values(), arrives):
            t.fill_(-1)

    monkeypatch.setattr(s, "_generate_draft", generate, raising=False)
    batch = NS(
        num_reqs=1, num_tokens=rows, seq_lens_cpu_upper_bound=torch.full((1,), 5000), idx_mapping_np=np.arange(1),
        idx_mapping=torch.arange(1), is_incomplete_prefilling_np=np.array([False]),
    )  # fmt: skip
    s.propose(batch, None, None, taps[0], taps, *[torch.zeros(1)] * 6)
    assert len(cache) == (128 if first else rows) and (s._late_context is not None) == first
    s.store_late_context()
    return cache


def _same(a: dict[int, torch.Tensor], b: dict[int, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("few", [False, True])
def test_the_late_rows_are_read_from_nothing_that_is_written_over(monkeypatch, few):
    with monkeypatch.context() as patch:
        want = _prompt_end(patch, few, first=False)
    assert len(want) == 877 and _same(want, _prompt_end(monkeypatch, few, first=True))


@pytest.mark.parametrize("fault", ["the taps lie in the stage's buffer", "the positions are written over"])
def test_late_rows_that_are_written_over_are_seen(monkeypatch, fault):
    with monkeypatch.context() as patch:
        want = _prompt_end(patch, True, first=False)
    assert not _same(want, _prompt_end(monkeypatch, True, first=True, fault=fault))


def test_the_exchange_gathers_a_tap_into_memory_of_its_own():
    from vllm.model_executor.kernels.v41_rows_exchange import WIDTH as COLUMNS
    from vllm.model_executor.kernels.v41_rows_exchange import RowsExchange

    exchange = object.__new__(RowsExchange)
    wrote = []
    exchange.__dict__.update(
        rank=0, device=torch.device("cpu"), status=torch.zeros(1, dtype=torch.int32), call=0, boxes=None, wrong=None,
        _gather=lambda *a: wrote.append(a[4]) or 0,
    )  # fmt: skip
    local = torch.zeros(220, COLUMNS, dtype=torch.float16)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "current_stream", lambda _: NS(cuda_stream=0))
        taps = [exchange.gather(local, 877, lambda x: x) for _ in range(3)]
    assert wrote == [t.data_ptr() for t in taps] and len({local.data_ptr(), *wrote}) == 4
