# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ATTEND_IN_PLACE: what a prompt chunk's attention still holds when its kernels start, and who is told that the query may be written over.

The model's own loop and attention run; the arithmetic is a stand-in. Counted are storages that somebody still holds. That the kernels give the same
words when the answer lies over the query was tested on a card."""

import gc
from types import SimpleNamespace as NS

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from tests.models import test_deepseek_v41_let_go as let_go
from tests.models.test_deepseek_v41_let_go import C, board  # noqa: F401
from vllm.models.deepseek_v41 import attention_ops, model, prefill_fused_attn


@pytest.fixture
def switches(monkeypatch):
    def set_to(on: bool) -> None:
        for name, value in dict(
            _LET_GO=True, _ATTEND_IN_PLACE=on, _NORM_ROWS=True, _QKV_ROWS=True, _PREFILL_SCRATCH_REUSE=True, FUSE_ATTN_POST=False,
            _split_projections=lambda x: True, insert_window_ring=lambda *_: None, reuse_attention_output=lambda out, *_: out,
        ).items():  # fmt: skip
            monkeypatch.setattr(model, name, value)

    return set_to


def attention(rows: int, refs: dict, seen: dict) -> NS:
    """A layer's attention with its own index; refs: weak references to what it must give up."""

    def reduced(x, positions, table, window_only):
        qr = x[:, :64] * 1
        refs["reduced query"] = StorageWeakRef(qr.untyped_storage())
        return qr, x[:, :4] * 1

    def index(x, qr, *_):
        return (x[:, :2] + qr[:, :2]).float()

    def wq_b(qr):
        seen["at the query"] = alive(refs)
        query = torch.cat([qr * (k + 1) for k in range(8)], 1)
        refs["query"] = StorageWeakRef(query.untyped_storage())
        return query

    return NS(
        twice=None,
        shared=NS(
            prep_stream=None, far=None, metadata=NS(block_size=16, slot_mapping=torch.arange(rows), block_table=None), valid=None,
            store=NS(fill_selected=lambda *_: None), layers={}, topk=None, floor=0, step_angles=lambda ratio: None, limits={},
        ),
        ring_window=True, anchor_ring=False, ring_capable=True, ratio=2, layer=8, source=2, heads=1, groups=1, window_ring=None, attn_sink=None,
        wq_b=wq_b, _turned=lambda q, positions, table: q.add_(positions[:, None, None]), _window_rows=reduced, indexer=index,
        _project_quantized=lambda out: out.view(rows, -1)[:, :C] * 1,
    )  # fmt: skip


def alive(refs: dict[str, StorageWeakRef]) -> set[str]:
    gc.collect()
    return {name for name, ref in refs.items() if not ref.expired()}


def attend(refs: dict, seen: dict):
    def run(query, positions, valid, *_, topk, over_query=False, **arguments):
        seen["at the kernels"], seen["told"] = alive(refs), over_query
        out = query if over_query else torch.empty_like(query)
        return torch.mul(query, topk.sum(1)[:, None, None].half(), out=out)

    return run


@pytest.mark.parametrize("rows", [768, 877, 4092])
@pytest.mark.parametrize(("first", "last"), [(0, 20), (20, 40)])
def test_the_loop_hands_its_input_over(board, monkeypatch, rows, first, last):  # noqa: F811
    """Four cards in the model's own loop: once the attention lets its input go, nobody has it."""
    after: dict[bool, list[int]] = {False: [], True: []}

    def layer(i, card, seen, counts, build=let_go.layer):
        made = build(i, card, seen, counts)
        inner = made.attn

        def attn(x, positions, table):
            assert isinstance(x, model._Spent) is on
            box, x = x, x.take() if on else x
            y = inner(x, positions, table)
            del x
            after[on].append(card.held() - 1)  # but for its own output
            assert not on or box.tensor is None
            return y

        attn.ratio = 1
        made.attn = attn
        return made

    monkeypatch.setattr(let_go, "layer", layer)
    results = {}
    for on in (False, True):
        monkeypatch.setattr(model, "_ATTEND_IN_PLACE", on)
        results[on] = let_go.loop(board, monkeypatch, True, rows, first, last, None)
    assert set(after[True]) == {0} and set(after[False]) == {1} and len(after[True]) == 4 * (last - first)
    for rank in range(4):
        assert all(torch.equal(a, b) for a, b in zip(results[False][rank][0], results[True][rank][0], strict=True))


@pytest.mark.parametrize("rows", [9, 877, 4092])
def test_at_the_kernels_only_the_query_is_left(monkeypatch, switches, rows):
    results = {}
    for on in (False, True):
        switches(on)
        x = torch.arange(rows * 128, dtype=torch.float32).view(rows, 128).sin().half()
        refs, seen = {"input": StorageWeakRef(x.untyped_storage())}, {}
        monkeypatch.setattr(model, "attend_paged_latents", attend(refs, seen))
        held = attention(rows, refs, seen)
        if on:
            x = model._Spent(x)
        results[on] = model.V41Attention.forward(held, x, torch.arange(rows), None)
        assert seen["told"] is on
        assert seen["at the kernels"] == ({"query"} if on else {"query", "input", "reduced query"})
        assert seen["at the query"] == ({"reduced query"} if on else {"input", "reduced query"})
    assert torch.equal(results[False], results[True])


def test_a_spent_tensor_is_taken_once():
    box = model._Spent(torch.ones(3))
    assert box.take().sum() == 3
    with pytest.raises(RuntimeError, match="twice"):
        box.take()


def test_a_round_keeps_its_query(monkeypatch, switches):
    """Decode rows go on as before: their kernels were not looked at for this."""
    switches(True)
    seen, refs = {}, {}
    held = attention(6, refs, seen)
    held.project_output = lambda out, **_: out
    monkeypatch.setattr(model, "apply_rope", lambda out, *_, **__: out)
    monkeypatch.setattr(model, "attend_paged_latents", attend(refs, seen))
    model.V41Attention.forward(held, torch.ones(6, 128).half(), torch.arange(6), None)
    assert seen["told"] is False


def test_the_paged_path_passes_the_word_on(monkeypatch):
    told = []
    monkeypatch.setattr(attention_ops._prefill_fused, "applies", lambda *_: True)
    monkeypatch.setattr(attention_ops._prefill_fused, "attend", lambda q, *_, over_query, **__: told.append(over_query) or q)
    q, ring = torch.zeros(20, 16, 512).half(), torch.zeros(256, 512).half()
    for over in (False, True):
        attention_ops.attend_paged_latents(
            q, torch.arange(20), torch.ones(20).bool(), None, None, torch.zeros(16), window_block=16, window_ring=ring, window_values=q[:, 0], over_query=over
        )  # fmt: skip
    assert told == [False, True]


def test_only_the_mode_that_reads_first(monkeypatch):
    with pytest.raises(ValueError, match="mode 3"):
        prefill_fused_attn.attend(
            None, None, None, None, window_ring=None, window_values=None, ring_rows=256, window=128, ratio=1, topk=None, packed=None, mode=2, over_query=True
        )  # fmt: skip
