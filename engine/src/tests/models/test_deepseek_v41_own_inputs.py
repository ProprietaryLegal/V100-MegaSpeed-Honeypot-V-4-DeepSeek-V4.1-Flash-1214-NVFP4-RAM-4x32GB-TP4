# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_OWN_INPUTS: the attention of a prompt chunk is handed this card's quarter
of its input where the layer reads nothing else, and all rows where it does. Every
sublayer must work on the same bytes, and only gathers nobody reads may go.

The loop is the model's own, on the four threads of test_deepseek_v41_skip_split."""

import importlib.util
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import model


def beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"test_deepseek_v41_{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


split = beside("skip_split")
SOURCES = {0: (2, 8, 14), 20: (20, 24, 28, 32, 36)}


def stage_run(monkeypatch, first, last, rows, on, engrams=()):
    """One chunk through one stage on four cards. The attention stand-in reads as the
    engine's does: a source layer every row, any other the rows it was given."""
    cards, gathers = split.Cards(), [0] * 4
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")

    def gather(local, dim=0):
        gathers[cards.me.rank] += 1
        return cards.gather(local, dim)

    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _SKIP_SPLIT=True, _PUSH_HC6=False, _PRED_STATS=False, _PREFETCH_HINTS=False,
        _OWN_INPUTS=on, _TURN_ROWS=512, _ROWS_EXCHANGE=False,
        hc_mixes=split.mixes, collapse_hc=split.collapse, expand_hc=split.expand, hc_transition=split.transition,
        tensor_model_parallel_all_gather=gather, get_tensor_model_parallel_rank=lambda: cards.me.rank,
        get_tensor_model_parallel_world_size=lambda: 4,
    ).items():
        monkeypatch.setattr(model, name, value)
    out, errors = [None] * 4, []

    def layer(i, seen):
        one = split.layer(i, [])
        plain = one.attn
        a = object.__new__(model.V41Attention)
        torch.nn.Module.__init__(a)
        if i in SOURCES[first]:
            a.__dict__["indexer"] = object()

        def attn(x, positions, table):
            own = isinstance(x, model._OwnRows)
            assert x.shape == (rows, split.C)
            if own:
                x = cards.gather(x.local)[:rows] if rows % 4 == 0 else torch.cat(gathered(x))
            seen.append((i, own, x.clone()))
            return plain(x, positions, table)

        def gathered(x):
            width = x.rows.width
            local = x.local if len(x.local) == width else torch.cat((x.local, x.local[: width - len(x.local)]))
            return [cards.gather(local)[:rows]]

        attn.reads_own_rows, attn.ratio, attn.window_ring = a.reads_own_rows, 1, torch.ones(3)
        one.attn, ffn = attn, one.ffn

        def fed(x):
            seen.append((i, "ffn", x.clone()))
            return ffn(x)

        one.ffn = fed
        if i in engrams:
            one.engram = lambda hidden, io, valid, edges=None: hidden
        return one

    def card(rank):
        try:
            cards.me.rank = rank
            seen = []
            stage = object.__new__(split.OWNER)
            stage.__dict__.update(
                layers=[layer(i, seen) for i in range(40)], start_layer=first, end_layer=last,
                _v41_skip_layer=None, _v41_has_metadata=True, aux_hidden_state_layers=(),
                compressed_rope=None, window_rope=None, tail_engram=None, engram_io=None, pp_boundary_tap=None,
                start_side=None, norm=NS(weight=torch.ones(split.C)),
                stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None, tail_engram=None),
            )
            g = torch.Generator().manual_seed(rows)
            hidden = torch.randn(rows, 4, split.C, generator=g)
            sent = stage._forward_fused(hidden, None, torch.randn(rows, 4, generator=g), object(), None, [])
            out[rank] = seen, sent
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)
            cards.wall.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
    assert len(set(gathers)) == 1
    return out, gathers[0]


@pytest.mark.parametrize("first, last, engrams", [(0, 20, (1, 14)), (20, 40, ())])
@pytest.mark.parametrize("rows", [4092, 1024, 893])
def test_every_sublayer_works_on_the_same_rows(monkeypatch, first, last, engrams, rows):
    compare(monkeypatch, first, last, engrams, rows)


def compare(monkeypatch, first, last, engrams, rows):
    (old, many), (new, fewer) = (stage_run(monkeypatch, first, last, rows, on, engrams) for on in (False, True))
    assert many - fewer == (last - first) - len(SOURCES[first])
    for (seen, sent), (seen2, sent2) in zip(old, new, strict=True):
        assert len(seen) == len(seen2) == 2 * (last - first)
        for (i, kind, x), (i2, kind2, x2) in zip(seen, seen2):
            assert i == i2 and x.isfinite().all() and torch.equal(x, x2), (i, kind)
            if kind != "ffn":
                assert kind is False and kind2 is (i not in SOURCES[first])
        same = (lambda a, b: torch.equal(a, b)) if isinstance(sent, torch.Tensor) else (
            lambda a, b: all(torch.equal(a.tensors[k].nan_to_num(7), b.tensors[k].nan_to_num(7)) for k in ("hidden", "pre"))
        )
        assert same(sent, sent2)


@pytest.mark.parametrize("broken", ["another card's rows", "the sender keeps one source layer back"])
def test_the_comparison_can_fail(monkeypatch, broken):
    if broken.startswith("another"):
        real = model._PrefillRows.own_transition

        def wrong(self, *args):
            own, mix = real(self, *args)
            return model._OwnRows(self, own.local.roll(int(model._OWN_INPUTS), 0)), mix

        monkeypatch.setattr(model._PrefillRows, "own_transition", wrong)
    else:
        monkeypatch.setattr(model.V41Attention, "reads_own_rows", lambda self, tokens: model._OWN_INPUTS)
    with pytest.raises(AssertionError):
        compare(monkeypatch, 20, 40, (), 1024)


@pytest.mark.parametrize("rows", [768, 4090])
def test_a_count_that_does_not_split_its_projections_keeps_the_gather(monkeypatch, rows):
    monkeypatch.setattr(model, "_OWN_INPUTS", True)
    monkeypatch.setattr(model, "_TURN_ROWS", 0)
    a = object.__new__(model.V41Attention)
    torch.nn.Module.__init__(a)
    assert not a.reads_own_rows(rows) and a.reads_own_rows(4092)
    a.__dict__["compressor"] = object()
    assert not a.reads_own_rows(4092)


@pytest.mark.parametrize("rows", [4092, 893, 514])
def test_the_projections_of_the_quarter_are_the_same(monkeypatch, rows):
    x = torch.randn(rows, 32, generator=torch.Generator().manual_seed(3))
    positions = torch.arange(100_000, 100_000 + rows)
    a = NS(
        wq_a=lambda v: v * 2.0, wkv=lambda v: v + 1.0, q_norm=lambda v: v / v.norm(dim=-1, keepdim=True),
        kv_norm=lambda v: v - v.mean(-1, keepdim=True), ratio=2, shared=model._SharedAttention(),
    )
    a._turned = lambda *args: model.V41Attention._turned(a, *args)
    a._window_share = lambda *args: model.V41Attention._window_share(a, *args)
    monkeypatch.setattr(model.dense_tm, "fused", lambda *_: None)
    monkeypatch.setattr(model, "attention_qdq", lambda v, **_: (v * 8).round() / 8)
    monkeypatch.setattr(model, "apply_rope", lambda v, p, t: v + p[:, None].float() * t)
    monkeypatch.setattr(model._PrefillRows, "gather", lambda self, local: local)
    for rank in range(4):
        monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
        part = model._PrefillRows.split(rows)
        own = model._OwnRows(part, x[part.part])
        for one, two in zip(
            model.V41Attention._window_rows(a, x, positions, 0.25),
            model.V41Attention._window_rows(a, own, positions, 0.25), strict=True,
        ):
            assert torch.equal(one, two)


def test_who_needs_another_row_fails():
    """A compressor or an indexer that were handed the quarter must not go on with it."""
    own = model._OwnRows(model._PrefillRows(8, 2, slice(0, 2)), torch.zeros(2, 5120))
    for use in (lambda: own.float(), lambda: own[0:2], lambda: own * 2.0, lambda: torch.relu(own)):
        with pytest.raises((TypeError, AttributeError)):
            use()


@pytest.mark.parametrize("norm_rows", ["0", "1"])
def test_it_needs_the_row_split_of_the_norms(norm_rows):
    env = os.environ | {"VLLM_V41_OWN_INPUTS": "1", "VLLM_V41_NORM_ROWS": norm_rows, "VLLM_V41_QKV_ROWS": "1"}
    done = subprocess.run(
        [sys.executable, "-B", "-c", "import vllm.models.deepseek_v41.model as m; print(m._PROMPT_SWITCHES)"],
        env=env, capture_output=True, text=True, cwd=Path(__file__).parents[2],
    )
    if norm_rows == "1":
        assert done.returncode == 0 and "VLLM_V41_OWN_INPUTS" in done.stdout, done.stderr
    else:
        assert done.returncode and "VLLM_V41_OWN_INPUTS needs" in done.stderr
