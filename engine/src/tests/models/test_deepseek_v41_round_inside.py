# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_ROUND_AS=20 with the cut at 14 and 36: every sublayer is fed the
bytes of the server cut at 20. Layer 20 lies inside a stage now and keeps the form
of a cut; the cut at 36 rounds as the inside; an Engram stands before layer 14.

Four threads play the four cards and run the model's own forward loop over all
forty layers, stage after stage; the arithmetic is test_deepseek_v41_round_as's:
the fused step adds in another order than expand + first mix, as the kernels do."""

import threading
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41_push_hc6
from vllm.models.deepseek_v41 import model

from tests.models import test_deepseek_v41_round_as as edge
from tests.models import test_deepseek_v41_skip_split as split

C, ENGRAM, CONFIG = edge.C, (1, 14), edge.CONFIG


def captured(layer):
    attn, ffn = layer.attn, layer.ffn

    def local(x, positions, table, local_wo=False):
        return attn(x, positions, table)

    local.ratio = attn.ratio
    layer.attn = local
    ffn.gate = lambda x: x
    ffn.experts = NS(forward_partials=lambda x, gate: ffn(x))


def engram(i):
    def add(hidden, io, valid, edges=None):
        part = slice(None) if edges is None else edges.part
        hidden[part] += 0.25 * torch.tanh(hidden[part] * i)
        return hidden

    return add


def run(monkeypatch, rows, stages, listed, edge_rows=True, graph=False):
    cards = split.Cards()
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")
    monkeypatch.setattr(split.model._PrefillRows, "supports", staticmethod(lambda start, end: True))
    for name, value in dict(
        _HC_ROWS=edge_rows, _EDGE_ROWS=edge_rows, _SKIP_SPLIT=False, _PUSH_HC6=graph, _HC_FUSED=True,
        _ROUND_AS=model._round_as(listed),
        _PRED_STATS=False, _PREFETCH_HINTS=False,
        hc_mixes=edge.mixes, collapse_hc=edge.collapse, expand_hc=edge.expand, hc_transition=edge.transition,
        tensor_model_parallel_all_gather=cards.gather,
        get_tensor_model_parallel_rank=lambda: cards.me.rank,
        get_tensor_model_parallel_world_size=lambda: 4,
    ).items():
        monkeypatch.setattr(model, name, value)
    if graph:
        # A captured six-row round: the experts' sum and the step after it are one launch.
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        monkeypatch.setattr(v41_push_hc6, "owner", lambda: NS(transition=edge.transition))
    out, errors = [None] * 4, []

    def card(rank):
        try:
            cards.me.rank = rank
            seen = []
            g = torch.Generator().manual_seed(rows)
            hidden, pre = torch.randn(rows, 4, C, generator=g), torch.randn(rows, 4, generator=g)
            for first, last in stages:
                layers = [edge.layer(i, seen) for i in range(40)]
                for i in ENGRAM:
                    # Between two stages the one before applies it, at its end.
                    layers[i].engram = engram(i) if i != first else None
                if graph:
                    for one in layers:
                        captured(one)
                stage = object.__new__(split.OWNER)
                stage.__dict__.update(
                    layers=layers, start_layer=first, end_layer=last,
                    _v41_skip_layer=None, _v41_has_metadata=True, aux_hidden_state_layers=(),
                    compressed_rope=None, window_rope=None, engram_io=None, pp_boundary_tap=None, start_side=None,
                    norm=NS(weight=torch.ones(C)), _v41_shared=NS(valid=None),
                    stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None,
                             tail_engram=last if last in ENGRAM else None),
                )
                stage._init_round_as(CONFIG)
                sent = stage._forward_fused(hidden, None, pre, object(), None, [])
                if last < 40:
                    hidden, pre = (sent.tensors[k].clone() for k in ("hidden", "pre"))
            out[rank] = [*seen, (40, "end", sent)]
        except BaseException as e:  # noqa: BLE001 - raised below
            errors.append(e)
            cards.wall.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if errors:
        raise errors[0]
    return out


def first_difference(a, b):
    for one, two in zip(a, b, strict=True):
        assert one[:2] == two[:2] and one[2].isfinite().all()
        if not torch.equal(one[2], two[2]):
            return one[:2]
    return None


TWO = [(0, 20), (20, 40)]


@pytest.fixture(autouse=True)
def tail(monkeypatch):
    monkeypatch.setattr(
        split.OWNER, "tail_engram",
        property(lambda s: engram(s.stage.tail_engram) if s.stage.tail_engram else None),
    )


THREE = [(0, 14), (14, 36), (36, 40)]


@pytest.mark.parametrize("moved", [[(0, 14), (14, 40)], THREE])
@pytest.mark.parametrize(
    "rows, form",
    [(6, {}), (6, {"graph": True}), (893, {}), (4092, {}), (893, {"edge_rows": False})],
)
def test_a_moved_cut_repeats_the_cut_at_20(monkeypatch, rows, form, moved):
    want = run(monkeypatch, rows, TWO, "", **form)
    got = run(monkeypatch, rows, moved, "20", **form)
    plain = run(monkeypatch, rows, moved, "", **form)
    for rank in range(4):
        assert first_difference(want[rank], got[rank]) is None
        # Without the setting nothing differs before layer 20: the cut at 14,
        # in front of an Engram, moves nothing by itself.
        assert first_difference(want[rank], plain[rank])[0] >= 20


@pytest.mark.parametrize("half, first", [("_v41_cut_within", 20), ("_v41_enters_inside", 36)])
def test_each_half_is_needed(monkeypatch, half, first):
    want = run(monkeypatch, 893, TWO, "")
    init = model.DeepseekV41Model._init_round_as

    def without(stage, config):
        init(stage, config)
        setattr(stage, half, type(getattr(stage, half))())

    monkeypatch.setattr(split.OWNER, "_init_round_as", without)
    got = run(monkeypatch, 893, THREE, "20")
    assert all(first_difference(a, b)[0] == first for a, b in zip(want, got))


def test_the_old_layout_does_not_notice(monkeypatch):
    want = run(monkeypatch, 893, TWO, "")
    assert all(first_difference(a, b) is None for a, b in zip(want, run(monkeypatch, 893, TWO, "20")))


def test_what_each_stage_does(monkeypatch):
    monkeypatch.setattr(model, "_HC_FUSED", True)
    monkeypatch.setattr(model, "_HC_ROWS", False)
    monkeypatch.setattr(model, "_ROUND_AS", model._round_as("20"))
    said = {}
    for first, stop in [*THREE, *TWO]:
        stage = object.__new__(split.OWNER)
        stage.__dict__.update(start_layer=first, end_layer=stop)
        stage._init_round_as(CONFIG)
        said[first, stop] = stage._v41_enters_inside, stage._v41_leaves_inside, set(stage._v41_cut_within)
    assert said == {
        (0, 14): (False, False, set()), (14, 36): (False, True, {20}), (36, 40): (True, False, set()),
        (0, 20): (False, False, set()), (20, 40): (False, False, set()),
    }
