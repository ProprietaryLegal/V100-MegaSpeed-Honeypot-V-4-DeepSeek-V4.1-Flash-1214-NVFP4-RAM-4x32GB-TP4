# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ATTN_LANE: which steps take the two launches, what reaches their library, and the row that keeps today's
way. No card; the bytes were compared on SM70."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import attn_lane, model


def beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"test_deepseek_v41_{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


skip_keys = beside("skip_keys")


@pytest.fixture(autouse=True)
def no_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


@pytest.fixture
def seen(monkeypatch):
    """The library's entry: notes its call and writes 7 over the rows it was asked for."""
    calls = []

    def entry(*given):
        calls.append(given)
        return 0

    monkeypatch.setattr(attn_lane, "_library", lambda: NS(v41pf25_attend=entry))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: NS(cuda_stream=99))
    return calls


def inputs(tokens, ratio=2, hot=1024, **changes):
    store = NS(max_len=hot * ratio, sources={8: ratio}, hot_rows={8: hot}, hot={8: torch.zeros(hot, 288, dtype=torch.uint8)})
    given = dict(
        query=torch.randn(tokens, 16, 512).half(), positions=torch.arange(tokens), valid=torch.ones(tokens, dtype=torch.bool), sink=torch.zeros(16),
        angles=torch.zeros(4096, 64), ring=torch.zeros(256, 512).half(), values=torch.zeros(tokens, 512).half(), ratio=ratio,
        topk=torch.zeros(tokens, 512, dtype=torch.int32), packed=(store, 8),
    ) | changes  # fmt: skip
    return given, lambda: attn_lane.attend(*[given.pop(k) for k in ("query", "positions", "valid", "sink", "angles")], **given)


@pytest.mark.parametrize("tokens,ratio,hot", [(4092, 2, 1024), (893, 1, 2048), (17, 1, 512), (4096, 2, 512)])
def test_every_buffer_reaches_the_library_in_its_place(seen, tokens, ratio, hot):
    given, call = inputs(tokens, ratio, hot)
    want = [given[k].data_ptr() for k in ("query", "angles", "ring", "values")] + [given["packed"][0].hot[8].data_ptr()]
    want += [given[k].data_ptr() for k in ("positions", "valid", "topk", "sink")]
    query = given["query"]
    assert call() is query  # the answer lies over the query
    ((*places, rows, of, hot_rows, by, slice_, stream),) = seen
    assert places[:9] == want and places[10] == want[0] and places[9] not in want
    assert (rows, of, hot_rows, by, slice_, stream) == (tokens, tokens, hot, ratio, attn_lane.SLICE, 99)


@pytest.mark.parametrize("tokens", [65, 897, 4033])
def test_a_row_alone_keeps_todays_way(monkeypatch, seen, tokens):
    did = []

    def turned(x, angles):
        did.append(("turn", len(x), float(angles[0, 0])))
        return x.add_(1)

    def one_pass(first, q, positions, valid, sink, ring, values, window, ratio, topk, packed, result):
        did.append(("pass", first, len(q), window, ratio))
        result[first:] = q[first:] * 2

    def back(x, positions, table, groups, *, angles):
        did.append(("back", len(x), int(positions[0]), float(angles[0, 0]), groups))
        return (x + 3).view(1, 2, 4096)

    monkeypatch.setattr(attn_lane, "turn", turned)
    monkeypatch.setattr(attn_lane.fused, "_production_pass", one_pass)
    monkeypatch.setattr(attn_lane, "inverse_qdq", back)
    angles = torch.arange(4096.0)[:, None].repeat(1, 64)
    given, call = inputs(tokens, angles=angles)
    before = given["query"].clone()
    out = call()
    last = tokens - 1
    assert seen[0][11:13] == (last, tokens)  # rows made, rows of the step
    assert did == [("turn", 1, last), ("pass", last, tokens, 128, 2), ("back", 1, last, last, 2)]
    assert torch.equal(out[:last], before[:last]) and torch.equal(out[last], (before[last] + 1) * 2 + 3)


@pytest.mark.parametrize(
    "changes",
    [
        {"query": torch.zeros(64, 16, 512)}, {"query": torch.zeros(64, 8, 1024).half()}, {"topk": torch.zeros(64, 512, dtype=torch.int64)},
        {"topk": torch.zeros(64, 511, dtype=torch.int32)}, {"positions": torch.arange(64, dtype=torch.int32)}, {"values": torch.zeros(63, 512).half()},
        {"ring": torch.zeros(128, 512).half()}, {"angles": torch.zeros(63, 64)}, {"ratio": 3}, {"valid": torch.ones(128, dtype=torch.bool)[::2]},
    ],
)  # fmt: skip
def test_a_wrong_buffer_stops(seen, changes):
    with pytest.raises(ValueError, match="VLLM_V41_ATTN_LANE"):
        inputs(64, **changes)[1]()
    assert not seen


def test_rows_no_store_can_hold_stop(seen):
    for tokens, hot in ((16, 1024), (4097, 1024), (64, 1000)):
        with pytest.raises(ValueError, match="VLLM_V41_ATTN_LANE"):
            inputs(tokens, hot=hot)[1]()
    given, call = inputs(64)
    given["packed"][0].max_len *= 2  # a key could lie outside the resident rows
    with pytest.raises(ValueError, match="hot ring"):
        call()
    assert not seen


def test_an_error_of_the_launch_stops(monkeypatch, seen):
    monkeypatch.setattr(attn_lane, "_library", lambda: NS(v41pf25_attend=lambda *a: 700))
    with pytest.raises(RuntimeError, match="700"):
        inputs(64)[1]()


@pytest.mark.parametrize("ring", [True, False])
@pytest.mark.parametrize("norm_rows", [True, False])
@pytest.mark.parametrize("late", [True, False])
@pytest.mark.parametrize("rows,on", [(893, True), (893, False), (16, True), (4097, True)])
def test_the_layer_hands_over_unturned_queries(monkeypatch, ring, norm_rows, late, rows, on):
    a, wrote, ran = skip_keys.attention(monkeypatch, ring=ring, norm_rows=norm_rows)
    a.shared.angles, a.__dict__["groups"] = torch.ones(2, 4096, 64), 2
    a.__dict__["heads"], a.__dict__["wq_b"] = 16, lambda q: ran.append("wq_b") or q.repeat(1, 1024)
    a.shared.step_angles = lambda ratio: a.shared.angles[1]
    lane = on and rows == 893
    monkeypatch.setattr(model, "_ATTN_LANE", on)
    monkeypatch.setattr(model, "_LET_GO", late)
    monkeypatch.setattr(model, "FUSE_ATTN_PREP", True)
    monkeypatch.setattr(model, "attn_prep", lambda *a: None)  # as for more than six rows

    class Norm:
        weight = eps = None

        def __call__(self, x):
            return x * 0.5

    a.__dict__["kv_norm"] = Norm()
    monkeypatch.setattr(model, "turn", lambda x, angles: ran.append(("turn", x.shape[-1] * (x.ndim == 3))) or x)
    monkeypatch.setattr(model.V41Attention, "_project_quantized", lambda self, y, local_wo=False: ran.append("project") or y)
    asked = []

    def attend(query, positions, valid, sink, angles, **rest):
        asked.append((query, angles, rest))
        assert "ring" not in [w[0] for w in wrote]  # its keys are the ring's before this step
        return query + 1

    monkeypatch.setattr(attn_lane, "attend", attend)
    x = torch.randn(rows, 8, generator=torch.Generator().manual_seed(3)).half()
    out = a.forward(x, torch.arange(rows), None)
    assert [w[0] for w in wrote][-1] == "ring" and [w[0] for w in wrote].count("ring") == 1
    assert ran.count("wq_b") == 1 and (("turn", 512) in ran) != lane and ("attend" in ran) != lane
    if lane:
        ((query, angles, rest),) = asked
        assert torch.equal(query.reshape(rows, -1), (x * 2).repeat(1, 1024)) and angles is not None
        assert rest["ring"] is a.window_ring and rest["topk"] is a.shared.topk and rest["packed"] == (a.shared.store, 20) and rest["ratio"] == 1
        assert torch.equal(out, (query + 1).view(rows, 2, 4096))
        assert ran.index("indexer") < ran.index("wq_b") if late and norm_rows else True
    else:
        assert not asked


def test_a_step_without_angles_or_store_keeps_todays_way(monkeypatch):
    monkeypatch.setattr(model, "_ATTN_LANE", True)
    a, _, _ = skip_keys.attention(monkeypatch)
    a.shared.angles = torch.ones(2, 4096, 64)
    assert a._lane(893, a.shared.metadata)
    assert not a._lane(893, None)
    for name, value in (("angles", None), ("store", None)):
        kept = getattr(a.shared, name)
        setattr(a.shared, name, value)
        assert not a._lane(893, a.shared.metadata)
        setattr(a.shared, name, kept)
    a.__dict__["ratio"] = 0
    assert not a._lane(893, a.shared.metadata)


def test_it_names_the_settings_it_needs(monkeypatch):
    monkeypatch.setattr(attn_lane, "_library", lambda: None)
    monkeypatch.setenv("VLLM_V41_STEP_ROPE", "1")
    monkeypatch.setattr(attn_lane, "FUSE_ATTN_PREP", True)
    monkeypatch.setattr(attn_lane.fused, "ENABLED", True)
    monkeypatch.setattr(attn_lane.fused, "MODE", 3)
    attn_lane.prepare()
    monkeypatch.setattr(attn_lane.fused, "MODE", 2)
    monkeypatch.setenv("VLLM_V41_STEP_ROPE", "0")
    with pytest.raises(ValueError, match="needs VLLM_V41_STEP_ROPE=1, VLLM_V41_PREFILL_FUSED_MODE=3"):
        attn_lane.prepare()
