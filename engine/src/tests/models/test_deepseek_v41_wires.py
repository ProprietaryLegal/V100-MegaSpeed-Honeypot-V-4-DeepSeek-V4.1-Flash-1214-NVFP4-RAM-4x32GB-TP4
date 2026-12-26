# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WIRES in the model: the FFN begins before its input is whole, and a
transition's coefficients wait for the next sum. Every sublayer must still work on
the same bytes. Here rows that have not arrived, rows given back at a sum and
coefficients not yet made are NaN, so whoever reads one too early shows it.

The loop is the model's own, on the four threads of test_deepseek_v41_skip_split;
the copy engines' own order is played in tests/v1/worker/test_v41_wires.py."""

import importlib.util
import os
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41_wires as vw
from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
from vllm.models.deepseek_v41 import model


def beside(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"test_deepseek_v41_{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


own = beside("own_inputs")
split = own.split
NAN = float("nan")


class Wires:
    """One card's side as the model sees it; rows change hands when they are waited for."""

    wrong = None

    def __init__(self, gather, part):
        self._gather, self._part = gather, part
        self.rows, self.pending, self.held, self.sent, self.log = 0, [], [], {}, []

    fly_rows, flies = 820, vw.Wires.flies  # shorter chunks than the server lets fly: the model does what flies says
    later, settle = vw.Wires.later, vw.Wires.settle
    carries = lambda *_: False  # other gathers go the way they go without it  # noqa: E731

    @property
    def _later(self):
        return self.pending

    @_later.setter
    def _later(self, work):
        self.pending = work

    def open(self, rows):
        assert not self.rows
        self.rows = rows

    def close(self, sums):
        self.settle()
        self.free()
        self.rows = 0

    def free(self):
        for view in self.held:
            view.fill_(NAN)
        self.held = []

    def sum(self):
        """What a half's row sum does to rows and to what waited for it."""
        if self.flies:
            self.settle()
            self.free()

    def place(self, rows, columns, dtype, want=None):
        view = torch.full((rows, columns), NAN, dtype=dtype)
        self.held.append(view)
        return vw.Flight(self, view[self._part(rows)], view)

    def send(self, local, rows, want=None):
        flight = self.place(rows, local.shape[1], local.dtype)
        flight.own.copy_(local)
        return flight.send()

    def post_rows(self, mine, view):
        call = len(self.sent) + 1
        self.sent[call] = view, self._gather(mine.clone())
        self.log.append(view.shape[1])
        return call

    def arrive(self, call):
        view, rows = self.sent[call]
        view.copy_(rows)


def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None, out=None, later=None):
    split.expand(y, hidden, post, comb, inplace=True)
    made = split.collapse(hidden, pre, norm)
    made = made if out is None else out.copy_(made)
    if fn is None:
        return made, None
    if later is None:
        return made, split.mixes(hidden, fn, scale, base)
    mix = tuple(torch.full(shape, NAN) for shape in (pre.shape, post.shape, comb.shape))
    later(lambda: [a.copy_(b) for a, b in zip(mix, split.mixes(hidden, fn, scale, base))])
    return made, mix


def stage_run(monkeypatch, first, last, rows, wires, engrams=()):
    """own_inputs' chunk, with the wires under it."""
    made, real_layer = {}, split.layer

    def of_card():
        rank = model.get_tensor_model_parallel_rank()
        if rank not in made:
            made[rank] = Wires(lambda local: model.tensor_model_parallel_all_gather(local), lambda n: model._PrefillRows.split(n).part)
        return made[rank]

    def layer(i, seen):
        one = real_layer(i, seen)
        attn, ffn = one.attn, one.ffn

        def attention(x, *rest):
            y = attn(x, *rest)
            of_card().sum()
            return y

        def feed(x):  # a layer whose router is not split waits for all rows first
            y = ffn(x.flight.arrive() if isinstance(x, model._ComingRows) else x)
            of_card().sum()
            return y

        attention.ratio, attention.window_ring = attn.ratio, attn.window_ring
        one.attn, one.ffn = attention, feed
        return one

    with monkeypatch.context() as m:
        m.setattr(model, "_WIRES", wires)
        if wires:
            m.setattr(split, "layer", layer)
            m.setattr(split, "transition", transition)
            m.setattr(model, "_rows_exchange", of_card)
            m.setattr(model, "_wires", of_card)
            # own_inputs' chunk notes what an FFN is handed by its clone()
            m.setattr(model._ComingRows, "clone", lambda self: self.flight.arrive().clone(), raising=False)
        out, _ = own.stage_run(m, first, last, rows, True, engrams)
    return out, made


def same_chunk(monkeypatch, first, last, engrams, rows):
    (old, _), (new, cards) = (stage_run(monkeypatch, first, last, rows, on, engrams) for on in (False, True))
    for (seen, sent), (seen2, sent2) in zip(old, new, strict=True):
        assert [s[:2] for s in seen] == [s[:2] for s in seen2] and len(seen) == 2 * (last - first)
        for a, b in zip(seen, seen2):
            assert b[2].isfinite().all() and torch.equal(a[2], b[2]), a[:2]
        if isinstance(sent, torch.Tensor):
            assert torch.equal(sent, sent2)
        else:
            for name in ("hidden", "pre"):
                assert torch.equal(sent.tensors[name].nan_to_num(7), sent2.tensors[name].nan_to_num(7))
    return cards


@pytest.mark.parametrize("first, last, engrams", [(0, 20, (1, 14)), (20, 40, ())])
@pytest.mark.parametrize("rows", [4092, 893, 819])
def test_every_sublayer_works_on_the_same_rows(monkeypatch, first, last, engrams, rows):
    cards = same_chunk(monkeypatch, first, last, engrams, rows)
    for card in cards.values():
        assert not card.pending and not card.held and card.rows == 0
        # one flight an FFN behind the stage's first open layer; none where the sums go another way
        assert len(card.log) == (0 if rows == 819 else last - max(first, 1))


@pytest.mark.parametrize("broken", ["read too early", "never settled"])
def test_the_comparison_can_fail(monkeypatch, broken):
    if broken == "read too early":
        monkeypatch.setattr(vw.Flight, "arrive", lambda self: self.rows)
    else:
        monkeypatch.setattr(Wires, "settle", lambda self: None)
    with pytest.raises(AssertionError):
        same_chunk(monkeypatch, 20, 40, (), 1024)


def alone(rank, rows, log):
    """A card whose peers' rows are given by the test."""
    part = lambda n: slice(rank * ((n + 3) // 4), min((rank + 1) * ((n + 3) // 4), n))  # noqa: E731
    wires = Wires(None, part)
    wires.rows = rows

    def gather(local):
        log.append(("sent", local.shape[1]))
        return wires.whole[local.shape[1]]

    wires._gather = gather
    return wires


@pytest.mark.parametrize("experts", ["EXL3 in the runner", "native in one sum"])
@pytest.mark.parametrize("rank", [0, 3])
def test_the_router_works_under_the_rows_and_the_shared_expert_under_its_scores(monkeypatch, rank, experts):
    """V41MoE.forward and _route as they are, and for EXL3's experts the runner's own step."""
    rows, log = 4092, []
    g = torch.Generator().manual_seed(9)
    x, weight = torch.randn(rows, 32, generator=g).half(), torch.randn(384, 32, generator=g)
    bias = torch.randn(384, generator=g)
    project = lambda v, w: v.float() @ w.T  # noqa: E731
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(model, "fp32_projection", lambda v, w: (log.append(("scores", len(v))), project(v, w))[1])
    monkeypatch.setattr(model, "_WIRES", True)
    monkeypatch.setattr(model, "_FFN_SUM", experts == "native in one sum")
    monkeypatch.setattr(model, "_sums_through_nccl", lambda v: True)
    wires = alone(rank, rows, log)
    split_rows = model._PrefillRows.split(rows)
    # row by row, as the card's projection is for a quarter of a full chunk
    scores = torch.cat([project(q, weight) for q in x.split(1023)])
    wires.whole = {32: x, 384: scores}
    monkeypatch.setattr(model, "_wires", lambda: wires)
    monkeypatch.setattr(model, "tensor_model_parallel_all_reduce", lambda y: y)
    real_arrive = wires.arrive
    wires.arrive = lambda call: (log.append(("here", wires.log[call - 1])), real_arrive(call))
    flight = wires.place(rows, 32, torch.float16)
    flight.own.copy_(x[split_rows.part])
    moe, gate = object.__new__(model.V41MoE), object.__new__(model.V41Gate)
    torch.nn.Module.__init__(moe)
    torch.nn.Module.__init__(gate)
    gate.weight, gate.temperature = torch.nn.Parameter(weight, requires_grad=False), 1.0
    gate.bias = bias
    seen = {}

    def shared(v):
        log.append(("shared", len(v)))
        assert torch.equal(v, x)
        return v * 2

    def routed(v, weights, ids):
        log.append(("routed", len(v)))
        seen.update(weights=weights.clone(), ids=ids.clone())
        return v.clone()

    if experts == "native in one sum":
        native = NS(forward_prefill=lambda v, ids, w, shared: routed(v, w, ids) + shared)
        whole = NS(top_k=6, quant_method=NS(native_moe=native))
    else:
        side = SharedExperts.__new__(SharedExperts)
        side.__dict__.update(
            _moe_config=NS(moe_parallel_config=NS(enable_eplb=False, use_fi_nvl_two_sided_kernels=False)), _stream=None,
            _quant_method=NS(mk_can_overlap_shared_experts=False), enable_dbo=False, _output=[None, None], _layer=shared,
        )
        runner = NS(
            _shared_experts=side, layer_name="layers.4.experts",
            router=NS(select_experts=lambda hidden_states, router_logits, input_ids: moe._route(hidden_states, router_logits, 6, True)),
            _quant_method=NS(is_monolithic=False, apply=lambda layer, x, topk_weights, topk_ids, **_: routed(x, topk_weights, topk_ids)),
        )
        runner._maybe_apply_shared_experts = lambda *a: MoERunner._maybe_apply_shared_experts(runner, *a)

        def whole(hidden_states, router_logits):
            return sum(MoERunner._apply_quant_method(runner, None, hidden_states, router_logits, hidden_states))

        whole.top_k = 6
    moe.__dict__.update(gate=gate, shared_experts=shared, experts=whole, scale=1.5)
    want = moe._route(x, scores, 6, True)
    y = moe.forward(model._ComingRows(split_rows, flight.send()))
    assert torch.equal(y, x + x * 2) and moe.scores is None
    assert torch.equal(seen["weights"], want[0]) and torch.equal(seen["ids"], want[1])
    width = split_rows.part.stop - split_rows.part.start
    assert log == [("sent", 32), ("scores", width), ("here", 32), ("sent", 384), ("shared", rows), ("here", 384), ("routed", rows)]


def test_the_windows_rows_follow_the_querys(monkeypatch):
    rows, log, rank = 4092, [], 1
    x = torch.randn(rows, 32, generator=torch.Generator().manual_seed(3))
    a = NS(
        wq_a=lambda v: v[:, :20] * 2.0, wkv=lambda v: v[:, :8] + 1.0, q_norm=lambda v: v / 2, kv_norm=lambda v: v * 3,
        ratio=2, shared=NS(step_angles=lambda ratio: None), _turned=lambda v, p, t, angles=None: v + p[:, None],
    )
    a._window_share = partial(model.V41Attention._window_share, a)
    monkeypatch.setattr(model.dense_tm, "fused", lambda *_: None)
    monkeypatch.setattr(model, "attention_qdq", lambda v, **_: v)
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: rank)
    positions = torch.arange(rows)
    want = x[:, :20], (x[:, :8] + 1) * 3 + positions[:, None]
    wires = alone(rank, rows, log)
    wires.whole = {20: want[0], 8: want[1]}
    monkeypatch.setattr(model, "_wires", lambda: wires)
    part = model._PrefillRows.split(rows)
    q, window = model.V41Attention._window_rows(a, model._OwnRows(part, x[part.part]), positions, 0.25)
    assert log == [("sent", 20), ("sent", 8)] and torch.equal(q, want[0])
    assert isinstance(window, vw.Flight) and torch.equal(window.arrive(), want[1])


@pytest.mark.parametrize("let_go, ring, order", [
    (False, True, ["query", "window", "index", "attend"]),
    (True, True, ["index", "query", "window", "attend"]),
    (True, False, ["window", "stored", "index", "query", "attend"]),  # its rows go to the paged cache first
])
def test_the_window_is_waited_for_under_the_query(monkeypatch, let_go, ring, order):
    """The model's own attention: NaN stands where the window's rows have not arrived."""
    rows, log = 4092, []
    x = torch.arange(rows * 128, dtype=torch.float32).view(rows, 128).sin().half()
    wires = alone(0, rows, [])
    wires.whole = {4: x[:, :4]}
    arrive = wires.arrive
    wires.arrive = lambda call: (log.append("window"), arrive(call))
    log_as = lambda name, value: (log.append(name), value)[1]  # noqa: E731

    def attend(query, positions, valid, *_, **arguments):
        window = arguments["window_values"] if ring else x[:, :4]
        return log_as("attend", query * 2 + window.sum(1)[:, None, None])

    metadata = NS(block_size=16, slot_mapping=torch.arange(rows), block_table=None)
    layer = NS(
        twice=None,
        shared=NS(
            prep_stream=None, far=None, metadata=metadata, valid=None,
            store=NS(), layers={}, topk=torch.ones(rows, 2), step_angles=lambda ratio: None, floor=0, limits={},
        ),
        ring_window=ring, anchor_ring=False, ring_capable=True, ratio=2, layer=8, source=2, heads=1, groups=1, window_ring=None, attn_sink=None,
        wq_b=lambda qr: log_as("query", torch.cat([qr] * 8, 1)), _turned=lambda q, *_: q, window_cache=NS(kv_cache=None, metadata=lambda: metadata),
        indexer=lambda *_: log_as("index", torch.ones(rows, 2)), _project_quantized=lambda out: out,
        _window_rows=lambda v, positions, table, window_only: (v[:, :64], wires.send(v[:1023, :4], rows)),
        _write_window=lambda window, *_: log_as("stored", window.sum().isfinite().item()) or pytest.fail("rows that were not there"),
    )
    for name, value in dict(
        _WIRES=True, _LET_GO=let_go, _NORM_ROWS=True, _QKV_ROWS=True, _PREFILL_SCRATCH_REUSE=True, FUSE_ATTN_POST=False,
        _split_projections=lambda v: True, attend_paged_latents=attend, insert_window_ring=lambda *_: None,
        reuse_attention_output=lambda out, *_: out,
    ).items():
        monkeypatch.setattr(model, name, value)
    out = model.V41Attention.forward(layer, x, torch.arange(rows), None)
    assert log == order
    assert torch.equal(out, torch.cat([x[:, :64]] * 8, 1).view(rows, 1, 512) * 2 + x[:, :4].sum(1)[:, None, None])


@pytest.mark.parametrize("own_inputs, board", [("0", "1"), ("1", "0"), ("1", "1")])
def test_it_needs_the_own_inputs_and_the_board(own_inputs, board):
    needs = dict.fromkeys(
        ("NORM_ROWS", "QKV_ROWS", "GATE_ROWS", "ROWS_EXCHANGE", "MHC_PREFILL", "HC_PREFILL_MIX", "HC_ROWS", "WIRES"), "1"
    ) | {"OWN_INPUTS": own_inputs, "BOARD": board}
    done = subprocess.run(
        [sys.executable, "-B", "-c", "import vllm.models.deepseek_v41.model as m; print(m._PROMPT_SWITCHES)"],
        env=os.environ | {f"VLLM_V41_{k}": v for k, v in needs.items()}, capture_output=True, text=True, cwd=Path(__file__).parents[2],
    )
    if own_inputs == board == "1":
        assert done.returncode == 0 and "VLLM_V41_WIRES" in done.stdout, done.stderr[-2000:]
    else:
        assert done.returncode and "VLLM_V41_WIRES needs" in done.stderr
