# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_CHOOSE6 in an expert layer: what reaches the router's one launch and what the experts take from it. The real
runner, router call and work plan; the libraries are stand-ins. No card. The bytes are in tests/v41_cut/test_v41_choose6.py."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41choose6_bind as bind
from vllm.models.deepseek_v41 import expert_topp, model, six_rows

spec = importlib.util.spec_from_file_location("route4_tests", Path(__file__).with_name("test_deepseek_v41_route4.py"))
route4_tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(route4_tests)
layer, X, I32 = route4_tests.layer, route4_tests.X, torch.int32


@pytest.fixture
def seen(monkeypatch):
    """What the library's own entry was given, by address, on a card that records a graph."""
    calls = []

    def entry(places, dead, stream):
        calls.append(([places[i] for i in range(8)], dead))
        return 0

    lib = SimpleNamespace(choose6=entry, choose6_work=lambda: 6 * 384 * 8 + 16)
    monkeypatch.setenv("VLLM_V41_CHOOSE6", "1")
    monkeypatch.setattr(bind, "library", lambda: lib)
    monkeypatch.setattr(bind, "_stream", lambda: None)
    monkeypatch.setattr(bind.choose6, "__defaults__", (None, lambda: None, None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(six_rows, "_choosing", bind.new_work(lib, torch.device("cpu")))
    return calls


@pytest.fixture
def exl3(monkeypatch, layer):
    """The same layer with EXL3's experts, which take the choice through the quant method's apply."""
    ffn, _, launched = layer
    monkeypatch.setenv("VLLM_V41_SLIM_SETTLE6", "1")
    method = ffn.experts.quant_method
    method.exl3_moe = object()
    method.apply = lambda layer, x, topk_weights, topk_ids, **_: launched.update(weights=topk_weights, ids=topk_ids) or torch.zeros(6, 5120, dtype=torch.half)
    return ffn, launched


def test_the_choice_reaches_the_experts_and_the_two_launches_stay_away(seen, exl3):
    ffn, launched = exl3
    ffn.live = SimpleNamespace(input_ids=torch.zeros(6, dtype=I32), drafts=torch.ones(1, dtype=I32), dead=129279)
    rows = six_rows.partials(ffn, X)
    ((places, dead),) = seen
    given = [X, ffn.gate.weight, ffn.gate.bias, ffn.live.input_ids, ffn.live.drafts, six_rows._choosing]
    assert places == [t.data_ptr() for t in (*given, launched["weights"], launched["ids"])] and dead == 129279
    assert launched["ids"].dtype == I32 and launched["ids"].shape == launched["weights"].shape == (6, 6)
    assert not {"gate", "picks"} & set(launched)
    assert isinstance(rows, six_rows.SummedRows) and ffn.routed is None


def test_experts_computed_elsewhere_are_asked_for_before_the_shared_expert(seen, exl3):
    """The same three tensors at the start and where the experts are due, and nothing but the router before the start. Whoever computes them hears
    which rows count from the tensors that the router reads: until 2026-12-26 it did not, and computed row 0's experts again for every given-up draft."""
    from vllm.model_executor.layers.fused_moe.experts.v41ram.asks import AsksAhead

    ffn, launched = exl3
    ffn.live = SimpleNamespace(input_ids=torch.zeros(6, dtype=I32), drafts=torch.ones(1, dtype=I32), dead=129279)
    order, told = [], []

    class Moe:
        def begin(self, x, ids, weights, live):
            order.append(("begin", x.data_ptr(), ids.data_ptr(), weights.data_ptr(), len(seen)))
            told.append(live)

        def forward(self, x, ids, weights):
            raise AssertionError("the stand-in for apply computes")

    method, forward = ffn.experts.quant_method, ffn.experts.forward_partials
    method.exl3_moe = Moe()
    assert isinstance(method.exl3_moe, AsksAhead) and not isinstance(object(), AsksAhead)
    ffn.experts.forward_partials = lambda *a: order.append("runner") or forward(*a)
    six_rows.partials(ffn, X)
    assert order == [("begin", X.data_ptr(), launched["ids"].data_ptr(), launched["weights"].data_ptr(), 1), "runner"]
    ((places, dead),), (live,) = seen, told
    assert places[3:5] == [live.tokens.data_ptr(), live.drafts.data_ptr()] == [ffn.live.input_ids.data_ptr(), ffn.live.drafts.data_ptr()] and live.dead == dead == 129279
    ffn.live = None
    six_rows.partials(ffn, X)
    assert told[1:] == [None]


def test_without_doubtful_rows_the_launch_reads_no_tokens(seen, exl3):
    six_rows.partials(exl3[0], X)
    assert seen[0][0][3:5] == [None, None] and seen[0][1] == 0


def test_native_experts_plan_the_same_choice(seen, layer):
    ffn, _, launched = layer
    six_rows.partials(ffn, X)
    assert len(seen) == 1 and seen[0][0][7] == launched["ids"].data_ptr() and "group6" in launched and "gate" not in launched


def test_a_layer_that_sums_itself(seen, layer):
    """The layer before an Engram layer and a stage's last go through V41MoE.forward."""
    ffn, _, launched = layer
    partials = ffn.experts.forward_partials

    class Experts(SimpleNamespace):
        def __call__(self, *, hidden_states, router_logits):
            return partials(hidden_states, router_logits)

    ffn.experts, ffn.published_bias = Experts(top_k=6, quant_method=ffn.experts.quant_method), None
    model.V41MoE.forward(ffn, X)
    assert len(seen) == 1 and seen[0][0][7] == launched["ids"].data_ptr() and "gate" not in launched and ffn.routed is None


@pytest.mark.parametrize("why", ["off", "outside a graph", "five rows", "a drafter's layer", "chosen before"])
def test_the_two_launches_stay_where_it_does_not_belong(monkeypatch, seen, layer, why):
    ffn, _, launched = layer
    x = X[:5] if why == "five rows" else X
    if why == "off":
        monkeypatch.setenv("VLLM_V41_CHOOSE6", "0")
    if why == "outside a graph":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    if why == "a drafter's layer":
        ffn.experts.top_k = 3
    if why == "chosen before":
        ffn.routed = before = bind.Choice(torch.ones(6, 6), torch.ones(6, 6, dtype=I32))
    with six_rows.scores(ffn, x) as given:
        assert given is launched["gate"]
    assert not seen and (why != "chosen before" or ffn.routed is before)


def test_a_failed_call_leaves_no_choice_behind(seen, exl3):
    ffn, _ = exl3
    ffn.experts.forward_partials = lambda *a: 1 / 0
    with pytest.raises(ZeroDivisionError):
        six_rows.partials(ffn, X)
    assert ffn.routed is None


@pytest.mark.parametrize("what", ["scale", "temperature", "pruned"])
def test_another_router_stops(monkeypatch, seen, exl3, what):
    ffn, _ = exl3
    if what == "pruned":
        monkeypatch.setattr(expert_topp, "active_rule", lambda *a: "a rule")
    else:
        monkeypatch.setattr(ffn if what == "scale" else ffn.gate, what, 2.0)
    with pytest.raises(ValueError, match="CHOOSE6"):
        six_rows.partials(ffn, X)
    assert not seen


def test_before_prepare_it_stops(monkeypatch, seen, exl3):
    monkeypatch.setattr(six_rows, "_choosing", None)
    with pytest.raises(RuntimeError, match="after prepare"):
        six_rows.partials(exl3[0], X)


def test_prepare(monkeypatch, seen):
    """What it needs, what it cannot stand beside, and its work space with the count at 0."""
    from vllm.models.deepseek_v41 import draft_chain

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 0))
    monkeypatch.setattr(draft_chain, "ops", lambda: None)
    monkeypatch.setattr(six_rows, "_choosing", None)
    on = torch.device("cpu")
    for name in ("VLLM_V41_GATE6", "VLLM_V41_ROUTE6"):
        monkeypatch.setenv(name, "0")
    with pytest.raises(ValueError, match="CHOOSE6 needs VLLM_V41_GATE6, VLLM_V41_ROUTE6"):
        six_rows.prepare(on)
    for name in ("VLLM_V41_GATE6", "VLLM_V41_ROUTE6"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv("VLLM_V41_ROUTE_FAST", "0")
    monkeypatch.setenv("VLLM_V41_ROUTE_WARPS", "4")
    with pytest.raises(ValueError, match="CHOOSE6 cannot run with VLLM_V41_ROUTE_FAST"):
        six_rows.prepare(on)
    monkeypatch.setenv("VLLM_V41_ROUTE_FAST", "1")
    six_rows.prepare(on)
    assert six_rows._choosing.shape == (6 * 384 * 8 + 16,) and not six_rows._choosing.any()
    for name in ("VLLM_V41_ROUTE4", "VLLM_V41_SETTLE6", "VLLM_V41_GROUP6", "VLLM_V41_PUSH_HC6", "VLLM_V41_HC6_PARTS", "VLLM_V41_HC6_FINISH"):
        monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="two routers"):
        six_rows.prepare(on)
