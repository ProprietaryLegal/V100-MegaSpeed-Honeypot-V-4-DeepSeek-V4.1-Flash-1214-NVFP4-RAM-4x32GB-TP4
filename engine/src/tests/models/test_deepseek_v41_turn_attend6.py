# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TURN_ATTEND6, and QUICK6's library for it, in the attention's own forward: what reaches the launch, what no longer runs before it, and what is stored after it.
No card. The launch's bytes are in tests/v41_cut/test_v41_turn6.py and test_v41_quick6.py."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41turn6_bind as bind
from vllm.model_executor.kernels.v41late6_bind import Late, Mix
from vllm.models.deepseek_v41 import model, prepare_side, six_rows

spec = importlib.util.spec_from_file_location("skip_keys", Path(__file__).with_name("test_deepseek_v41_skip_keys.py"))
skip_keys = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skip_keys)
CPU = torch.device("cpu")
MADE = torch.cat([torch.full((6, 512), 7.0), torch.zeros(1, 512)]).half()  # the rows' own keys, and the row of zeros


class Norm(NS):
    def __call__(self, x):
        return x * 0.5


@pytest.fixture
def layer(monkeypatch):
    """A target layer of six rows in a graph, with recorders for its kernels: .order says what ran, .turned what the launch got."""

    def make(*, on=True, rows=6, capturing=True, ring=True, side=False, ratio=2, eps=bind.EPS):
        monkeypatch.setenv("VLLM_V41_TURN_ATTEND6", str(int(on)))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        a, a_wrote, _ = skip_keys.attention(monkeypatch, ring=ring, norm_rows=False, ratio=ratio)
        a.order, a.turned = [], []
        a.__dict__.update(groups=2, kv_norm=Norm(weight=torch.ones(512), eps=eps), attn_sink=torch.zeros(2))
        a.shared.angles = torch.arange(2 * 4096 * 64.0).view(2, 4096, 64)
        a.shared.step_angles = lambda compressed: a.shared.angles[int(bool(compressed))]
        vars(a.shared.store).update(direct_decode=True, hot={20: torch.zeros(4096, 288, dtype=torch.uint8)})
        monkeypatch.setattr(model, "FUSE_ATTN_PREP", True)
        monkeypatch.setattr(model.V41Attention, "_prep_fused", lambda self, n, q, k, *_: a.order.append("prepare") or (self.wq_b(q).view(n, 2, 512), k * 0.5))
        monkeypatch.setattr(model.V41Attention, "_project_quantized", lambda self, y, local_wo=False: a.order.append("project") or y)
        for name in ("attend_paged_latents", "insert_window_ring", "insert_latents"):
            old = getattr(model, name)
            monkeypatch.setattr(model, name, lambda *g, _old=old, _name=name, **k: a.order.append(_name) or _old(*g, **k))
        if side:
            a.shared.prep_stream = "side"

            def launch(stream, projections, prepare, ask=None):
                low, kv = projections()
                high, window = prepare(low, kv)
                return NS(normalized=low, query=high, window=window, asked=None, wait_for_index=lambda: None, wait_for_attention=lambda: a.order.append("wait"))

            monkeypatch.setattr(prepare_side, "launch", launch)
        work = NS(scores=0, arrived=0, made=MADE)
        monkeypatch.setattr(six_rows, "_turning", work)

        def turn6(*given, late):
            assert late is None  # no settle waits for this launch
            a.order.append("turn6")
            a.turned.append(given)
            return torch.full((rows, 16, 512), 3.0, dtype=torch.half)

        monkeypatch.setattr(bind, "turn6", turn6)
        x, positions = torch.randn(rows, 8, generator=torch.Generator().manual_seed(1)).half(), torch.arange(100, 100 + rows)
        a.x, a.positions, a.work, a.wrote, a.out = x, positions, work, a_wrote, a.forward(x, positions, None)
        return a

    return make


@pytest.mark.parametrize("ring", [True, False], ids=["ring", "anchor"])
@pytest.mark.parametrize("side", [False, True], ids=["in line", "side stream"])
@pytest.mark.parametrize("ratio", [1, 2])
def test_the_launch_gets_what_the_projections_wrote(layer, ring, side, ratio):
    a = layer(ring=ring, side=side, ratio=ratio)
    ((high, low, norm, positions, valid, angles, keys, sink, work, lib),) = a.turned
    assert lib is None  # its own
    assert torch.equal(high, (a.x * 2).repeat(1, 128).view(6, 2, 512)) and torch.equal(low, a.x + 1)  # wq_b's queries; wkv's rows before their norm
    assert norm is a.kv_norm.weight and positions is a.positions and valid.all() and sink is a.attn_sink and work is a.work
    assert torch.equal(angles, a.shared.angles[1, :6])
    assert keys.ring is a.window_ring and keys.hot is a.shared.store.hot[20] and keys.topk is a.shared.topk and keys.ratio == ratio
    assert (a.out == 3).all() and not {"prepare", "attend_paged_latents", "insert_window_ring"} & set(a.order)
    assert a.order == [*(["wait"] if side else []), "turn6", *([] if ring else ["insert_latents"]), "project"]
    stored = [w for w in a.wrote if w[0] == "window"]
    assert len(stored) == (not ring) and all(torch.equal(w[1], MADE[:6]) for w in stored)  # the anchor's paged window: the launch's own rows


@pytest.mark.parametrize("side", [False, True], ids=["in line", "side stream"])
def test_a_further_pass_hands_the_launch_corrected_rows(layer, side):
    """VLLM_V41_TWICE: the queries and window rows of the launch carry their corrections, as those of the launch before it did."""
    a = layer(side=side)
    a.twice = NS(low=lambda q, k, x: (q + 1, k + 2), high=lambda high, qr: high + 3)
    a.turned.clear()
    a.forward(a.x, a.positions, None)
    ((high, low, *_),) = a.turned
    assert torch.equal(high, a.wq_b(a.q_norm(a.wq_a(a.x) + 1)).view(6, 2, 512) + 3) and torch.equal(low, a.wkv(a.x) + 2)


def test_quick6_gives_the_launch_its_own_library(layer, monkeypatch):
    monkeypatch.setenv("VLLM_V41_QUICK6", "1")
    monkeypatch.setenv("VLLM_V41_LATE6", "1")  # whose library has a turn6 as well
    monkeypatch.setattr(bind, "quick_library", lambda: "v41quick6")
    a = layer()
    ((*_, work, lib),) = a.turned
    assert lib == "v41quick6" and work is a.work and a.order == ["turn6", "project"]


@pytest.mark.parametrize("how", [dict(on=False), dict(capturing=False), dict(rows=12)], ids=["off", "no graph", "twelve rows"])
@pytest.mark.parametrize("ring", [True, False], ids=["ring", "anchor"])
def test_the_ordinary_launches_stay(layer, ring, how):
    a = layer(ring=ring, **how)
    assert not a.turned and {"prepare", "attend_paged_latents"} <= set(a.order)
    assert a.order.index("prepare") < a.order.index("attend_paged_latents") and ("insert_latents" in a.order) == (not ring)


@pytest.mark.parametrize("ring, anchor, ratio, store, takes", [(1, 0, 2, 1, True), (0, 1, 1, 1, True), (0, 0, 0, 1, False), (1, 0, 0, 1, False), (1, 0, 2, None, False)])
def test_only_layers_with_a_ring_and_chosen_keys(monkeypatch, ring, anchor, ratio, store, takes):
    monkeypatch.setenv("VLLM_V41_TURN_ATTEND6", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert six_rows.turns(NS(ring_window=ring, anchor_ring=anchor, ratio=ratio, shared=NS(store=store)), 6) is takes


@pytest.mark.parametrize("lost", ["prepare", "norm", "keys on the card", "angles"])
def test_what_the_launch_cannot_do_without_stops(layer, monkeypatch, lost):
    a = layer()
    if lost == "prepare":
        monkeypatch.setattr(six_rows, "_turning", None)
    elif lost == "norm":
        a.kv_norm.eps = 1e-6
    elif lost == "keys on the card":
        a.shared.store.direct_decode = False
    else:
        a.shared.step_angles = lambda compressed: None
    with pytest.raises(RuntimeError, match="VLLM_V41_TURN_ATTEND6"):
        a.forward(a.x, a.positions, None)


@pytest.mark.parametrize("off", ["VLLM_V41_ATTEND6", "VLLM_V41_ATTN_PREP_DECODE"])
def test_it_needs_the_launches_it_replaces(monkeypatch, off):
    for name in ("VLLM_V41_TURN_ATTEND6", "VLLM_V41_ATTEND6", "VLLM_V41_ATTN_PREP_DECODE", *six_rows._ATTEND_NEEDS):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(off, "0")
    with pytest.raises(ValueError, match=f"VLLM_V41_TURN_ATTEND6 needs {off}"):
        six_rows.prepare(CPU)


def test_quick6_needs_the_launch_it_is_for(monkeypatch):
    monkeypatch.setenv("VLLM_V41_QUICK6", "1")
    monkeypatch.setenv("VLLM_V41_TURN_ATTEND6", "0")
    with pytest.raises(ValueError, match="VLLM_V41_QUICK6 needs VLLM_V41_TURN_ATTEND6"):
        six_rows.prepare(CPU)


def given(**changes):
    keys = dict(ring=torch.zeros(256, 512).half(), hot=torch.zeros(1024, 288, dtype=torch.uint8), topk=torch.zeros(6, 512, dtype=torch.int32), ratio=2)
    rest = dict(q=torch.zeros(6, 16, 512).half(), low=torch.zeros(6, 512).half(), norm=torch.ones(512), positions=torch.arange(6),
                valid=torch.ones(6, dtype=torch.bool), angles=torch.zeros(6, 64), sink=torch.zeros(16))  # fmt: skip
    return {k: changes.get(k, v) for k, v in rest.items()} | dict(keys=bind.Keys(**{k: changes.get(k, v) for k, v in keys.items()}), work=bind.new_work(CPU))


def test_every_buffer_reaches_the_library_in_its_place():
    calls = []
    lib = NS(turn6=lambda places, *rest: calls.append(([places[i] for i in range(14)], rest)) or 0)
    g = given()
    out = bind.turn6(**g, lib=lib, stream=lambda: None)
    keys, work = g["keys"], g["work"]
    order = (g["q"], g["low"], g["norm"], keys.ring, g["positions"], g["valid"], keys.topk, keys.hot, g["sink"], g["angles"], *work, out)
    assert calls == [([t.data_ptr() for t in order], (1024, 2, 1, None))]


def test_quick6s_work_begins_empty_and_a_settles_rest_reaches_it():
    calls = []
    lib = NS(turn6=lambda places, *rest: calls.append([places[i] for i in range(20)]) or 0, turn6_counters=lambda: 48)
    work = bind.new_work(CPU, lib)
    assert (work.scores.view(torch.int32) == bind.EMPTY).all() and work.arrived.shape == (48,) and not work.arrived.any() and not work.made.any()
    mix = Mix(torch.zeros(6, 4), torch.zeros(6, 4), torch.zeros(6, 4, 4))
    late = Late(torch.zeros(6, 20, 26), torch.zeros(3), torch.zeros(24), mix)
    bind.turn6(**given() | {"work": work}, lib=lib, stream=lambda: None, late=late)
    bind.turn6(**given() | {"work": work}, lib=lib, stream=lambda: None)
    assert calls[0][11] == work.arrived.data_ptr() and calls[0][14:] == [t.data_ptr() for t in (*late[:3], *mix)] and calls[1][14:] == [None] * 6
    with pytest.raises(ValueError, match="v41turn6"):  # turn6's own six counters
        bind.turn6(**given(), lib=lib, stream=lambda: None)
    with pytest.raises(ValueError, match="settle"):  # a build that has no block for it
        bind.turn6(**given(), lib=NS(turn6=lambda *a: 0), stream=lambda: None, late=late)


@pytest.mark.parametrize("changes", [dict(topk=torch.zeros(6, 511, dtype=torch.int32)), dict(hot=torch.zeros(1000, 288, dtype=torch.uint8)), dict(angles=torch.zeros(7, 64)),
                                     dict(low=torch.zeros(6, 512)), dict(ratio=4), dict(q=torch.zeros(16, 6, 512).half().transpose(0, 1))])  # fmt: skip
def test_a_wrong_buffer_stops(changes):
    lib = NS(turn6=lambda *a: pytest.fail("the launch ran"))
    with pytest.raises(ValueError, match="v41turn6"):
        bind.turn6(**given(**changes), lib=lib, stream=lambda: None)


def test_an_error_of_the_launch_stops():
    with pytest.raises(RuntimeError, match="700"):
        bind.turn6(**given(), lib=NS(turn6=lambda *a: 700), stream=lambda: None)


@pytest.mark.parametrize("name", ["v41turn6", "v41quick6"])
def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path, name):
    (tmp_path / f"{name}.so").write_bytes(b"not what was built")
    (tmp_path / f"{name}.sha256").write_text("0" * 64)
    monkeypatch.setattr(bind, "__file__", str(tmp_path / "v41turn6_bind.py"))
    library = {"v41turn6": bind.library, "v41quick6": bind.quick_library}[name]
    library.cache_clear()
    with pytest.raises(RuntimeError, match=f"{name} digest"):
        library()


def test_two_sums_have_a_library_of_their_own(layer, monkeypatch):
    """VLLM_V41_TURN2, also where LATE6's library would give the launch."""
    asked = []
    monkeypatch.setattr(bind, "library", lambda two=False: asked.append(two) or "two sums")
    monkeypatch.setattr(six_rows, "_host", lambda: "late6's")
    assert layer().turned[0][-1] == "late6's" and not asked
    monkeypatch.setenv("VLLM_V41_TURN2", "1")
    a = layer()
    assert a.turned[0][-1] == "two sums" and asked == [True] and a.order.count("turn6") == 1


def test_two_sums_need_the_launch(monkeypatch):
    monkeypatch.setenv("VLLM_V41_TURN2", "1")
    monkeypatch.setenv("VLLM_V41_TURN_ATTEND6", "0")
    with pytest.raises(ValueError, match="VLLM_V41_TURN2 needs VLLM_V41_TURN_ATTEND6"):
        six_rows.prepare(CPU)


def test_one_launch_has_one_program(monkeypatch):
    for name in ("VLLM_V41_QUICK6", "VLLM_V41_TURN2", "VLLM_V41_TURN_ATTEND6", "VLLM_V41_ATTEND6", "VLLM_V41_ATTN_PREP_DECODE", *six_rows._ATTEND_NEEDS):
        monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="VLLM_V41_QUICK6 and VLLM_V41_TURN2"):
        six_rows.prepare(CPU)


@pytest.mark.parametrize("two", [False, True])
def test_the_other_form_is_refused(monkeypatch, tmp_path, two):
    name = "v41turn2" if two else "v41turn6"
    (tmp_path / f"{name}.so").write_bytes(b"one of them")
    (tmp_path / f"{name}.sha256").write_text(bind.hashlib.sha256(b"one of them").hexdigest())
    monkeypatch.setattr(bind, "__file__", str(tmp_path / "v41turn6_bind.py"))
    monkeypatch.setattr(bind, "load", lambda path: NS() if two else NS(turn2=None))
    bind.library.cache_clear()
    with pytest.raises(RuntimeError, match="the other form"):
        bind.library(two)
    monkeypatch.setattr(bind, "load", lambda path: NS(turn2=None) if two else NS())
    assert hasattr(bind.library(two), "turn2") == two
    bind.library.cache_clear()


def test_a_settles_rest_goes_to_a_library_that_takes_it():
    from vllm.model_executor.kernels.v41late6_bind import Late, Mix

    late = Late(torch.zeros(6, 20, 26), torch.zeros(3), torch.zeros(24), Mix(torch.zeros(6, 4), torch.zeros(6, 4), torch.zeros(6, 4, 4)))
    calls = []
    for has, taken in ((dict(turn2=1), True), (dict(settle6=1), True), ({}, False)):
        lib = NS(turn6=lambda places, *rest: calls.append(places) or 0, **has)
        if taken:
            bind.turn6(**given(), lib=lib, stream=lambda: None, late=late)
        else:
            with pytest.raises(ValueError, match="no block"):
                bind.turn6(**given(), lib=lib, stream=lambda: None, late=late)
    assert [len(c) for c in calls] == [20, 20]
