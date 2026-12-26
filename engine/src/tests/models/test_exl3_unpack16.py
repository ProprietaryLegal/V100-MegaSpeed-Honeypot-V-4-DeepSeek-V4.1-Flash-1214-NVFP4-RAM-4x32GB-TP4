# SPDX-License-Identifier: Apache-2.0
"""Where VLLM_V41_UNPACK16 and VLLM_V41_QKV_BLAS act: which matrix goes where, which rows are multiplied by which
program, whose rows come back. The kernel itself: tests/v41_cut/test_v41_unpack16.py (CPU) and
tools/exl3_8card/kernels/test_unpack16.py (card)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import dense_tm, fixed_blas, model, prompt_cache as pc, unpack16

WQ_A, WKV, WQ_B, WO_B, WO_A, GATE, UP = range(1, 8)
SHAPES = {WQ_A: (5120, 1280), WKV: (5120, 512), WQ_B: (1280, 8192), WO_B: (2048, 5120), WO_A: (4096, 2048), GATE: (5120, 576), UP: (5120, 576)}


def planes(name):
    return tuple(torch.tensor([name, part], dtype=torch.uint8) for part in range(3))


def projection(name, fmt):
    codes, high, scales = planes(name)
    kernel = NS(config=NS(partition_weight_shape=SHAPES[name]))
    return NS(gguf_tm_projections=(NS(codes=codes, segment_high=high, stats=scales, segment_format=fmt, kernel=kernel),))


@pytest.fixture
def card(monkeypatch):
    """One pass writes the named matrices side by side; the two-pass kernels must not run. Only the first four rows of
    a matrix carry values, so that a CPU multiplies fast."""
    state = NS(matrix={}, unpacked=[], multiplied=[], capturing=False)
    for name, shape in SHAPES.items():
        state.matrix[name] = torch.randn(*shape, generator=torch.Generator().manual_seed(name)).half()

    def unpack(out, matrices, fmt):
        names = [int(m[0][0]) for m in matrices]
        assert all(int(m[i][1]) == i and int(m[i][0]) == n for m, n in zip(matrices, names) for i in range(3))
        assert out.dtype == torch.float16 and out.is_contiguous()
        state.unpacked.append((names, fmt))
        out.copy_(torch.cat([state.matrix[n] for n in names], 1))

    def product(a, b):
        assert not a[:, 4:].any() and a.dtype == b.dtype == torch.float16
        return (a[:, :4].float() @ b[:4].float()).half()

    def multiply(x, w, out, program):
        fixed_blas_checks(x, w, out, program)
        state.multiplied.append((len(x), program))
        out.copy_(product(x, w))

    def never(*_):
        raise AssertionError("a two-pass kernel ran")

    fixed_blas_checks = checks_of(monkeypatch)
    state.product = product
    monkeypatch.setattr(unpack16, "ENABLED", True)
    monkeypatch.setattr(unpack16, "unpack", unpack)
    monkeypatch.setattr(fixed_blas, "multiply", multiply)
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: product(a, b) if out is None else out.copy_(product(a, b)))
    for op in ("gguf_dense_restore_canonical_sm70_out", "gguf_affine_dequantize_sm70_out"):
        monkeypatch.setattr(torch.ops._C, op, never, raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: NS(cuda_stream=7))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    for name, value in dict(UNPACK=True, JOINED_BLAS=True, QKV_BLAS=True, MODE=pc.Mode.ALL, _loan=None, _scratches={}).items():
        monkeypatch.setattr(pc, name, value)
    return state


def checks_of(monkeypatch):
    """fixed_blas.multiply up to the library: what it refuses."""
    real = fixed_blas.multiply
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: NS(cuda_stream=7))

    def checks(x, w, out, program):
        monkeypatch.setattr(fixed_blas, "_handles", {(x.device, 7): NS(multiply=lambda *_: None)})
        real(x, w, out, program)

    return checks


def rows(n, k):
    x = torch.zeros(n, k).half()
    x[:, :4] = torch.randn(n, 4, generator=torch.Generator().manual_seed(n)).half()
    return x


@pytest.mark.parametrize("name", [WQ_B, WO_B])
def test_a_pair_matrix_in_one_pass(card, name):
    k, n = SHAPES[name]
    x, out = rows(893, k), torch.empty(893, n).half()
    assert pc.pair(x, out, *planes(name), 1, k, n, None, None)  # the two-pass workspace is not touched
    assert card.unpacked == [([name], 1)] and torch.equal(out, card.product(x, card.matrix[name]))


def test_gate_and_up_in_one_launch(card):
    x = rows(893, 5120)
    gate, up = pc.shared_pair(x, projection(GATE, 1), projection(UP, 1))
    assert card.unpacked == [([GATE, UP], 1)] and card.multiplied == [(893, 102)]
    assert torch.equal(gate, card.product(x, card.matrix[GATE])) and torch.equal(up, card.product(x, card.matrix[UP]))


@pytest.mark.parametrize("which", ["one", "joined"])
def test_what_the_loan_keeps_is_made_in_one_pass_too(card, which, monkeypatch):
    loan = object.__new__(pc._Loan)
    loan.entries, loan.hits, loan.offset, loan.arena = {}, 0, 0, torch.empty(24 << 20, dtype=torch.uint8)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: NS(cuda_stream=7, record_event=lambda: None))
    one, gate, up = planes(WO_B), projection(GATE, 1), projection(UP, 1)
    for _ in range(2):  # the second time it is there
        if which == "one":
            (made,) = loan.get(*one, 1, 2048, 5120, None, None, half=True)
        else:
            made = loan.joined(gate, up)
    want = [WO_B] if which == "one" else [GATE, UP]
    assert card.unpacked == [(want, 1)] and loan.hits == 1
    assert torch.equal(made, torch.cat([card.matrix[n] for n in want], 1))


# -- wq_a and wkv


def shares(monkeypatch, tokens):
    for rank in range(4):
        monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
        yield model._PrefillRows.split(tokens).part


@pytest.mark.parametrize("tokens", [266, 512, 513, 877, 1091, 1092, 1093, 2046, 4092])
def test_a_card_gets_its_own_rows(card, monkeypatch, tokens):
    """A quarter of 273 rows or more as it is, a shorter one filled up to 273 rows, always by the fastest program."""
    x = rows(tokens, 5120)
    for part in shares(monkeypatch, tokens):
        card.multiplied.clear()
        q, w = pc.qkv(x[part], projection(WQ_A, 4), projection(WKV, 4))
        assert torch.equal(q, card.product(x[part], card.matrix[WQ_A])) and torch.equal(w, card.product(x[part], card.matrix[WKV]))
        assert q.is_contiguous() and w.is_contiguous()
        assert card.multiplied == [(max(273, part.stop - part.start), 99)]
    assert card.unpacked == [([WQ_A, WKV], 4)] * 4
    (scratch,) = pc._scratches.values()
    assert scratch.numel() * 2 == 20 << 20


@pytest.mark.parametrize("tokens", [65, 91, 136, 137, 272, 273, 511, 4096])
def test_a_chunk_that_is_not_shared_out(card, tokens):
    x = rows(tokens, 5120)
    q, w = pc.qkv(x, projection(WQ_A, 4), projection(WKV, 4))
    assert card.multiplied == [(max(273, tokens), 99)]
    assert torch.equal(torch.cat((q, w), 1), card.product(x, torch.cat((card.matrix[WQ_A], card.matrix[WKV]), 1)))


@pytest.mark.parametrize("why", ["off", "a round", "short", "long", "capture"])
def test_packed_as_before(card, monkeypatch, why):
    tokens = {"a round": 6, "short": 64, "long": 4097}.get(why, 893)
    if why == "off":
        monkeypatch.setattr(pc, "QKV_BLAS", False)
    card.capturing = why == "capture"
    assert pc.qkv(torch.zeros(tokens, 5120).half(), projection(WQ_A, 4), projection(WKV, 4)) is None
    assert card.unpacked == card.multiplied == []


def test_other_matrices_are_refused(card):
    x = rows(893, 5120)
    with pytest.raises(RuntimeError, match="8 bits"):
        pc.qkv(x, projection(WKV, 4), projection(WQ_A, 4))
    with pytest.raises(RuntimeError, match="8 bits"):
        pc.qkv(x, projection(WQ_A, 1), projection(WKV, 4))
    with pytest.raises(ValueError, match="FP16"):
        pc.qkv(x.float(), projection(WQ_A, 4), projection(WKV, 4))


def test_the_own_choice_only_where_it_was_measured(monkeypatch):
    checks = checks_of(monkeypatch)
    x, w, out = torch.zeros(300, 5120).half(), torch.zeros(5120, 1792).half(), torch.zeros(300, 1792).half()
    checks(x, w, out, 99)
    with pytest.raises(ValueError, match="own choice"):
        checks(x[:272], w, out[:272], 99)
    with pytest.raises(ValueError, match="own choice"):
        checks(x, w[:, :1152].contiguous(), out[:, :1152].contiguous(), 99)


@pytest.mark.parametrize("window_only", [False, True])
@pytest.mark.parametrize("tokens", [877, 4092])
def test_the_layer_gives_what_it_gave(card, monkeypatch, tokens, window_only):
    """V41Attention._window_rows, on a whole input and on a card's own rows alone (OWN_INPUTS), and _attention_projections,
    with the switch against without: every row, and its window."""
    x, positions = rows(tokens, 5120), torch.arange(tokens)

    def packed(name):
        def apply(v):
            assert not (pc.QKV_BLAS and not window_only), "packed although the switch is on"
            return card.product(v, card.matrix[name])

        apply.gguf_tm_projections = projection(name, 4).gguf_tm_projections
        return apply

    a = NS(wq_a=packed(WQ_A), wkv=packed(WKV), q_norm=lambda v: v * 2, kv_norm=lambda v: v + 1, ratio=2, shared=NS(step_angles=lambda ratio: None))
    a._turned = lambda v, p, table, angles: v + p[:, None]
    a._window_share = lambda *args: model.V41Attention._window_share(a, *args)
    monkeypatch.setattr(model.dense_tm, "fused", lambda *_: None)
    monkeypatch.setattr(model, "attention_qdq", lambda v, inplace: v)
    monkeypatch.setattr(model, "_split_projections", lambda x: True)
    monkeypatch.setattr(model, "_QKV_ROWS", True)
    monkeypatch.setattr(model._PrefillRows, "gather", lambda self, local: local)
    said = {}
    for on in (False, True):
        monkeypatch.setattr(pc, "QKV_BLAS", on)
        said[on] = []
        for part in shares(monkeypatch, tokens):
            own = model._OwnRows(model._PrefillRows.split(tokens), x[part])
            for given in (x, own):
                said[on].append(model.V41Attention._window_rows(a, given, positions, None, window_only=window_only))
            if not window_only:
                said[on].append(model._attention_projections(x, a.wq_a, a.wkv))
    assert len(card.multiplied) == (0 if window_only else 12)
    for old, new in zip(said[False], said[True]):
        assert all((p is None and q is None) or torch.equal(p, q) for p, q in zip(old, new))
    monkeypatch.setattr(model, "_split_projections", lambda x: False)
    if not window_only:
        q, w = model._attention_projections(x, a.wq_a, a.wkv)
        assert torch.equal(q, card.product(x, card.matrix[WQ_A])) and torch.equal(w, card.product(x, card.matrix[WKV]))


# -- wo_a


@pytest.fixture
def blas(monkeypatch):
    """prefill_dense_blas without its frozen library, which needs CUDA."""
    path = Path(pc.__file__).with_name("prefill_dense_blas.py")
    text = path.read_text()
    for old, new in (("_ARTIFACT = _load_artifact()\n", "_ARTIFACT = None\n"), ("\ndirect_register_custom_op(\n", "\n(lambda **_: None)(\n")):
        assert text.count(old) == 1
        text = text.replace(old, new)
    module = ModuleType("vllm.models.deepseek_v41.prefill_dense_blas_cpu")
    module.__package__, module.__file__ = "vllm.models.deepseek_v41", str(path)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(text, str(path), "exec"), module.__dict__)  # noqa: S102 (our own file)
    return module


@pytest.mark.parametrize("tokens", [893, 4092])
def test_wo_a_borrows_the_scratch(card, blas, monkeypatch, tokens):
    seen = []

    def project(x, weight, way, algorithm):
        seen.append((weight.data_ptr(), tuple(x.shape), way, algorithm))
        assert torch.equal(weight, card.matrix[WO_A])
        return torch.zeros(len(x), 2048).half()

    monkeypatch.setattr(torch.ops, "k3s4", NS(project=project), raising=False)
    monkeypatch.setattr(dense_tm, "WO_A_BLAS", True)
    monkeypatch.setattr(dense_tm, "WO_A_BATCHED_4K_ENABLED", True)
    monkeypatch.setattr(dense_tm, "validate_wo_a_4k_geometry", lambda x: None)
    monkeypatch.setattr(dense_tm, "takes_wo_a_blas", lambda x: True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    x = torch.zeros(tokens, 2, 4096).half()
    blas._project(x, *planes(WO_A), 131072, 2048)
    (scratch,) = pc._scratches.values()
    assert seen == [(scratch.data_ptr(), (tokens, 2, 4096), dense_tm.wo_a_way(x), -1)]
    assert card.unpacked == [([WO_A], 1)] and blas._OWNERS == {}  # its own 22 MiB are not taken


# -- the switches


@pytest.mark.parametrize("unpack, qkv, ok", [("0", "0", True), ("1", "0", True), ("1", "1", True), ("0", "1", False)])
def test_the_switches(unpack, qkv, ok):
    code = (
        "from vllm.models.deepseek_v41 import model, prompt_cache as pc, unpack16; "
        "print(unpack16.ENABLED, pc.QKV_BLAS, sorted(k for k in model._PROMPT_SWITCHES if '16' in k or 'QKV' in k))"
    )
    env = {**os.environ, "VLLM_V41_UNPACK16": unpack, "VLLM_V41_QKV_BLAS": qkv}
    run = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=300)
    if ok:
        named = [n for n, v in (("VLLM_V41_QKV_BLAS", qkv), ("VLLM_V41_UNPACK16", unpack)) if v == "1"]
        assert run.stdout.splitlines()[-1] == f"{unpack == '1'} {qkv == '1'} {named}", run.stderr[-800:]
    else:
        assert run.returncode and "requires VLLM_V41_UNPACK16=1" in run.stderr
