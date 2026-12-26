# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_FEW_ROWS: the kernel's own source on the CPU with every buffer at its exact size, builds broken on purpose, and
which matrix of a prompt step goes to it at which row count. On the card: r2pattn/few_words.py (every count, real weights)."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_exl3_unpack16 import GATE, UP, WKV, WO_A, WO_B, WQ_A, WQ_B, SHAPES, blas, card, planes, projection, rows  # noqa: E402, F401

from vllm.model_executor.kernels import v41_few_rows as few  # noqa: E402
from vllm.models.deepseek_v41 import dense_tm, prompt_cache as pc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "tests/v41_cut"


# --- the kernel's own source -------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("few"), {}

    def of(broken: int) -> Path:
        if broken not in made:
            made[broken] = folder / f"b{broken}"
            seen = ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]
            subprocess.run(
                ["g++", "-std=c++20", "-O2", "-mf16c", "-mfma", "-ffp-contract=off", *seen, "-Wno-unknown-pragmas", f"-I{SIM / 'place_cpu'}", f"-DXBREAK={broken}", str(SIM / "few_cpu/few_sim.cpp"), "-o", str(made[broken])], check=True, capture_output=True)  # fmt: skip
        return made[broken]

    return of


def right(program: Path, shape: str) -> bool:
    """Every word as one FP32 chain over k, four products a step; no address outside a buffer, no other word touched."""
    run = subprocess.run([str(program), *shape.split()], env={**os.environ, "ASAN_OPTIONS": "detect_leaks=0"}, capture_output=True, text=True)
    return run.returncode == 0 and run.stdout.strip().endswith(": 0 wrong")


# form, rows, k, columns, groups, strides of x, weights and result, seed
@pytest.mark.parametrize(
    "shape",
    ["0 65 128 200 1 128 200 200 1", "0 128 192 64 1 192 64 64 2", "1 117 128 1792 1 128 1792 1792 3", "1 193 64 104 2 128 208 208 4", "2 131 128 72 2 256 144 144 5", "2 70 192 136 1 200 144 152 6", "2 1 64 8 1 64 8 8 7"],
)  # fmt: skip
def test_the_kernel_adds_as_the_packed_multiply(program, shape):
    assert right(program(0), shape)


@pytest.mark.parametrize("broken", [1, 2, 3, 4, 5])
def test_a_broken_kernel_is_seen(program, broken):
    assert not all(right(program(broken), s) for s in ("0 65 128 200 1 128 200 200 1", "1 193 64 104 2 128 208 208 4", "2 131 128 72 2 256 144 144 5", "2 70 192 136 1 200 144 152 6"))


# --- which product goes to it ------------------------------------------------------------------------------------------------------------------------------


def test_the_table(monkeypatch):
    shapes = [(k, n // g, g) for k, n, g in ((5120, 1792, 1), (5120, 1152, 1), (4096, 2048, 2), (1280, 8192, 1))]
    monkeypatch.setattr(few, "ON", False)
    assert not any(few.form(r, *s) is not None for s in shapes for r in range(1, 4097))
    monkeypatch.setattr(few, "ON", True)
    assert set(few.FORMS) == set(shapes)
    for s in shapes:
        cuts = few.FORMS[s]
        assert [c for c, _ in cuts] == sorted({c for c, _ in cuts})
        assert [few.form(r, *s) for r in (1, 64, 65, cuts[-1][0], cuts[-1][0] + 1, 4092)] == [None, None, cuts[0][1], cuts[-1][1], None, None]
        for last, number in cuts:  # never more than two waves of the card's 80 units
            high, wide = few.BLOCK[number]
            assert -(-last // high) * -(-s[1] // wide) * s[2] <= 160
    assert few.form(100, 5120, 1280) is None and few.form(100, 4096, 1024) is None


def test_what_it_refuses():
    x, w, out = torch.zeros(70, 128).half(), torch.zeros(128, 64).half(), torch.zeros(70, 64).half()
    a = few.arguments(x, w, out, 1)
    assert (a.x, a.w, a.out, a.ldx, a.ldw, a.ldo, a.rows, a.k, a.n, a.groups) == (x.data_ptr(), w.data_ptr(), out.data_ptr(), 128, 64, 64, 70, 128, 64, 1)
    a = few.arguments(x, w[:64], out, 2)
    assert (a.k, a.n, a.groups) == (64, 32, 2)
    odd = torch.zeros(128, 65).half()
    for bad in (
        (x.float(), w, out, 1), (x, w[:64], out, 1), (x, w, out[:69], 1), (x[:, ::2], w[:64], out, 1), (x[:, :100], w[:100], out, 1),
        (x, odd[:, 1:], out, 1), (x[:0], w, out[:0], 1), (x, w[:, :60], out[:, :60], 1), (x[:, 1:65], w[:64], out, 1), (x, w, out, 2),
    ):  # fmt: skip
        with pytest.raises(ValueError, match="cannot multiply"):
            few.arguments(*bad)


@pytest.fixture
def small(card, monkeypatch):  # noqa: F811
    """The card of the neighbour's test, whose few-row product notes its form."""
    card.few = []

    def multiply(x, w, out, number, groups=1):
        a = few.arguments(x, w, out, groups)
        card.few.append((len(x), a.n * groups, number))
        for g in range(groups):
            out[:, g * a.n : (g + 1) * a.n] = card.product(x[:, g * a.k : (g + 1) * a.k], w[:, g * a.n : (g + 1) * a.n])

    monkeypatch.setattr(few, "ON", True)
    monkeypatch.setattr(few, "multiply", multiply)
    return card


@pytest.mark.parametrize(("have", "number"), [(65, 0), (117, 0), (224, 1), (256, 1), (257, None), (893, None)])
def test_wq_a_and_wkv(small, have, number):
    x = rows(have, 5120)
    q, v = pc.qkv(x, projection(WQ_A, 4), projection(WKV, 4))
    assert torch.equal(q, small.product(x, small.matrix[WQ_A])) and torch.equal(v, small.product(x, small.matrix[WKV]))
    assert small.unpacked == [([WQ_A, WKV], 4)]
    assert small.few == ([] if number is None else [(have, 1792, number)])  # no row is made up to fill cuBLAS's 273
    assert len(small.multiplied) == (number is None)


@pytest.mark.parametrize(("have", "number"), [(65, 0), (128, 0), (300, 1), (465, None)])
def test_the_shared_expert(small, have, number):
    x = rows(have, 5120)
    gate, up = pc.shared_pair(x, projection(GATE, 1), projection(UP, 1))
    assert torch.equal(gate, small.product(x, small.matrix[GATE])) and torch.equal(up, small.product(x, small.matrix[UP]))
    assert small.few == ([] if number is None else [(have, 1152, number)]) and len(small.multiplied) == (number is None)


@pytest.mark.parametrize(("name", "have", "way"), [(WQ_B, 128, "few"), (WQ_B, 129, "packed"), (WQ_B, 300, "blas"), (WO_B, 128, "packed"), (WO_B, 300, "blas")])
def test_the_pair_matrices(small, name, have, way):
    k, n = SHAPES[name]
    x, out = rows(have, k), torch.zeros(have, n).half()
    assert pc.pair(x, out, *planes(name), 1, k, n, None, None) == (way != "packed")
    assert small.few == ([(have, n, 2)] if way == "few" else [])
    assert way == "packed" or torch.equal(out, small.product(x, small.matrix[name]))
    small.capturing = True  # a round's graph: never
    assert not pc.pair(x, out, *planes(name), 1, k, n, None, None)


@pytest.mark.parametrize(("have", "number"), [(65, 0), (160, 1), (256, 2), (300, 1), (465, 2), (640, 2), (641, None)])
def test_wo_a(small, blas, monkeypatch, have, number):  # noqa: F811
    seen = []
    monkeypatch.setattr(torch.ops, "k3s4", NS(project=lambda x, *_: seen.append(len(x)) or torch.zeros(len(x), 2048).half()), raising=False)
    monkeypatch.setattr(dense_tm, "WO_A_BLAS", True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    x = torch.stack([rows(have, 4096), 2 * rows(have, 4096)], 1)
    out = blas._project(x, *planes(WO_A), 131072, 2048)
    assert small.few == ([] if number is None else [(have, 2048, number)]) and seen == ([have] if number is None else [])
    if number is not None:
        w = small.matrix[WO_A]
        assert torch.equal(out, torch.cat([small.product(x[:, g], w[:, g * 1024 : (g + 1) * 1024]) for g in range(2)], 1))


@pytest.mark.parametrize("on", ["0", "1"])
def test_the_switch(on):
    code = "from vllm.model_executor.kernels import v41_few_rows as f; from vllm.models.deepseek_v41 import model; print(f.ON, 'VLLM_V41_FEW_ROWS' in model._PROMPT_SWITCHES)"
    run = subprocess.run([sys.executable, "-B", "-c", code], env={**os.environ, "VLLM_V41_FEW_ROWS": on}, capture_output=True, text=True, timeout=300)
    assert run.stdout.splitlines()[-1] == f"{on == '1'} {on == '1'}", run.stderr[-800:]
