# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WO_A_PLACE: wo_a's two groups multiplied where their rows and results lie."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41 import dense_tm, fixed_blas

WIDE, K = 1024, 4096


@pytest.fixture
def adapter(monkeypatch):
    """prefill_dense_blas without its library, on the CPU; cuBLAS is a loop over the addresses and strides it is given."""
    path = Path(dense_tm.__file__).with_name("prefill_dense_blas.py")
    text = path.read_text()
    for old, new in (("_ARTIFACT = _load_artifact()\n", "_ARTIFACT = None\n"), ("\ndirect_register_custom_op(\n", "\n(lambda **_: None)(\n")):
        assert text.count(old) == 1
        text = text.replace(old, new)
    module = ModuleType("vllm.models.deepseek_v41.prefill_dense_blas_cpu")
    module.__package__, module.__file__ = "vllm.models.deepseek_v41", str(path)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(compile(text, str(path), "exec"), module.__dict__)  # noqa: S102 (our own file)
    calls = []

    def seen(at, columns, rows, apart):
        """columns numbers of each of the rows, a stride apart"""
        return np.lib.stride_tricks.as_strided(
            np.ctypeslib.as_array(ctypes.cast(at, ctypes.POINTER(ctypes.c_uint16)), (rows * apart - (apart - columns),)).view(np.float16),
            (rows, columns), (2 * apart, 2),
        )

    class Library:
        def cublasGemmEx(self, *a):
            v = [x.value if hasattr(x, "value") else x for x in a]
            n, m, k = v[3:6]
            assert v[1:3] == [0, 0] and [v[8], v[11], v[15]] == [2, 2, 2] and v[17] == 68
            calls.append((m, n, k, v[18]))
            w, x, out = seen(v[7], n, k, v[9]), seen(v[10], k, m, v[12]), seen(v[14], n, m, v[16])
            out[:] = (x[:, :2].astype(np.float32) @ w[:2].astype(np.float32)).astype(np.float16)
            return 0

    handle = object.__new__(fixed_blas._Handle)
    handle.lib, handle.handle = Library(), ctypes.c_void_p(5)
    handle.one, handle.zero = ctypes.c_float(1), ctypes.c_float(0)
    monkeypatch.setattr(fixed_blas, "_handle", lambda device: handle)
    monkeypatch.setattr(dense_tm, "WO_A_BLAS", True)
    monkeypatch.setattr(dense_tm, "WO_A_PLACE", True)
    module.calls = calls
    return module


def drawn(rows):
    """rows and weights of which only the first two of the K numbers are not nought"""
    g = torch.Generator().manual_seed(rows)
    x, w = torch.zeros(rows, 2, K).half(), torch.zeros(K, 2 * WIDE).half()
    x[..., :2], w[:2] = torch.randn(rows, 2, 2, generator=g).half(), torch.randn(2, 2 * WIDE, generator=g).half()
    return x, w


@pytest.mark.parametrize("rows", [1024, 2046, 4092, 4096])
def test_each_group_takes_its_own_columns(adapter, rows):
    x, w = drawn(rows)
    want = torch.cat([(x[:, g].float() @ w[:, g * WIDE : (g + 1) * WIDE].float()).half() for g in range(2)], 1)
    kept = x.clone(), w.clone()
    got = adapter._in_place(x, w, x.new_empty((len(x), w.shape[1])))
    assert got.shape == (rows, 2 * WIDE) and torch.equal(got, want)
    assert torch.equal(x, kept[0]) and torch.equal(w, kept[1])
    assert adapter.calls == [(rows, WIDE, K, fixed_blas.OWN_CHOICE)] * 2


def test_which_steps_need_no_copies(monkeypatch):
    monkeypatch.setattr(dense_tm, "WO_A_BLAS", True)
    for on in (False, True):
        monkeypatch.setattr(dense_tm, "WO_A_PLACE", on)
        taken = [m for m in (6, 65, 513, 893, 1023, 1024, 4092, 4096, 4097) if dense_tm.takes_wo_a_place(torch.empty(m, 2, K).half())]
        assert taken == ([1024, 4092, 4096] if on else [])


def test_a_matrix_in_a_wider_one_only_where_it_is_asked_for(adapter):
    x, w = drawn(893)
    out = torch.empty(893, 2 * WIDE).half()
    group = x[:, 1], w[:, WIDE:], out[:, WIDE:], fixed_blas.OWN_CHOICE
    with pytest.raises(ValueError, match="contiguous"):
        fixed_blas.multiply(*group)
    with pytest.raises(ValueError, match="contiguous"):  # numbers of a row that do not lie side by side
        fixed_blas.multiply(torch.zeros(893, 2 * K).half()[:, ::2], *group[1:], apart=True)
    with pytest.raises(ValueError, match="not exact"):  # cuBLAS's own choice adds otherwise under 513 rows
        fixed_blas.multiply(x[:512, 1], w[:, WIDE:], out[:512, WIDE:], fixed_blas.OWN_CHOICE, apart=True)
    assert adapter.calls == []


@pytest.mark.parametrize("place, by_blas, ok", [("0", "0", True), ("1", "1", True), ("1", "0", False)])
def test_the_switch(place, by_blas, ok):
    code = "from vllm.models.deepseek_v41 import dense_tm, model; print(dense_tm.WO_A_PLACE, 'VLLM_V41_WO_A_PLACE' in model._PROMPT_SWITCHES)"
    env = {**os.environ, "VLLM_V41_WO_A_PLACE": place, "VLLM_V41_WO_A_BLAS": by_blas}
    run = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, timeout=300)
    if ok:
        assert run.stdout.splitlines()[-1] == f"{place == '1'} {place == '1'}", run.stderr[-800:]
    else:
        assert run.returncode and "requires VLLM_V41_WO_A_BLAS=1" in run.stderr
