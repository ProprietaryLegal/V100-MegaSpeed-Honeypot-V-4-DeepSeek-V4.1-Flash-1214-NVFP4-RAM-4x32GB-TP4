# SPDX-License-Identifier: Apache-2.0
"""The drafter's routed experts over a table shorter than 128 (v41kept5.so, csrc/v41kept5/kept5.cu): the multiplies of v41dk23's ``expert``, the same bytes."""

from __future__ import annotations

import ctypes as ct
import hashlib
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

ROWS, ROUTES, HIDDEN, INNER = 5, 15, 5120, 576
F16, F32, I32, U8 = torch.float16, torch.float32, torch.int32, torch.uint8


class Args(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("code", "scale", "scales_of", "x", "y", "perm", "ids", "off")]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.kept5.argtypes = [ct.c_int, ct.POINTER(Args), ct.c_void_p]
    return lib


@cache
def library() -> ct.CDLL:
    path = Path(__file__).with_name("v41kept5.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41kept5 digest mismatch at {path}")
    return load(path)


class Experts:
    """In the place of ``torch.ops.v41dk23.expert`` in the draft chain, its words in its order. ``kept``: how many experts each layer's table has."""

    def __init__(self, kept: tuple[int, ...], lib: ct.CDLL | None = None) -> None:
        self.kept, self.lib = kept, library() if lib is None else lib

    def __call__(self, down: bool, x: Tensor, code: Tensor, scale: Tensor, scales_of: Tensor, perm: Tensor, groups: Tensor, off: Tensor, out: Tensor) -> None:
        n, k = (HIDDEN, INNER) if down else (2 * INNER, HIDDEN)
        kept = len(scales_of)
        if kept not in self.kept:
            raise ValueError(f"v41kept5: a table of {kept} experts, the layers have {self.kept}")
        given = (
            ("code", code, (kept * n * k // 2,), U8, 8), ("scale", scale, (kept * n * k // 32,), U8, 1), ("scales_of", scales_of, (kept,), F32, 4),
            ("x", x, (ROUTES if down else ROWS, k), F16, 16), ("y", out, (ROUTES, n), F16, 4),
            ("perm", perm, (ROUTES,), I32, 4), ("ids", groups, (ROUTES,), I32, 4), ("off", off, (ROUTES + 1,), I32, 4),
        )  # fmt: skip
        for name, t, shape, dtype, place in given:
            if tuple(t.shape) != shape or t.dtype != dtype or not t.is_contiguous() or t.data_ptr() % place or t.device != x.device:
                raise ValueError(f"v41kept5 {name}: {tuple(t.shape)} {t.dtype} on {t.device}, wanted {shape} {dtype} on {place} bytes")
        a = Args(*(t.data_ptr() for _, t, *_ in given))
        stream = torch.cuda.current_stream(x.device).cuda_stream if x.is_cuda else None
        if code_ := self.lib.kept5(int(down), ct.byref(a), stream):
            raise RuntimeError(f"v41kept5: CUDA error {code_}")
