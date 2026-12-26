# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DENSE8: DeepSeek's own 8-bit matrices on the card, their FP16 form for a prompt's multiplies (csrc/v41dense8/unpack8.cu) and
the launches of a round's one to six rows (csrc/v41dense8/lean8.cu)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Final, NamedTuple

import torch
from torch import Tensor

from vllm.models.deepseek_v41.draft_pack import pack_dense8

LIBRARY: Final = Path(__file__).with_name("v41unpack8.so")
LEAN: Final = Path(__file__).with_name("v41lean8.so")
ROWS: Final = 6  # the most that a launch of lean8 takes
WARPS: Final = 4  # in a block: small blocks spread evenly over the card's 80 units


class Form(NamedTuple):
    """How a launch of lean8 adds up a sum."""

    inputs: int  # in a warp's group: 128 or 64
    chains: int  # warps that share a sum
    splits: int = 1  # parts of the inputs with a sum of their own


# By a matrix's inputs. measured, whole layers on one V100: 346.5 us a layer, with groups of 128 in the first four 352.4.
FORMS: Final = {1280: Form(64, 4), 4096: Form(64, 8), 2048: Form(64, 4), 5120: Form(64, 8, 2), 576: Form(64, 9)}
# With a scale 2^(s - 127) of these every weight is a FP16 number: E4M3's smallest step 2^-9 stays at or above 2^-24, its largest code 448
# below 65,504. 1214's own go from 113 to 121 (MEASURED over all 240 matrices).
SCALES: Final = range(112, 135)


class Packed(NamedTuple):
    """A card's part of one matrix [outputs, inputs], as draft_pack.pack_dense8 lays it."""

    codes: Tensor  # E4M3 bytes [outputs / 32, inputs / 16, 32, 16]
    scales: Tensor  # E8M0 bytes [outputs / 32, inputs / 32]

    @property
    def outputs(self) -> int:
        return self.codes.shape[0] * 32

    @property
    def inputs(self) -> int:
        return self.codes.shape[1] * 16


def pack(weight: Tensor, scale: Tensor) -> Packed:
    """[outputs, inputs] E4M3 and [outputs / 32, inputs / 32] E8M0 bytes. Refuses what is not exact in FP16."""
    codes, scales = pack_dense8(weight, scale)
    low, high = int(scales.min()), int(scales.max())
    if low not in SCALES or high not in SCALES:
        raise ValueError(f"VLLM_V41_DENSE8: scales from 2^{low - 127} to 2^{high - 127} are not all exact in FP16")
    return Packed(codes, scales)


class _Bank(ct.Structure):
    _fields_ = [("codes", ct.c_void_p), ("scale", ct.c_void_p), ("n", ct.c_int64)]


class _Args(ct.Structure):
    _fields_ = [("out", ct.c_void_p), ("ld", ct.c_int64), ("bank", _Bank * 2), ("k", ct.c_int64)]


class _Plane(ct.Structure):
    _fields_ = [("codes", ct.c_void_p), ("scale", ct.c_void_p), ("out", ct.c_void_p), ("out_ld", ct.c_int64), ("x_off", ct.c_int64), ("columns", ct.c_int64)]


class _Lean(ct.Structure):
    _fields_ = [("plane", _Plane * 2), ("x", ct.c_void_p), ("ldx", ct.c_int64), ("rows", ct.c_int), ("groups", ct.c_int), ("steps", ct.c_int), ("chains", ct.c_int), ("splits", ct.c_int)]


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.unpack8_launch.argtypes, lib.unpack8_launch.restype = [ct.POINTER(_Args), ct.c_int, ct.c_void_p], ct.c_int
    return lib


def load_lean(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.lean8_launch.argtypes, lib.lean8_launch.restype = [ct.POINTER(_Lean), ct.c_void_p], ct.c_int
    return lib


def _checked(path: Path) -> Path:
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("VLLM_V41_DENSE8 requires sm_70")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"VLLM_V41_DENSE8: digest mismatch at {path}")
    return path


@cache
def library() -> ct.CDLL:
    return load(_checked(LIBRARY))


@cache
def lean() -> ct.CDLL:
    return load_lean(_checked(LEAN))


def arguments(out: Tensor, matrices: Sequence[Packed]) -> _Args:
    """``matrices`` side by side in ``out`` [inputs, all their outputs]. Refuses matrices that do not fill it."""
    if not 1 <= len(matrices) <= 2 or out.ndim != 2 or out.dtype != torch.float16 or out.stride(1) != 1:
        raise ValueError(f"VLLM_V41_DENSE8 cannot write {tuple(out.shape)} {out.dtype} from {len(matrices)} matrices")
    k, n = out.shape
    banks = (_Bank * 2)()
    for bank, m in zip(banks, matrices):
        tiles, groups = m.codes.shape[:2]
        if (
            m.codes.shape != (tiles, groups, 32, 16)
            or m.scales.shape != (tiles, groups // 2)
            or m.inputs != k
            or any(t.dtype != torch.uint8 or t.device != out.device or not t.is_contiguous() for t in m)
        ):
            raise ValueError(f"VLLM_V41_DENSE8: codes {tuple(m.codes.shape)} and scales {tuple(m.scales.shape)} are no matrix of {k} inputs")
        bank.codes, bank.scale, bank.n = m.codes.data_ptr(), m.scales.data_ptr(), m.outputs
    if sum(m.outputs for m in matrices) != n:
        raise ValueError(f"VLLM_V41_DENSE8: matrices of {[m.outputs for m in matrices]} outputs do not fill {n}")
    return _Args(out.data_ptr(), out.stride(0), banks, k)


def unpack(out: Tensor, matrices: Sequence[Packed]) -> None:
    """The FP16 weights, a row for each input: ``x @ out`` is the product."""
    if code := library().unpack8_launch(ct.byref(arguments(out, matrices)), WARPS, torch.cuda.current_stream(out.device).cuda_stream):
        raise RuntimeError(f"VLLM_V41_DENSE8: the launch failed with CUDA {code}")


def lean_arguments(outs: Sequence[Tensor], x: Tensor, matrices: Sequence[Packed], *, apart: bool, form: Form | None = None) -> _Lean:
    """One or two matrices of one shape: ``x`` [1 to 6 rows, inputs] by each of them into its own of ``outs``. ``apart``: each has its own part
    of x's inputs, in line."""
    k = matrices[0].inputs
    if not 1 <= len(matrices) <= 2 or len(outs) != len(matrices) or k not in FORMS:
        raise ValueError(f"VLLM_V41_DENSE8: no launch for {len(matrices)} matrices of {k} inputs into {len(outs)}")
    if x.shape != (len(x), k * (len(matrices) if apart else 1)) or not 1 <= len(x) <= ROWS or x.dtype != torch.float16 or not x.is_contiguous():
        raise ValueError(f"VLLM_V41_DENSE8: {tuple(x.shape)} {x.dtype} are not up to {ROWS} rows for {k} inputs")
    planes = (_Plane * 2)()
    for i, (plane, m, out) in enumerate(zip(planes, matrices, outs, strict=False)):
        tiles, groups = m.codes.shape[:2]
        if (
            m.codes.shape != (tiles, k // 16, 32, 16)
            or m.scales.shape != (tiles, groups // 2)
            or any(t.dtype != torch.uint8 or t.device != x.device or not t.is_contiguous() for t in m)
            or out.shape != (len(x), tiles * 32)
            or out.dtype != torch.float16
            or out.device != x.device
            or out.stride(1) != 1
        ):
            raise ValueError(f"VLLM_V41_DENSE8: codes {tuple(m.codes.shape)}, scales {tuple(m.scales.shape)} do not make {tuple(out.shape)} of {k} inputs")
        plane.codes, plane.scale, plane.out, plane.out_ld, plane.x_off, plane.columns = m.codes.data_ptr(), m.scales.data_ptr(), out.data_ptr(), max(out.stride(0), tiles * 32), i * k * apart, tiles * 32
    form = form or FORMS[k]
    return _Lean(planes, x.data_ptr(), x.shape[1], len(x), k // form.inputs, form.inputs // 32, form.chains, form.splits)


def rows(outs: Sequence[Tensor], x: Tensor, matrices: Sequence[Packed], *, apart: bool = False, form: Form | None = None) -> None:
    if code := lean().lean8_launch(ct.byref(lean_arguments(outs, x, matrices, apart=apart, form=form)), torch.cuda.current_stream(x.device).cuda_stream):
        raise RuntimeError(f"VLLM_V41_DENSE8: the launch failed with CUDA {code}")
