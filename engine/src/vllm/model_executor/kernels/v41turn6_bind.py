# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TURN_ATTEND6: a target layer's attention for a round's six rows, from what wq_b and wkv wrote (csrc/v41turn6/turn6.cu).

The bytes of astra_rope.prepare_q_window and v41slima's attend6, which are two launches. 7 KB of work space a card more.

VLLM_V41_TURN2: the same launch with each of its two products in two sums (v41turn2.so), so that all of a block's warps multiply and no chain
of tensor-core steps is longer than half. Other last bits, with a smaller error; no memory more.
VLLM_V41_QUICK6: the same launch, places and bytes from v41quick6.so (csrc/v41quick6/quick6.cu), a program that keeps its tensor cores busier.
"""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import NamedTuple

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels import v41ahead, v41evict
from vllm.model_executor.kernels.v41late6_bind import Late, places

logger = init_logger(__name__)
ROWS, HEADS, DIM, FAR, KEYS, PACKED, EPS = 6, 16, 512, 512, 640, 288, 1e-20
EMPTY = -1


class Work(NamedTuple):
    """Between the blocks of one launch. Two launches never use it at the same time."""

    scores: Tensor  # FP32 [6, 16, 640]
    arrived: Tensor  # int32 [counters()], zero before the first launch and, as every launch leaves them, before the next
    made: Tensor  # FP16 [7, 512]: after a launch, the rows' own window keys as prepare_q_window gives them; the seventh row is zeros


class Keys(NamedTuple):
    """What the rows look at."""

    ring: Tensor  # FP16 [256, 512], the window keys of earlier positions; the launch puts the rows' own in
    hot: Tensor  # uint8 [a power of two, 288], the packed rows
    topk: Tensor  # int32 [6, 512], the chosen ones
    ratio: int  # tokens a packed row


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.turn6.argtypes, lib.turn6.restype = [ct.POINTER(ct.c_void_p), ct.c_int, ct.c_int, ct.c_int, ct.c_void_p], ct.c_int
    if quick(lib):
        lib.turn6_counters.argtypes, lib.turn6_counters.restype = [], ct.c_int
    if hasattr(lib, "turn6_ahead"):
        lib.turn6_ahead.argtypes, lib.turn6_ahead.restype = [*lib.turn6.argtypes, ct.POINTER(v41ahead.Plan)], ct.c_int
    return lib


@cache
def library(two: bool = False) -> ct.CDLL:
    path = Path(__file__).with_name("v41turn2.so" if two else "v41turn6.so")
    lib = _checked(path)
    if hasattr(lib, "turn2") != two:
        raise RuntimeError(f"{path} is the other form")
    return lib


@cache
def quick_library() -> ct.CDLL:
    """VLLM_V41_QUICK6; it can take a settle's coefficients (VLLM_V41_LATE6) too."""
    return _checked(v41ahead.build_of(v41evict.build_of(Path(__file__).with_name("v41quick6.so")), "wo_a"))


def _checked(path: Path) -> ct.CDLL:
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"{path.stem} digest mismatch at {path}")
    return load(path)


def quick(lib: ct.CDLL) -> bool:
    return hasattr(lib, "turn6_counters")


def counters(lib: ct.CDLL | None) -> int:
    return lib.turn6_counters() if lib is not None and quick(lib) else ROWS


def new_work(device: torch.device, lib: ct.CDLL | None = None) -> Work:
    """For `lib`'s launches; before any capture: a graph does not run while it is captured. Scores begin as `EMPTY`, a word that no score is: v41quick6
    tells by it that a score is not there yet, and leaves every word so. v41turn6 does not look."""
    scores = torch.full((ROWS, HEADS, KEYS), EMPTY, dtype=torch.int32, device=device).view(torch.float32)
    return Work(scores, torch.zeros(counters(lib), dtype=torch.int32, device=device), torch.zeros(ROWS + 1, DIM, dtype=torch.float16, device=device))


@cache
def _witness(form: str) -> None:
    logger.info("VLLM_V41_TURN_ATTEND6=1 captured on SM70: the attention turns its queries and makes its own window keys")
    if form == "quick":
        logger.info("VLLM_V41_QUICK6=1 captured on SM70: the attention by v41quick6")
    if form == "two":
        logger.info("VLLM_V41_TURN2=1 captured on SM70: each of the attention's products in two sums")


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def turn6(
    q: Tensor, low: Tensor, norm: Tensor, positions: Tensor, valid: Tensor, angles: Tensor, keys: Keys, sink: Tensor, work: Work,
    lib: ct.CDLL | None = None, stream: Callable[[], int | None] = _stream, stamps: Tensor | None = None,
    late: Late | None = None, ahead: v41ahead.Plan | None = None,
) -> Tensor:  # fmt: skip
    """FP16 [6, 16, 512], turned back and rounded, as wo_a reads it. `stamps`: only for a build with -DSTAMPS.
    `late`: the settle before this launch, whose coefficients it makes too; v41late6's and v41quick6's builds can.
    `ahead`: what the launch reads for wo_a, the launch behind it; v41quick6_ahead's can."""
    lib, on, rows = lib or library(), q.device, keys.hot.shape[0]
    fast = quick(lib)
    f16, f32, i32 = torch.float16, torch.float32, torch.int32
    if keys.ratio not in (1, 2) or not 512 <= rows <= 1 << 30 or rows & rows - 1:
        raise ValueError(f"v41turn6: ratio 1 or 2 and a power of two of packed rows, got {keys.ratio} and {rows}")
    out = torch.empty(ROWS, HEADS, DIM, dtype=f16, device=on)
    wanted = [
        (q, (ROWS, HEADS, DIM), f16, 16), (low, (ROWS, DIM), f16, 16), (norm, (DIM,), f32, 16), (keys.ring, (256, DIM), f16, 16),
        (positions, (ROWS,), torch.int64, 8), (valid, (ROWS,), torch.bool, 1), (keys.topk, (ROWS, FAR), i32, 16),
        (keys.hot, (rows, PACKED), torch.uint8, 16), (sink, (HEADS,), f32, 4), (angles, (ROWS, 64), f32, 16),
        (work.scores, (ROWS, HEADS, KEYS), f32, 16), (work.arrived, (counters(lib),), i32, 4), (work.made, (ROWS + 1, DIM), f16, 16),
        (out, (ROWS, HEADS, DIM), f16, 16), *([] if stamps is None else [(stamps, (60, 16 if fast else 8, 2), torch.int64, 8)]),
    ]  # fmt: skip
    own, more = len(wanted), places(late, wanted)
    if late is not None and (stamps is not None or not (fast or hasattr(lib, "settle6") or hasattr(lib, "turn2"))):
        raise ValueError("v41turn6: this build has no block for a settle's coefficients")
    for t, shape, dtype, align in wanted:
        if t.shape != shape or t.dtype != dtype or t.device != on or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"v41turn6 needs aligned contiguous {shape} {dtype} on {on}, got {tuple(t.shape)} {t.dtype} on {t.device}")
    at = [t.data_ptr() for t, *_ in wanted[:own]] + more
    given = (ct.c_void_p * len(at))(*at), rows, keys.ratio, 1, stream()
    if code := lib.turn6(*given) if ahead is None else lib.turn6_ahead(*given, ct.byref(ahead)):
        raise RuntimeError(f"v41turn6 failed with CUDA {code}")
    if on.type == "cuda" and torch.cuda.is_current_stream_capturing():
        _witness("quick" if fast else "two" if hasattr(lib, "turn2") else "")
    return out
