# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_QUARTERS: a layer's whole planes of wq_a and wkv from the four cards' quarters, in one launch (csrc/v41quarter)."""

from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Sequence
from enum import IntFlag
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

TILE_CODES, TILE_SCALES = 40 * 4096, 40 * 512  # bytes of a tile of 32 columns, 5,120 inputs, Q8
OWN = 14  # tiles of a card, of wq_a's forty and wkv's sixteen in line
BYTES = OWN * (TILE_CODES + TILE_SCALES)  # of a layer on one card
TILES = (40, 16)  # of wq_a, of wkv


class Which(IntFlag):
    QUERY = 1
    WINDOW = 2
    BOTH = 3


def load(path: Path) -> ct.CDLL:
    lib = ct.CDLL(str(path))
    lib.quarter_fetch.argtypes = [ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_void_p), ct.c_int, ct.c_void_p]
    lib.quarter_fetch.restype, lib.quarter_bytes.restype = ct.c_int, ct.c_longlong
    if lib.quarter_bytes() != BYTES:
        raise RuntimeError(f"v41quarter: a card's part of a layer has {lib.quarter_bytes()} bytes there, {BYTES} here")
    return lib


@cache
def library() -> ct.CDLL:
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("v41quarter requires SM70")
    path = Path(__file__).with_name("v41quarter.so")
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().strip():
        raise RuntimeError(f"v41quarter digest mismatch at {path}")
    return load(path)


def fetch(lib: ct.CDLL, boxes: Sequence[int], planes: Sequence[int], which: Which, stream: int | None) -> None:
    """``boxes``: the layer's quarter on each card. ``planes``: codes and scales of wq_a, codes and scales of wkv."""
    if len(boxes) != 4 or len(planes) != 4 or any(not p or p % 16 for p in (*boxes, *planes)):
        raise ValueError("v41quarter: four aligned quarters and four aligned planes")
    if code := lib.quarter_fetch((ct.c_void_p * 4)(*boxes), (ct.c_void_p * 4)(*planes), int(which), stream):
        raise RuntimeError(f"v41quarter failed with CUDA {code}")


def cut(planes: Sequence[Tensor], card: int) -> Tensor:
    """A card's quarter of codes and scales of wq_a, codes and scales of wkv: its tiles' codes, then their scales (csrc/v41quarter/quarter.h)."""
    sizes = [n * b for n in TILES for b in (TILE_CODES, TILE_SCALES)]
    if [p.numel() for p in planes] != sizes or any(p.dtype != torch.uint8 or not p.is_contiguous() for p in planes):
        raise ValueError(f"v41quarter: planes of {[p.numel() for p in planes]} bytes, not {sizes}")
    first, last = card * OWN, (card + 1) * OWN
    parts = []
    for query, window, size in ((planes[0], planes[2], TILE_CODES), (planes[1], planes[3], TILE_SCALES)):
        parts += [query[min(first, 40) * size : min(last, 40) * size], window[max(first - 40, 0) * size : max(last - 40, 0) * size]]
    return torch.cat(parts)


def as_whole(quarter: int, card: int) -> tuple[int, int, int, int]:
    """Where the whole planes would begin if this card's quarter lay in them: for a launch that adds its own tiles' places and reads nothing else."""
    codes, scales, first = quarter, quarter + OWN * TILE_CODES, card * OWN
    return codes - first * TILE_CODES, scales - first * TILE_SCALES, codes + (40 - first) * TILE_CODES, scales + (40 - first) * TILE_SCALES
