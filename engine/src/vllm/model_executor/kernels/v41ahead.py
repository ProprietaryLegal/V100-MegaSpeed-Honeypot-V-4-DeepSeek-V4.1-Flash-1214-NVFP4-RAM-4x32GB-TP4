# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_READ_AHEAD: a launch of a round that waits for sums, not for the card's memory, reads the next launch's weights beside its own work.

The split and the attention leave 46 and 19 of a V100's 80 units free and its memory nearly idle. Blocks on those units read the first megabytes of wq_b and
of wo_a (csrc/v41ahead/ahead.cuh) as soon as the launch has its own words; the launch behind finds them in the second cache, 6 MB for the whole card. They
write nothing: no value changes. The libraries with these blocks (``-DAHEAD``) lie beside the ones without, as NAME_ahead.so, with one entry more, which
takes a plan. Tried and not kept, MEASURED on one V100 2026-12-26: a settle that reads the router's matrix (6 us a layer lost
where it waits 4 us, 1 where it does not), and a launch of its own on a second stream (5 to 13 us lost).
"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Literal

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
Target = Literal["wq_b", "wo_a"]
SWITCH, SECTOR, MOST, MIB, CACHE_MIB = "VLLM_V41_RAM_READ_AHEAD", 32, 6, 1 << 20, 6
CLOCKS_A_US = 1530  # a V100's in a round
# Free units beside the launch that reads for it: the split's 34 blocks and the attention's 61 stand on a unit each.
BLOCKS: dict[Target, int] = {"wq_b": 46, "wo_a": 19}


class Plan(ct.Structure):
    """ahead::Plan."""

    _fields_ = [("place", ct.c_void_p * MOST), ("sectors", ct.c_int * MOST), ("count", ct.c_int), ("blocks", ct.c_int), ("after", ct.c_int64), ("nowhere", ct.c_void_p)]


@dataclass(frozen=True)
class Read:
    """The first ``mib`` of a matrix, ``after_us`` behind the blocks' start."""

    mib: int
    after_us: int


def parse(text: str) -> dict[Target, Read]:
    """wq_b=3@5,wo_a=4@5: MiB @ microseconds."""
    given: dict[Target, Read] = {}
    for part in filter(None, text.split(",")) if text else ():
        name, _, amount = part.partition("=")
        mib, at, us = amount.partition("@")
        if name not in BLOCKS or name in given or not at or not mib.isdecimal() or not us.isdecimal() or not 0 < int(mib) <= CACHE_MIB or int(us) > 20:
            raise ValueError(f"{SWITCH}: wq_b=N@T,wo_a=N@T, N from 1 to {CACHE_MIB} MiB, T up to 20 us, each at most once; got {text!r}")
        given[name] = Read(int(mib), int(us))
    if text and (not given or text.count(",") != len(given) - 1):
        raise ValueError(f"{SWITCH}: got {text!r}")
    return given


def reads(target: Target) -> Read | None:
    return parse(envs.VLLM_V41_RAM_READ_AHEAD).get(target)


def needs() -> None:
    """At the start. What each of the two hangs on, and what cannot stand beside it."""
    for target, host in (("wq_b", "VLLM_V41_WIDE6"), ("wo_a", "VLLM_V41_QUICK6")):
        if (read := reads(target)) is None:
            continue
        if not getattr(envs, host):
            raise ValueError(f"{SWITCH}: {target} is read by {host}'s launch, which is off")
        logger.info("%s=%s active: %s's launch reads %d MiB of %s from %d us on", SWITCH, envs.VLLM_V41_RAM_READ_AHEAD, host, read.mib, target, read.after_us)
    if envs.VLLM_V41_RAM_READ_AHEAD and envs.VLLM_V41_EVICT6:
        raise ValueError(f"{SWITCH} and VLLM_V41_EVICT6: one keeps weights in the second cache, the other sends them out; choose one")


def build_of(library: Path, target: Target) -> Path:
    """The file of the kernel library whose launch reads ``target`` ahead."""
    return library if reads(target) is None else library.with_stem(library.stem + "_ahead")


def plan(target: Target, wanted: Read, pieces: Sequence[Tensor]) -> Plan:
    """The first megabytes of a matrix that lies in ``pieces``."""
    left = wanted.mib * MIB
    begins: list[int] = []
    sectors: list[int] = []
    for t in pieces:
        if not t.is_contiguous():
            raise ValueError(f"{SWITCH}: a piece of {target} has gaps")
        if take := min(left, t.numel() * t.element_size()) // SECTOR:
            begins.append(t.data_ptr() // SECTOR * SECTOR)  # the sector it begins in
            sectors.append(take)
            left -= take * SECTOR
    if not 0 < len(begins) <= MOST:
        raise ValueError(f"{SWITCH}: {target} lies in {len(begins)} pieces, a plan holds 1 to {MOST}")
    if pieces[0].is_cuda and torch.cuda.is_current_stream_capturing():
        _witness(target, sum(sectors) * SECTOR / MIB, wanted.after_us)
    return Plan((ct.c_void_p * MOST)(*begins), (ct.c_int * MOST)(*sectors), len(begins), BLOCKS[target], wanted.after_us * CLOCKS_A_US, None)


@cache
def _witness(target: Target, mib: float, after_us: int) -> None:
    logger.info("%s captured on SM70: %.1f MiB of %s, %d us behind the start of the launch before it, by %d of its blocks", SWITCH, mib, target, after_us, BLOCKS[target])
