# SPDX-License-Identifier: Apache-2.0
"""The embedding table in host memory (VLLM_V41_RAM_EMBED): 108.5 MiB of every card, a place for 24 experts.

A step reads one packed row of 3,520 bytes a token and nothing else of the table. The four workers map one piece of host memory with all rows, and
the cards read it over PCIe where they lie: a round's six rows are 21 KB, a chunk's 4,092 are 14 MB, a quarter of them on each card. The
kernels stay as they are, they only get other addresses; those of the other cards' rows were NVLink addresses before (open6.py).
"""

from __future__ import annotations

import ctypes
import logging
import os
from pathlib import Path
from typing import Any, Protocol

import torch
from torch import Tensor

from .layout import CARDS
from .store import _REGISTER, _map

logger = logging.getLogger(__name__)
SHM = Path("/dev/shm")


class Group(Protocol):
    """The four workers (engine: the group of the tensor-parallel cards)."""

    rank_in_group: int

    def broadcast_object(self, obj: Any = None, src: int = 0) -> Any: ...

    def barrier(self) -> None: ...


class Card(Protocol):
    def register(self, host: int, size: int) -> None: ...  # from now on launches of this card read there, at the same address

    def view(self, at: int, shape: tuple[int, int]) -> Tensor: ...  # bytes at an address that launches can read


class _Bytes:
    def __init__(self, at: int, shape: tuple[int, int]) -> None:
        self.__cuda_array_interface__ = {"shape": shape, "typestr": "|u1", "data": (at, False), "version": 3}


class Cuda:
    """The current card."""

    def register(self, host: int, size: int) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        runtime, seen = CudaRTLibrary().lib, ctypes.c_void_p()
        if status := runtime.cudaHostRegister(ctypes.c_void_p(host), ctypes.c_size_t(size), _REGISTER):
            raise RuntimeError(f"registering the embedding failed with CUDA {status}")
        if status := runtime.cudaHostGetDevicePointer(ctypes.byref(seen), ctypes.c_void_p(host), 0):
            raise RuntimeError(f"mapping the embedding failed with CUDA {status}")
        if seen.value != host:
            raise RuntimeError("the card sees the embedding at another address than the host")

    def view(self, at: int, shape: tuple[int, int]) -> Tensor:
        return torch.as_tensor(_Bytes(at, shape), device=torch.device("cuda", torch.cuda.current_device()))


def move(group: Group, rows: Tensor, card: Card, folder: Path = SHM) -> tuple[Tensor, list[int]]:
    """Collective. This card's packed ``rows`` where they lie from now on, and the addresses of every card's as this card reads them. The memory
    lives as long as one of the workers, for nothing names it any more when this returns."""
    if rows.dtype != torch.uint8 or rows.ndim != 2 or not rows.is_contiguous():
        raise ValueError(f"packed rows are contiguous bytes, not {rows.dtype} {tuple(rows.shape)}")
    rank, part = group.rank_in_group, rows.numel()
    path, size = group.broadcast_object((str(folder / f"v41ram-embed-{os.getpid()}"), part) if rank == 0 else None, src=0)
    if size != part:
        raise RuntimeError(f"the first card holds {size} bytes of the embedding, card {rank} {part}")
    if rank == 0:
        with open(path, "xb") as made:
            os.posix_fallocate(made.fileno(), 0, CARDS * part)  # a full /dev/shm is an error here and not a fault later
    group.barrier()
    with open(path, "r+b", buffering=0) as file:
        file.seek(rank * part)
        left = memoryview(rows.cpu().numpy().reshape(-1))
        while left:
            left = left[file.write(left) :]
        group.barrier()
        base = _map(file.fileno(), CARDS * part)
    group.barrier()
    if rank == 0:
        os.unlink(path)
    card.register(base, CARDS * part)
    tables = [base + r * part for r in range(CARDS)]
    mine = card.view(tables[rank], (rows.shape[0], rows.shape[1]))
    if mine.data_ptr() != tables[rank]:
        raise RuntimeError("torch copied the embedding instead of looking at it")
    logger.info("VLLM_V41_RAM_EMBED=1 active (rank %d): %d MiB of the embedding lie in host memory", rank, part >> 20)
    return mine, tables
