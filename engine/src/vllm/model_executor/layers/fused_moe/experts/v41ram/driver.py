# SPDX-License-Identifier: Apache-2.0
"""CUDA's virtual memory on the current card, as stock.py asks for it. An error of the driver is an error here."""

from __future__ import annotations

from typing import Any

import torch
from cuda.bindings import driver as cu

from .stock import PIECE


def _ok(result: tuple[Any, ...], what: str) -> Any:
    if result[0] != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: {result[0]!r}")
    return result[1] if len(result) > 1 else None


class Driver:
    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"memory is mapped on the current card, not on {device}")
        self.device = device
        self._kind = cu.CUmemAllocationProp()
        self._kind.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self._kind.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self._kind.location.id = int(_ok(cu.cuDeviceGet(device.index), "cuDeviceGet"))
        self._access = cu.CUmemAccessDesc()
        self._access.location = self._kind.location
        self._access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        least = cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM
        if PIECE % (page := _ok(cu.cuMemGetAllocationGranularity(self._kind, least), "cuMemGetAllocationGranularity")):
            raise ValueError(f"this card maps memory in pages of {page} bytes, a piece has {PIECE}")

    def reserve(self, size: int) -> int:
        return int(_ok(cu.cuMemAddressReserve(size, 0, 0, 0), f"reserving {size} bytes of addresses"))

    def make(self, size: int) -> Any:
        return _ok(cu.cuMemCreate(size, self._kind, 0), f"{size} bytes of card memory")

    def map(self, address: int, size: int, handle: Any) -> None:
        _ok(cu.cuMemMap(address, size, 0, handle, 0), "cuMemMap")

    def open(self, address: int, size: int) -> None:
        _ok(cu.cuMemSetAccess(address, size, [self._access], 1), "cuMemSetAccess")

    def unmap(self, address: int, size: int) -> None:
        _ok(cu.cuMemUnmap(address, size), "cuMemUnmap")
