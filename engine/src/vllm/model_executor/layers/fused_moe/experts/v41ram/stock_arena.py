# SPDX-License-Identifier: Apache-2.0
"""The pool of places over addresses of the stock: an Arena whose number of places changes while its addresses stay (stock.py, arena.py)."""

from __future__ import annotations

import ctypes
import itertools
from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

from .arena import Arena, PoolPointers
from .layout import EXPERTS, LAYERS, RECORD
from .stock import COUNT, Stock

_HOST_TO_CARD, _CARD_TO_CARD = 1, 3  # cudaMemcpyKind


class _Addresses:
    """What torch.as_tensor takes for memory of the card that somebody else owns."""

    def __init__(self, base: int, size: int) -> None:
        self.__cuda_array_interface__ = {"shape": (size,), "typestr": "|u1", "data": (base, False), "version": 3}


class StockArena(Arena):
    """``count`` is the word for "not on the cards" and never changes; ``usable`` places have memory now. ``places`` is a view of all
    addresses: from ``usable`` on a launch that touches it ends the program."""

    def __init__(self, stock: Stock, device: torch.device) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"a pool lies on the current card, not on {device}")
        self.stock, self.count, self.device = stock, COUNT, device
        self.base = stock.pool.base
        self._block = torch.as_tensor(_Addresses(self.base, stock.pool.size), device=device)
        if self._block.data_ptr() != self.base:
            raise RuntimeError("torch copied the pool instead of looking at it")
        self.places = self._block[: COUNT * RECORD].view(COUNT, RECORD)
        self.table = torch.full((LAYERS, EXPERTS + 1), COUNT, dtype=torch.int32, device=device)
        self.factors = torch.full((LAYERS, EXPERTS, 2), float("nan"), dtype=torch.float32, device=device)
        self.pointers = PoolPointers(self.base, self.table.data_ptr(), self.factors.data_ptr(), COUNT)
        self._copy = CudaRTLibrary().lib.cudaMemcpyAsync
        self._copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self._copy.restype = ctypes.c_int

    @property
    def usable(self) -> int:
        return self.stock.usable

    def address(self, place: int) -> int:
        if not 0 <= place < self.usable:
            raise ValueError(f"no place {place} among {self.usable}")
        return self.base + place * RECORD

    @property
    def nbytes(self) -> int:
        return self.stock.pool.mapped + self.table.nbytes + self.factors.nbytes

    # -- lease.Table ---------------------------------------------------------------------------------------------------------------------
    def write(self, place: NDArray[np.int32]) -> None:
        if place.shape != (LAYERS, EXPERTS) or place.dtype != np.int32 or ((place >= self.usable) & (place != COUNT)).any() or (place < 0).any():
            raise ValueError(f"a table of places is int32 [{LAYERS}, {EXPERTS}] and names none behind {self.usable}")
        rows = np.full((LAYERS, EXPERTS + 1), COUNT, np.int32)
        rows[:, :EXPERTS] = place
        # So few bytes of ordinary memory are taken along when the call returns.
        self._launch(self.table.data_ptr(), rows.ctypes.data, rows.nbytes, _HOST_TO_CARD)

    def move(self, copies: Sequence[tuple[int, int]]) -> None:
        for source, to in copies:
            self._launch(self.address(to), self.address(source), RECORD, _CARD_TO_CARD)

    def quiet(self) -> None:
        torch.cuda.current_stream(self.device).synchronize()

    def _launch(self, to: int, source: int, size: int, kind: int) -> None:
        if status := self._copy(to, source, size, kind, torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError(f"copying {size} bytes in the pool failed with CUDA {status}")


def first_places(place: NDArray[np.int32], usable: int) -> NDArray[np.int32]:
    """``place`` with an expert in every place of the ``usable`` that holds none, layer after layer in turn, the smallest number first: the
    start of a server that knows nothing of any chat."""
    new = place.copy()
    free = np.ones(usable, np.bool_)
    free[new[new != COUNT]] = False
    waiting = [iter(np.flatnonzero(row == COUNT).tolist()) for row in new]
    turn = (  # layer 0's next expert, layer 1's ...
        (layer, expert) for each in itertools.zip_longest(*waiting) for layer, expert in enumerate(each) if expert is not None
    )
    for at, (layer, expert) in zip(np.flatnonzero(free).tolist(), turn, strict=False):
        new[layer, expert] = at
    return new
