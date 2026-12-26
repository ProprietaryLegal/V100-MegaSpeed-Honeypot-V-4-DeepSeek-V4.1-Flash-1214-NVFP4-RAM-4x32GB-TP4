# SPDX-License-Identifier: Apache-2.0
"""One pool of places on this card for the routed experts of all layers (csrc/v41ram/pool.h).

A place holds one record of the store: this card's quarter of one expert, in one piece and in the store's own order (mailbox.h), which is
the order the card's kernels read. So an expert comes to the card with one copy and no launch. Which expert lies where says ``table``;
nobody writes it while a round runs. The two factors of a record go by layer and expert, not by place: they never change.
"""

from __future__ import annotations

import ctypes
from typing import NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from .layout import EXPERTS, LAYERS, RECORD

_PAGE = 2 << 20


class Piece(NamedTuple):
    address: int  # on the card
    offset: int  # in the record
    size: int  # bytes


class PoolPointers(ctypes.Structure):
    """Pool of card.cu."""

    _fields_ = [("base", ctypes.c_void_p), ("table", ctypes.c_void_p), ("factors", ctypes.c_void_p), ("places", ctypes.c_int)]


class Arena:
    """``count`` places. ``table`` [layer, expert]: the expert's place, or ``count`` where it is not on the card; its last column is always ``count``."""

    def __init__(self, count: int, device: torch.device) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device() or count < 1:
            raise ValueError(f"a pool needs places on the current card, got {count} on {device}")
        self.count, self.device = count, device
        self._block = torch.empty(count * RECORD + _PAGE, dtype=torch.uint8, device=device)
        start = -self._block.data_ptr() % _PAGE
        self.places = self._block[start : start + count * RECORD].view(count, RECORD)
        self.base = self.places.data_ptr()
        self.table = torch.full((LAYERS, EXPERTS + 1), count, dtype=torch.int32, device=device)
        # Until load_factors: a layer computed too early is not a number.
        self.factors = torch.full((LAYERS, EXPERTS, 2), float("nan"), dtype=torch.float32, device=device)
        self.pointers = PoolPointers(self.base, self.table.data_ptr(), self.factors.data_ptr(), count)

    def address(self, place: int) -> int:
        if not 0 <= place < self.count:
            raise ValueError(f"no place {place} among {self.count}")
        return self.base + place * RECORD

    def pieces(self, place: int) -> tuple[Piece, ...]:
        return (Piece(self.address(place), 0, RECORD),)

    def load_factors(self, factors: NDArray[np.float32]) -> None:
        """This card's [layers, experts, 2] of the store: gate and up, down."""
        if factors.shape != (LAYERS, EXPERTS, 2) or factors.dtype != np.float32 or not (np.isfinite(factors) & (factors > 0)).all():
            raise ValueError(f"factors must be finite positive float32 [{LAYERS}, {EXPERTS}, 2], got {factors.dtype} {factors.shape}")
        self.factors.copy_(torch.from_numpy(np.ascontiguousarray(factors)))

    @property
    def nbytes(self) -> int:
        return self._block.nbytes + self.table.nbytes + self.factors.nbytes
