# SPDX-License-Identifier: Apache-2.0
"""One card's part of a step of several prompt chunks (sweep.WideCard): what every lane has of its own beside a chunk's side (card_side.py).

The step's buffers behind the pool's first ``places``:

    lane 0's rows of the residual | lane 1's | ... | the lanes' angles | the lanes' sums | kept rows | what one chunk's experts need (CardSide)

The sums, [rows, 5120] in FP32 a lane, are there only if a processor adds its part to those of all lanes at once.
Near a prompt's end VLLM_V41_LAST_ROWS leaves a lane its last rows. The cards send them to one another, and they land beside the lane's own
place, for what is sent still lies there: in the lane's sums, which nobody needs while a layer's attention runs, or, without sums, in a place
that all lanes share, one after the other.

Of a chunk's residual, [rows, 4, 5120] in FP32, a card fills and reads its own quarter alone (VLLM_V41_HC_ROWS). The layer loop still wants a
tensor of the whole chunk's shape: one multiply reads all of it and drops the other rows' results. So a lane is given a view of that shape
which begins so far before its quarter as the other cards' rows take; there and behind it lie experts, other lanes and scratch, read by that
multiply alone and written by nobody through this view. A chunk too short to be divided has every row in the same place.
"""

from __future__ import annotations

import time
from math import prod

import numpy as np
import torch
from numpy.typing import NDArray

from .books import Mark
from .card_side import CardSide
from .layout import HIDDEN, RECORD, TOP
from .prompt import Routes
from .stream import Copy
from .zone import aligned

CHUNK, CARDS, STREAMS = 4092, 4, 4
ROW = STREAMS * HIDDEN * 4  # bytes of a row of the residual
QUARTER = CHUNK // CARDS * ROW  # 83,804,160
ANGLES = (2, 4096, 64)  # step_rope: FP32


def lanes_of(rows: int) -> int:
    return -(-rows // CHUNK)


class WideSide:
    def __init__(self, side: CardSide, lanes: int, rank: int, sums: bool = False, kept: int = 0) -> None:
        """``sums``: whether the lanes have FP32 sums of their own. ``kept``: the most rows of the residual that a card is sent of a lane
        whose last rows alone go on."""
        self.side, self.rank = side, rank
        self._sums = aligned(CHUNK * HIDDEN * 4) if sums else 0
        self._kept = aligned(kept * ROW)
        if self._kept > QUARTER:
            raise ValueError(f"{kept} kept rows do not fit a lane's {QUARTER} bytes")
        if self._sums:
            self._kept = 0  # QUARTER bytes or more a lane
        self._ids = torch.empty((lanes, CHUNK, TOP), dtype=torch.int32).pin_memory()
        self._weights = torch.empty((lanes, CHUNK, TOP), dtype=torch.float32).pin_memory()
        self._asked: dict[int, tuple[int, torch.cuda.Event]] = {}
        self._first = 0  # byte of the pool where the open step's lanes begin
        self._lanes = 0  # of the open step

    def bytes(self, rows: int) -> int:
        """What a step of so many rows takes of the pool for its buffers, one chunk or several."""
        if rows <= CHUNK + CARDS:
            return self.side.bytes(rows)
        return self._own(lanes_of(rows)) + RECORD + self.side.bytes(CHUNK)  # a chunk's side begins at a place

    def _own(self, lanes: int) -> int:
        return lanes * (QUARTER + aligned(prod(ANGLES) * 4) + self._sums) + self._kept

    def open(self, rows: int, places: int, table: NDArray[np.int32]) -> None:
        lanes = lanes_of(rows)
        if self._lanes or not 0 < lanes <= len(self._ids) or places * RECORD < CARDS * QUARTER:
            raise ValueError(f"a step of {rows} rows behind {places} places, while one of {self._lanes} chunks is open")
        self.side.open(CHUNK, places - (-self._own(lanes) // RECORD), table)
        self._first, self._lanes = places * RECORD, lanes

    def close(self) -> None:
        if self._asked:
            raise RuntimeError(f"a step ends with routes of the lanes {sorted(self._asked)} that nobody read")
        self._lanes = 0
        self.side.close()

    # -- a lane's memory, for the layer loop ---------------------------------------------------------------------------------------------
    def residual(self, lane: int, rows: int, divided: bool) -> torch.Tensor:
        """[rows, 4, 5120] with this card's rows, or all of a short chunk's, in the lane's own place."""
        width = -(-rows // CARDS)
        before = self.rank * width if divided else 0
        mine = min(width, rows - before) if divided else rows
        if not 0 <= lane < self._lanes or not 0 < mine * ROW <= QUARTER:
            raise ValueError(f"lane {lane} of {self._lanes} with {rows} rows, {mine} of them here")
        first = self._first + lane * QUARTER - before * ROW
        return self._look(first, (rows, STREAMS, HIDDEN))

    def angles(self, lane: int) -> torch.Tensor:
        if not 0 <= lane < self._lanes:
            raise ValueError(f"lane {lane} of {self._lanes}")
        return self._look(self._first + self._lanes * QUARTER + lane * aligned(prod(ANGLES) * 4), ANGLES)

    def kept(self, lane: int, landing: int, rows: int, divided: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Where ``landing`` of the lane's last rows land: [landing, 4, 5120], and where the ``rows`` that go on lie then, as in ``residual``."""
        if not 0 <= lane < self._lanes or not 0 < landing * ROW <= (self._sums or self._kept) or landing > rows:
            raise ValueError(f"lane {lane} of {self._lanes} goes on with {rows} rows, {landing} of them land here")
        beside = self._first + self._lanes * (QUARTER + aligned(prod(ANGLES) * 4)) + lane * self._sums
        return self._look(beside, (landing, STREAMS, HIDDEN)), self.residual(lane, rows, divided)

    def _look(self, first: int, shape: tuple[int, ...]) -> torch.Tensor:
        size = prod(shape) * 4
        if first < 0 or first + size > self.side.pool.usable * RECORD:
            raise ValueError(f"{size} bytes from {first} on are not in the pool")
        return self.side.pool.places.view(-1)[first : first + size].view(torch.float32).view(shape)

    # -- sweep.WideCard ------------------------------------------------------------------------------------------------------------------
    def begin(self, lane: int, ids: torch.Tensor, weights: torch.Tensor) -> None:
        if lane in self._asked:
            raise RuntimeError(f"the routes of lane {lane} in the layer before were never read")
        n = len(ids)
        self._ids[lane, :n].copy_(ids, non_blocking=True)
        self._weights[lane, :n].copy_(weights, non_blocking=True)
        there = torch.cuda.Event()
        there.record()
        self._asked[lane] = n, there

    def routes(self, lane: int) -> Routes:
        """Good until the lane's next ``begin``."""
        n, there = self._asked.pop(lane)
        end = time.monotonic() + self.side.patience * self._lanes
        while not there.query():
            self.side.check()
            if time.monotonic() > end:
                raise RuntimeError(f"the routes of lane {lane} did not come within {self.side.patience * self._lanes} s")
        return Routes(self._ids[lane, :n].numpy(), self._weights[lane, :n].numpy())

    def compute(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return self.side.finish(self.side.compute(layer, None, x, ids, weights, None))

    def add(self, lane: int, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if not self._sums or not 0 <= lane < self._lanes or not 0 < len(x) <= CHUNK:
            raise ValueError(f"no sums for {len(x)} rows of lane {lane} of {self._lanes}")
        first = self._first + self._lanes * (QUARTER + aligned(prod(ANGLES) * 4)) + lane * self._sums
        sums = self._look(first, (len(x), HIDDEN))
        self.side.launches.add(layer, x, ids, weights, sums, first=True, table=self.side.pool.table[layer], room=self.side.room)
        self.side._launched += 1  # as CardSide.compute counts: a mark carries the number of the last launch before it
        return sums

    def rounded(self, sums: torch.Tensor) -> torch.Tensor:
        return self.side.launches.rounded(sums)

    def bring(self, copies: list[Copy], behind: Mark) -> torch.cuda.Event:
        return self.side.stream.bring(copies, behind.event)

    def hold(self, behind: Mark) -> None:
        self.side.hold(behind)

    def landed(self, copies: torch.cuda.Event) -> None:
        torch.cuda.current_stream(self.side.device).wait_event(copies)

    def mark(self) -> Mark:
        return self.side.mark()

    def table(self, layer: int, places: NDArray[np.int32]) -> None:
        self.side.table(layer, places)
