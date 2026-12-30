# SPDX-License-Identifier: Apache-2.0
"""One card's part of a prompt step (prompt.Card): the launches (prompt_rows.py), the way of the routes to the host, the copies.

Everything here goes to the stream that computes, in the order of the calls; the records alone travel on a stream of their own
(stream.py). The host waits in one place, ``routes``, and not for ever.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.model_executor.kernels.v41_wait import WAIT_SECONDS

from .bind import check
from .books import Mark
from .layout import EXPERTS, HIDDEN, LAYERS, RECORD, TOP
from .prompt import Routes
from .prompt_rows import MOST_ROWS, PromptRows
from .stream import TO_CARD, Copy, Stream
from .zone import Zone, aligned


class CardSide:
    def __init__(self, launches: PromptRows, stream: Stream, check: Callable[[], object], patience: float = WAIT_SECONDS) -> None:
        """``check``: raises when the processor's program or a card has written down a fault. ``patience``: seconds until a layer's routes
        must be there."""
        self.launches, self.pool, self.stream, self.device = launches, launches.arena, stream, stream.device
        self.check, self.patience = check, patience
        self._own_row = torch.empty(EXPERTS, dtype=torch.int32, device=self.device)  # a launch's places where they are not the table's
        self._ids = torch.empty((MOST_ROWS, TOP), dtype=torch.int32).pin_memory()
        self._weights = torch.empty((MOST_ROWS, TOP), dtype=torch.float32).pin_memory()
        self._asked: tuple[int, torch.cuda.Event] | None = None
        self._launched = 0
        self.rows = 0  # of the open step
        self.sums = self.room = self._own_row[:0]

    # -- a step ----------------------------------------------------------------------------------------------------------------------
    def bytes(self, rows: int) -> int:
        """What a step of so many rows takes of the pool for its buffers."""
        return aligned(4 * HIDDEN * rows) + aligned(self.launches.room_bytes(rows, rows * TOP))

    def open(self, rows: int, places: int, table: NDArray[np.int32]) -> None:
        """Before the first layer of a step of ``rows`` rows: its buffers behind the first ``places``, and the table [40, 384] it starts from."""
        if self.rows or not 1 <= rows <= MOST_ROWS:
            raise ValueError(f"a step of {rows} rows, while one of {self.rows} is open")
        if places < 1 or table.shape != (LAYERS, EXPERTS) or ((table >= places) & (table != self.pool.count)).any():
            raise ValueError(f"a table of {table.shape} for {places} places, the buffers of {rows} rows behind them")
        self.rows = rows
        zone = Zone(self.pool.places[places : places - (-self.bytes(rows) // RECORD)].reshape(-1))
        self.sums = zone.take((rows, HIDDEN), torch.float32)
        self.room = zone.take((self.launches.room_bytes(rows, rows * TOP),), torch.uint8)
        # Every place that is free now is so for this step's copies: whatever was launched before reads none of them later.
        self.stream.side.wait_stream(torch.cuda.current_stream(self.device))
        for layer in range(LAYERS):
            self.table(layer, table[layer])

    def close(self) -> None:
        if not self.rows or self._asked is not None:
            raise RuntimeError("no step of a prompt is open, or one ends with routes nobody read")
        self.rows = 0
        self.sums = self.room = self._own_row[:0]

    # -- prompt.Card -----------------------------------------------------------------------------------------------------------------
    def begin(self, ids: torch.Tensor, weights: torch.Tensor) -> None:
        if self._asked is not None:
            raise RuntimeError("the routes of the layer before were never read")
        n = len(ids)
        self._ids[:n].copy_(ids, non_blocking=True)
        self._weights[:n].copy_(weights, non_blocking=True)
        there = torch.cuda.Event()
        there.record()
        self._asked = n, there

    def routes(self) -> Routes:
        """Good until the next ``begin``."""
        if self._asked is None:
            raise RuntimeError("no routes were asked for")
        (n, there), self._asked = self._asked, None
        end = time.monotonic() + self.patience
        while not there.query():
            self.check()
            if time.monotonic() > end:
                raise RuntimeError(f"a prompt's routes did not come within {self.patience} s")
        return Routes(self._ids.numpy()[:n], self._weights.numpy()[:n])

    def compute(
        self, layer: int, places: NDArray[np.int32] | None, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor | None
    ) -> torch.Tensor:
        """The sums in FP32, in the step's one buffer; ``out``: that buffer, where the layer's parts so far lie."""
        if not 0 <= layer < LAYERS or not 1 <= len(x) <= self.rows:  # near a prompt's end a layer runs fewer rows than the step has
            raise ValueError(f"layer {layer} with {len(x)} rows in a step of {self.rows}")
        sums = self.sums[: len(x)]
        if out is not None and (out.data_ptr() != sums.data_ptr() or out.shape != sums.shape):
            raise ValueError("a layer's parts are added in the step's own buffer")
        if places is None:
            row = self.pool.table[layer]
        else:
            row = self._own_row
            self._write(row, places)
        self.launches.add(layer, x, ids, weights, sums, first=out is None, table=row, room=self.room)
        self._launched += 1
        return sums

    def bring(self, copies: list[Copy], behind: Mark) -> None:
        self.land(self.send(copies, behind))

    def send(self, copies: list[Copy], behind: Mark) -> torch.cuda.Event:
        return self.stream.bring(copies, behind.event)

    def hold(self, behind: Mark) -> None:
        if behind.event is not None:
            self.stream.hold(behind.event)

    def land(self, sent: torch.cuda.Event) -> None:
        torch.cuda.current_stream(self.device).wait_event(sent)

    def mark(self) -> Mark:
        event = torch.cuda.Event()
        event.record()
        return Mark(self._launched, event)

    def table(self, layer: int, places: NDArray[np.int32]) -> None:
        self._write(self.pool.table[layer, :EXPERTS], places)

    def finish(self, out: torch.Tensor) -> torch.Tensor:
        """A layer's sums, rounded once."""
        return self.launches.rounded(out)

    # --------------------------------------------------------------------------------------------------------------------------------
    def _write(self, to: torch.Tensor, places: NDArray[np.int32]) -> None:
        """A row of places, in the order of the stream. So few bytes of ordinary memory are taken along when the call returns."""
        if places.shape != (EXPERTS,) or places.dtype != np.int32 or not places.flags.c_contiguous:
            raise ValueError(f"a layer's row of places is int32 [{EXPERTS}], not {places.dtype} {places.shape}")
        stream = torch.cuda.current_stream(self.device).cuda_stream
        check(self.stream.copy(to.data_ptr(), places.ctypes.data, places.nbytes, TO_CARD, stream), "writing a layer's places")
