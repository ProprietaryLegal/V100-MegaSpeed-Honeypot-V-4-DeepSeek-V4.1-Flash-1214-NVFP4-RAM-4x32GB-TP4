# SPDX-License-Identifier: Apache-2.0
"""A layer's routed experts for 1 to 4,096 rows of a prompt or a turn, as far as they have a place in the pool (csrc/v41ram/prompt.cu).

Routes whose expert has no place are left out. So a chunk can go through in one pass, or in several with other experts in the pool each time:
``add`` keeps the sums of the passes in FP32, ``rounded`` rounds them once. A pass reads the table with its first launch alone and the places until
its third has ended: a place may be filled anew on the same stream behind a pass, not before.
"""

from __future__ import annotations

import torch

from .arena import Arena
from .bind import PromptLibrary, check
from .layout import EXPERTS, HIDDEN, TOP

MOST_ROWS = 4096


class PromptRows:
    """One a card, for all layers. ``routes``: the most routes of a pass whose expert has a place, by default every route; a pass with more ends
    the program. The buffers hold that many, 11,392 bytes each. ``room``: the buffer, else one from PyTorch's allocator for the call.
    ``table``: int32 [384] or more on the card, an expert's place or arena.count and above for none; by default the layer's row of the pool's."""

    def __init__(self, arena: Arena, library: PromptLibrary | None = None) -> None:
        self.arena, self.lib = arena, library or PromptLibrary()

    def room_bytes(self, rows: int, routes: int) -> int:
        return self.lib.side(rows, routes) + self.lib.wide(routes)

    def part(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, routes: int | None = None, table: torch.Tensor | None = None, room: torch.Tensor | None = None) -> torch.Tensor:
        """This card's FP16 part of the layer's sum, in one pass."""
        out = torch.empty_like(x)
        self._pass(layer, x, ids, weights, out, False, routes, table, room)
        return out

    def add(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, sums: torch.Tensor, first: bool, routes: int | None = None, table: torch.Tensor | None = None, room: torch.Tensor | None = None) -> None:
        """One pass of several: into ``sums``, FP32 [rows, 5120]; the first writes them, the others add."""
        self._pass(layer, x, ids, weights, sums, not first, routes, table, room)

    def rounded(self, sums: torch.Tensor) -> torch.Tensor:
        """This card's FP16 part from the sums of all passes."""
        self._expect("sums", sums, torch.float32, (len(sums), HIDDEN), 16)
        out = torch.empty(sums.shape, dtype=torch.float16, device=sums.device)
        check(self.lib.round(self._stream(), sums.data_ptr(), out.data_ptr(), len(sums)), "rounding a prompt's sums")
        return out

    def _stream(self) -> int:
        return torch.cuda.current_stream(self.arena.device).cuda_stream

    def _expect(self, what: str, t: torch.Tensor, dtype: torch.dtype, shape: tuple[int, ...], align: int) -> None:
        if t.dtype != dtype or t.shape != shape or t.device != self.arena.device or not t.is_contiguous() or t.data_ptr() % align:
            raise ValueError(f"{what}: expected aligned contiguous {dtype} {shape} on {self.arena.device}, got {t.dtype} {tuple(t.shape)} on {t.device}")

    def _pass(self, layer: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor, more: bool, routes: int | None, table: torch.Tensor | None, room: torch.Tensor | None) -> None:
        rows, arena = len(x), self.arena
        if not 1 <= rows <= MOST_ROWS:
            raise ValueError(f"a pass has 1 to {MOST_ROWS} rows, got {rows}")
        routes = rows * TOP if routes is None else routes
        if not 1 <= routes <= rows * TOP:
            raise ValueError(f"{rows} rows have 1 to {rows * TOP} routes, got {routes}")
        table = arena.table[layer] if table is None else table
        self._expect("rows", x, torch.float16, (rows, HIDDEN), 16)
        self._expect("experts", ids, torch.int32, (rows, TOP), 4)
        self._expect("weights", weights, torch.float32, (rows, TOP), 4)
        self._expect("sum", out, out.dtype, (rows, HIDDEN), 16)
        self._expect("table", table, torch.int32, (len(table),), 4)
        if out.dtype not in (torch.float16, torch.float32) or len(table) < EXPERTS:
            raise ValueError(f"the sum is FP16 or FP32 and a table has {EXPERTS} places, got {out.dtype}, {len(table)}")
        side, need = self.lib.side(rows, routes), self.room_bytes(rows, routes)
        room = torch.empty(need, dtype=torch.uint8, device=arena.device) if room is None else room
        if room.dtype != torch.uint8 or room.device != arena.device or room.numel() < need or room.data_ptr() % 16:
            raise ValueError(f"{rows} rows with {routes} routes need {need} aligned bytes, got {room.numel()} {room.dtype}")
        at = room.data_ptr()
        code = self.lib.rows(
            self._stream(), arena.pointers, table.data_ptr(), arena.factors[layer].data_ptr(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(), rows, at, at + side, routes,
            out.data_ptr(), out.dtype == torch.float32, more,
        )  # fmt: skip
        check(code, f"{rows} rows of layer {layer}")
