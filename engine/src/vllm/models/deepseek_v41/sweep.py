# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP=<K>: on one stage whose experts lie in RAM, a long read takes up to K prompt chunks in one step, layer by layer.

Chunk after chunk a missing expert crosses PCIe once a chunk: at a quarter of the experts on the cards 250 of the 330 that a chunk of 4,092
rows asks for in a layer, 178 ms beside 28 ms of computing. Here the chunks of a step, its LANES, go through a layer one behind the other
before any of them sees the next layer, so an expert crosses once for all of them.

    PCIe     experts of layer l+1 ............................ | of layer l+2 ...
    cards    attention, router, experts of (l, lane 0) | (l, lane 1) | ... | (l+1, lane 0) ...

Exact. A lane is the layer loop that a chunk of its own runs (model._fused_parts), with the same rows in every call; before it goes on it finds
the rows, keys, windows, half pairs and hashes of the lane before it, as a chunk finds those of the chunk before. Its experts are all on the
card when its rows are computed, in one pass, so nothing depends on which of them were there before.

This file says which chunks go together. sweep_run.py runs them, experts/v41ram/sweep.py brings the experts.

A step's chunks are cut as ever; the last one may be shorter. It ends SKIPPED rows or more before the prompt's end, where every lane stops at
layer 20 (VLLM_V41_PREFILL_SKIP_ROWS), or at the prompt's end, and nowhere between: the chunks that run all forty layers run them together.
With VLLM_V41_LAST_ROWS each lane has the cut that its chunk would have (last_rows.py), so behind layer 20 a step runs a few hundred rows.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from itertools import islice
from typing import Final

from .last_rows import Cut

KNOB: Final = "VLLM_V41_RAM_SWEEP"
CHUNK: Final = 4092
MOST: Final = 8  # chunks that a step can have
SKIPPED: Final = 3072  # VLLM_V41_PREFILL_SKIP_ROWS
CUT: Final = 20  # the last layer of a chunk that ends so far before the prompt's end: of this one it runs the attention alone
LAYERS: Final = 40
LEAST: Final = 9  # rows of a last chunk: up to eight run as a round does, and go alone


def parse(text: str) -> int:
    """The most chunks of a step; 0: a chunk a step, as ever."""
    if text in ("", "0"):
        return 0
    if not text.isdecimal() or not 2 <= int(text) <= MOST:
        raise ValueError(f"{KNOB} is 0 or a number of chunks from 2 to {MOST}, got {text!r}")
    return int(text)


LANES: Final = parse(os.environ.get(KNOB, ""))
ON: Final = LANES > 0
STEP: Final = LANES * CHUNK  # the most rows of a step
# The most chunks of a step while other requests are there, for a chat that writes waits until it is over. In the middle of a read four chunks take 2.6 to
# 3.1 s, one takes 2.0 to 2.5, eight 4.8; four read 77 to 92 % as fast as eight (estimate: 40 and 25 % of the experts on the cards, the
# processor's part, a quiet machine).
BESIDE: Final = 4


def cut(rows: int) -> tuple[slice, ...]:
    """The chunks of a step of so many rows: whole ones, and what is left last."""
    return tuple(slice(first, min(first + CHUNK, rows)) for first in range(0, rows, CHUNK))


def joined(start: int, left: int, chunks: Iterable[int]) -> int:
    """How many rows a read at ``start`` with ``left`` rows to go takes in one step, if its next chunks have so many rows each: LANES chunks or
    fewer, all whole but the last; 0 where the next one goes alone. Any ``start`` will do: a lane begins as a chunk of its own begins."""
    taken: list[int] = []
    for chunk in islice(chunks, LANES):
        if not LEAST <= chunk <= CHUNK:
            break
        taken.append(chunk)
        if chunk < CHUNK:
            break
    if taken and left - SKIPPED < sum(taken) < left:
        taken.pop()  # it runs to layer 39 together with the last one
    return sum(taken) if len(taken) > 1 else 0


@dataclass(frozen=True, slots=True)
class Step:
    """Several chunks of one request's prompt."""

    slot: int
    start: int
    prompt: int
    rows: int
    cuts: tuple[Cut | None, ...]  # VLLM_V41_LAST_ROWS, chunk by chunk; None where every layer runs every row

    def __post_init__(self) -> None:
        behind = self.prompt - self.start - self.rows
        if self.start < 0 or not CHUNK + LEAST <= self.rows <= STEP or self.rows % CHUNK in range(1, LEAST) or behind < 0 or 0 < behind < SKIPPED:
            raise ValueError(f"{KNOB}: {self.rows} rows from {self.start} of a prompt of {self.prompt}")
        if len(self.cuts) != len(self.chunks) or any(c is not None and c.rows != n for n, c in zip(self.widths, self.cuts)):
            raise ValueError(f"{KNOB}: the cuts {self.cuts} are not those of the chunks of {self.rows} rows")

    @property
    def chunks(self) -> tuple[slice, ...]:
        return cut(self.rows)

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(chunk.stop - chunk.start for chunk in self.chunks)

    def end(self, lane: int) -> int:
        return self.start + self.chunks[lane].stop

    def skips(self, lane: int) -> bool:
        """Whether a lane stops at layer CUT."""
        cut = self.cuts[lane]
        return self.end(lane) <= self.prompt - SKIPPED or cut is not None and cut.skips

    def cut(self, lane: int) -> Cut | None:
        """What a lane that does not stop there runs of its rows."""
        return None if self.skips(lane) else self.cuts[lane]

    def experts(self, layer: int) -> tuple[int, ...]:
        """The rows that go through the experts of a layer, lane by lane: the last lanes', and none of a lane that has ended."""
        return tuple(n for n in map(partial(self._runs, layer), range(len(self.chunks))) if n)

    def _runs(self, layer: int, lane: int) -> int:
        if layer < CUT:
            return self.widths[lane]
        if self.skips(lane):
            return 0
        cut = self.cuts[lane]
        return self.widths[lane] if cut is None else cut.of(layer)


def most_rows(budget: int) -> int:
    """The most rows one step may have where a chunk has at most ``budget``: what buffers are sized for."""
    return max(budget, STEP)


def is_step(rows: int) -> bool:
    """Whether a forward of so many rows of one request is such a step. A chunk alone has CHUNK rows at most, a trial run of the whole budget 4 more."""
    return ON and rows >= CHUNK + LEAST
