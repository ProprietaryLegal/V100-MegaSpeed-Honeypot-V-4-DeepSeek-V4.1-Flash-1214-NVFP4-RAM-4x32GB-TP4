# SPDX-License-Identifier: Apache-2.0
"""Which expert lies in which place of the pool, on the host, while a prompt is read.

The table on the card follows this one. Between two layers of a prompt every place is in one of two states:
  held   it holds the expert that ``place`` names, and launches may read it;
  free   nobody will ask for what it holds. It may be overwritten behind its ``behind``, the event of the last launch that read it.
``take`` makes free places the caller's; ``settle`` ends a layer: of what the layer held and what came for it, the experts of least use
make the free places again, as many as were taken. So the number of free places is the same before every layer, and a layer keeps
as many experts as it had.

``absent`` is the table's word for an expert that is not on the cards. It may be larger than the number of places in here: the
pool's last places hold the prompt's own buffers for the length of a step (zone.py).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .layout import EXPERTS, LAYERS



@dataclass(frozen=True, slots=True)
class Mark:
    """A launch on the stream that computes, by its number: a later one is behind every earlier one. ``event`` is None on the CPU."""

    number: int
    event: object | None = None


NOBODY = Mark(0)


@dataclass(frozen=True, slots=True)
class Free:
    place: int
    behind: Mark


class Books:
    def __init__(self, place: NDArray[np.int32], absent: int, places: int, free: Iterable[int]) -> None:
        """``place``: [40, 384], each expert's place, or ``absent``. ``free``: those of the ``places`` that hold nobody."""
        if place.shape != (LAYERS, EXPERTS) or place.dtype != np.int32:
            raise ValueError(f"the table of places is int32 [{LAYERS}, {EXPERTS}], not {place.dtype} {place.shape}")
        if not 0 < places <= absent:
            raise ValueError(f"{places} places, and {absent} means that an expert has none")
        self.place, self.absent, self.places = place.copy(), absent, places
        self.free = deque(Free(p, NOBODY) for p in free)
        self.check()

    @classmethod
    def lent(cls, place: NDArray[np.int32], absent: int, places: int, spare: int, worth: NDArray[np.float64]) -> Books:
        """The pool as a prompt step gets it. The experts at ``places`` and behind leave, for the step's buffers lie there; then those
        of least worth in the whole model, until ``spare`` places are free."""
        flat = place.copy().ravel()
        flat[flat >= places] = absent
        held = np.flatnonzero(flat != absent)
        free = np.ones(places, np.bool_)
        free[flat[held]] = False
        more = spare - int(free.sum())
        if more > len(held):
            raise ValueError(f"{spare} free places wanted in a pool of {places}")
        if more > 0:
            leaving = held[np.argsort(worth.ravel()[held], kind="stable")][:more]
            free[flat[leaving]] = True
            flat[leaving] = absent
        return cls(flat.reshape(place.shape), absent, places, np.flatnonzero(free).tolist())

    def check(self) -> None:
        """Every place is held once or free once."""
        held = self.place[self.place != self.absent]
        every = np.concatenate((held, np.fromiter((f.place for f in self.free), np.int32, len(self.free))))
        if len(every) != self.places or not np.array_equal(np.sort(every), np.arange(self.places)):
            raise ValueError(f"{len(held)} held and {len(self.free)} free places do not make a pool of {self.places}")

    def missing(self, layer: int) -> NDArray[np.bool_]:
        return self.place[layer] == self.absent

    def take(self, n: int) -> tuple[list[int], Mark]:
        """``n`` places, those free for the longest time first, and the launch behind which all of them may be overwritten."""
        if not 0 <= n <= len(self.free):
            raise ValueError(f"{n} places wanted, {len(self.free)} are free")
        taken = [self.free.popleft() for _ in range(n)]
        return [f.place for f in taken], max((f.behind for f in taken), key=lambda m: m.number, default=NOBODY)

    def settle(self, layer: int, came: Mapping[int, int], worth: NDArray[np.float64], behind: Mark) -> None:
        """``came``: expert -> place, of this layer's that were brought. ``worth``: of each of its experts from now on. ``behind``:
        the last launch that reads any of them for this step."""
        row = self.place[layer]
        if any(row[e] != self.absent for e in came):
            raise ValueError(f"layer {layer}: an expert came that was there")
        for e, p in came.items():
            row[e] = p
        here = np.flatnonzero(row != self.absent)
        leaving = here[np.argsort(worth[here], kind="stable")][: len(came)]  # equal ones: the smaller number leaves
        for e in leaving.tolist():
            self.free.append(Free(int(row[e]), behind))
        row[leaving] = self.absent
