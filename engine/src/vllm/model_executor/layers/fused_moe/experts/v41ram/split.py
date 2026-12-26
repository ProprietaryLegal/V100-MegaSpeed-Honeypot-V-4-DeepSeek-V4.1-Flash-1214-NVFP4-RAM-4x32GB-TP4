# SPDX-License-Identifier: Apache-2.0
"""Who carries the experts of a prompt step that are not on the cards.

An expert with many rows is worth its way over PCIe, one with few is computed where it lies. Ranked by their rows, the first k come
to the cards and the processor takes the rest; k is where both end together. Every worker works this out from the same routes and the
same times, so all four find the same split. Nobody measures a machine for this: each layer goes by what the ones before it took.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .layout import EXPERTS

MOST_ROWS = 60  # of one expert that the processor computes in one pass over its weights (lane.h)
MOST_ROUTES = 4096  # of one list (turnbox.h)

# How long an expert takes the processor by its rows, 1 to MOST_ROWS, one row being 1.0: up to four wait for the RAM, more for the arithmetic.
# MEASURED on a Threadripper PRO 3945WX with DDR4-2933, 16 threads on eight cores (tests/models/test_v41_ram_prompt.py has the figures).
_ROWS = np.arange(1, MOST_ROWS + 1)
BY_ROWS = np.maximum(0.9 + 0.1 * _ROWS, 0.285 * _ROWS)


@dataclass(frozen=True, slots=True)
class Pace:
    """How fast the two ways are, in milliseconds, as the layers before showed it. The four workers divide by the same figures."""

    record: float  # one expert over PCIe, a quarter to each card at once
    expert: float  # one expert with one row on the processor, in a queue of them
    start: float  # until the processor has the rows

    def __post_init__(self) -> None:
        if not (self.record > 0 and self.expert > 0 and self.start >= 0):
            raise ValueError(f"times that cannot be: {self}")


@dataclass(frozen=True, slots=True)
class Split:
    bus: tuple[int, ...]  # experts that come to the cards, those with the most rows first
    processor: tuple[int, ...]  # experts that it computes, the same order
    ms: float  # until both are through, at this pace


def ranked(rows: NDArray[np.int64], missing: NDArray[np.bool_]) -> NDArray[np.int64]:
    """The experts that rows want and the cards do not hold: most rows first, equal ones by their number."""
    if rows.shape != (EXPERTS,) or missing.shape != (EXPERTS,):
        raise ValueError(f"a layer has {EXPERTS} experts, not {rows.shape} and {missing.shape}")
    wanted = np.flatnonzero(missing & (rows > 0))
    return wanted[np.argsort(-rows[wanted], kind="stable")]


def split(rows: NDArray[np.int64], missing: NDArray[np.bool_], pace: Pace | None) -> Split:
    """``rows``: how many of the step's rows want each expert. ``pace`` None: no processor, everything comes over PCIe."""
    order = ranked(rows, missing)
    n = len(order)
    if pace is None or n == 0:
        return Split(tuple(order.tolist()), (), 0.0)
    wanted = rows[order]
    # What it may take: a tail of the ranking in which every expert has at most MOST_ROWS rows, together at most MOST_ROUTES.
    behind = np.append(np.cumsum(wanted[::-1])[::-1], 0)  # routes of experts k, k + 1, ...
    may = (behind <= MOST_ROUTES) & (np.append(wanted, 0) <= MOST_ROWS)
    each = pace.expert * BY_ROWS[np.minimum(wanted, MOST_ROWS) - 1]
    computed = np.append(np.cumsum(each[::-1])[::-1], 0.0)
    computed[:-1] += pace.start
    carried = pace.record * np.arange(n + 1)
    both = np.where(may, np.maximum(computed, carried), np.inf)  # k = n always may
    k = int(np.argmin(both))
    return Split(tuple(order[:k].tolist()), tuple(order[k:].tolist()), float(both[k]))
