# SPDX-License-Identifier: Apache-2.0
"""Experts that are not on the cards come over PCIe into places of the pool while the cards compute something else.

One stream of its own carries the copies. Two events a load order it against the work of the cards, and the host waits for neither:
``behind`` the last launch that reads what lies in the places now, and what ``bring`` returns, behind which the new records may be
read. A record lies in the store in the order the kernels read (mailbox.h), so a copy is all it takes; neighbours that go to
neighbouring places go in one copy.
"""

from __future__ import annotations

import ctypes
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol

import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

from .layout import RECORD
from .store import PINNED

TO_CARD = 1  # cudaMemcpyHostToDevice


@dataclass(frozen=True, slots=True, order=True)
class Copy:
    """One expert's quarter for this card: from its record in RAM to a place on the card."""

    layer: int
    expert: int
    place: int


class Records(Protocol):
    """The store as one card sees it: registered host memory, a layer's experts side by side."""

    def address(self, layer: int, expert: int) -> int: ...


class Places(Protocol):
    """The pool on the card."""

    count: int

    def address(self, place: int) -> int: ...


@dataclass(frozen=True, slots=True)
class Run:
    """Neighbouring experts of a layer that go to neighbouring places."""

    first: Copy
    records: int


def runs(copies: Iterable[Copy], most: int) -> Iterator[Run]:
    """The copies as few pieces, none longer than ``most`` records: a card that waits for one record does not wait for a gigabyte. None crosses
    from one registered piece of the store into the next."""
    if most < 1:
        raise ValueError(f"a piece holds at least one record, not {most}")
    first: Copy | None = None
    count = 0
    for c in copies:
        if first is not None and count < most and c == Copy(first.layer, first.expert + count, first.place + count) and c.expert % PINNED:
            count += 1
            continue
        if first is not None:
            yield Run(first, count)
        first, count = c, 1
    if first is not None:
        yield Run(first, count)


class Stream:
    """One a card."""

    PIECE = 8  # records in one copy: 5.7 ms

    def __init__(self, records: Records, places: Places, device: torch.device) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"the stream of experts needs the current card, got {device}")
        self.records, self.places, self.device = records, places, device
        self.side = torch.cuda.Stream(device)
        self.copy = CudaRTLibrary().lib.cudaMemcpyAsync
        self.copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        self.copy.restype = ctypes.c_int
        self.brought = 0  # records since the start
        self._under_way: deque[tuple[torch.cuda.Event, torch.cuda.Event, int]] = deque()
        self._pace = 0.0

    def bring(self, copies: list[Copy], behind: torch.cuda.Event | None) -> torch.cuda.Event:
        """``behind``: after the last launch that reads what these places hold now (None: nobody does). Returns the event behind
        which every one of the records may be read."""
        if len({c.place for c in copies}) != len(copies):
            raise ValueError("two records for one place")
        if any(not 0 <= c.place < self.places.count for c in copies):
            raise ValueError(f"a place outside the pool of {self.places.count}")
        if behind is not None:
            self.side.wait_event(behind)
        self.pace()  # the ones that have landed are looked at, so that they do not pile up
        begun = torch.cuda.Event(enable_timing=True)
        begun.record(self.side)
        for run in runs(copies, self.PIECE):
            c = run.first
            status = self.copy(
                self.places.address(c.place), self.records.address(c.layer, c.expert), run.records * RECORD, TO_CARD, self.side.cuda_stream
            )
            if status:
                raise RuntimeError(f"layer {c.layer}, experts {c.expert} to {c.expert + run.records - 1}: the copy was refused with status {status}")
        landed = torch.cuda.Event(enable_timing=True)
        landed.record(self.side)
        self.brought += len(copies)
        if copies:
            self._under_way.append((begun, landed, len(copies)))
        return landed

    def pace(self) -> float:
        """Milliseconds a record of the last copies that have landed; 0: none has yet."""
        while self._under_way and self._under_way[0][1].query():
            begun, landed, records = self._under_way.popleft()
            self._pace = begun.elapsed_time(landed) / records
        return self._pace

    def hold(self, behind: torch.cuda.Event) -> None:
        """What is brought from now on goes behind it. The driver lets the copies of all streams to a card through one behind the other: records that
        nobody waits for yet would stand before whatever is wanted sooner."""
        self.side.wait_event(behind)
