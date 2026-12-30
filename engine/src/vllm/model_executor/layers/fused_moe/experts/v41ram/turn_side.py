# SPDX-License-Identifier: Apache-2.0
"""One worker's side of the box in which the processor computes a prompt's experts with few rows (csrc/v41ram/turnbox.h).

The host writes the list and nothing else. The rows, the sums and the words that tell of them travel on a stream of their own; the stream
that computes adds the sums when they are here. So the host is free to launch the next layer while the processor works. A step of up to ALL_ROWS rows sends all of them as soon as the router is through, before anybody knows the routes;
of a longer one, or of several chunks that share one list, only the asked rows go, gathered on the card when the list is known.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.model_executor.kernels.v41_wait import WAIT_SECONDS

from .books import Mark
from .layout import CARDS, EXPERTS, HIDDEN, TOP
from .prompt import Routes
from .split import BY_ROWS, Pace
from .split import MOST_ROUTES as ROUTES

QUARTER = HIDDEN // CARDS
ROWS = 4096  # that the box holds
ALL_ROWS = 1024  # of a step that sends all of them: 2.6 MB a card
_MAPPED = 3  # cudaHostRegisterPortable | cudaHostRegisterMapped
_TO_CARD, _TO_HOST = 1, 2
_AT_LEAST = 0  # CU_STREAM_WAIT_VALUE_GEQ

LIST = np.dtype(
    [("layer", "<u4"), ("copy", "<u4"), ("rows", "<u4"), ("experts", "<u4"), ("routes", "<u4"), ("expert", "<u2", EXPERTS), ("first", "<u2", EXPERTS + 1),
     ("row", "<u2", ROUTES), ("weight", "<f4", ROUTES)], align=True,
)  # fmt: skip
HEAD = LIST.fields["row"][1]  # type: ignore[index]
_PAGE = 4096
LISTED, HERE, DONE, TOOK, BUS = 0, 256, 512, 576, 640  # words, 64 bytes apart
MOST_AHEAD = 16  # experts of the next layer that come before its routes are known
BEFORE = Pace(record=0.7, expert=0.4, start=1.0)  # until a turn has shown this machine's
ROWS_AT = _PAGE + -(-LIST.itemsize // _PAGE) * _PAGE
SUMS_AT = ROWS_AT + CARDS * ROWS * QUARTER * 2
SIZE = SUMS_AT + CARDS * ROWS * QUARTER * 2


def the_list(layer: int, copy: int, experts: Sequence[int], routes: Routes, gathered: bool = False) -> tuple[NDArray[np.void], NDArray[np.int64]]:
    """TurnList for the routes to ``experts``, and the different rows they come from, in order: the sums come back for these. ``gathered``: the
    box gets these rows alone, one behind the other, else all rows of the step."""
    place = np.full(EXPERTS, -1, np.int64)
    place[list(experts)] = np.arange(len(experts))
    of = place[routes.experts.ravel()]
    at = np.flatnonzero(of >= 0)
    at = at[np.argsort(of[at], kind="stable")]
    if not 0 < len(at) <= ROUTES or (not gathered and len(routes.experts) > ROWS):
        raise ValueError(f"layer {layer}: {len(at)} routes of {len(routes.experts)} rows for one list")
    rows = at // TOP
    asked = np.unique(rows)
    out = np.zeros((), LIST)
    out["layer"], out["copy"], out["rows"], out["experts"], out["routes"] = layer, copy, len(asked), len(experts), len(at)
    out["expert"][: len(experts)] = experts
    out["first"][: len(experts) + 1] = np.append(0, np.cumsum(np.bincount(of[at], minlength=len(experts))))
    out["row"][: len(at)] = np.searchsorted(asked, rows) if gathered else rows
    out["weight"][: len(at)] = routes.weights.ravel()[at]
    return out, asked


def digest(of: NDArray[np.void]) -> int:
    n = int(of["routes"])
    return zlib.crc32(of["weight"][:n].tobytes(), zlib.crc32(of["row"][:n].tobytes(), zlib.crc32(of.tobytes()[:HEAD])))


def by_chunk(rows: NDArray[np.int64], lengths: Sequence[int]) -> tuple[NDArray[np.int64], tuple[int, ...]]:
    """Ordered rows of chunks that are counted through: every row's number in its own chunk, and where each chunk's begin (and the last ones end)."""
    begins = np.append(0, np.cumsum(lengths))
    if len(rows) and not 0 <= rows[0] <= rows[-1] < begins[-1]:
        raise ValueError(f"rows {rows[0]} to {rows[-1]} of chunks of {list(lengths)}")
    first = np.searchsorted(rows, begins)
    return rows - np.repeat(begins[:-1], np.diff(first)), tuple(first.tolist())


def pieces(chunks: Sequence[torch.Tensor], first: Sequence[int]) -> list[tuple[torch.Tensor, int, int]]:
    """Every chunk that has asked rows, with where they begin and end among all of them (``first``: by_chunk)."""
    return [(chunk, i, j) for chunk, (i, j) in zip(chunks, pairwise(first), strict=True) if i < j]


@dataclass(frozen=True, slots=True)
class Asked:
    turn: int
    layer: int
    rows: NDArray[np.int64]  # of all chunks, each by its number in its own
    first: tuple[int, ...]  # by_chunk


@dataclass(frozen=True, slots=True)
class Fetched:
    turn: int
    layer: int
    here: torch.cuda.Event  # behind the sums' way to the card


class TurnBox:
    """The file the program has made, as this process sees it."""

    def __init__(self, path: Path) -> None:
        with path.open("r+b") as f:
            if (found := os.fstat(f.fileno()).st_size) != SIZE:
                raise ValueError(f"{path} has {found} bytes, not {SIZE}")
            self._map = mmap.mmap(f.fileno(), SIZE)
        self.path, self.bytes = path, np.frombuffer(self._map, np.uint8)
        self.listed = [ctypes.c_uint64.from_buffer(self._map, LISTED + 64 * c) for c in range(CARDS)]
        self.list = np.ndarray((), LIST, self._map, _PAGE)
        bus = np.ndarray((2, 16), np.float32, self._map, BUS)
        self.bus, self.between = bus[:, :CARDS], bus[:, CARDS : 2 * CARDS]

    def word(self, at: int) -> int:
        return int(self.bytes[at : at + 4].view(np.uint32)[0])

    def tell(self, worker: int, turn: int, made: NDArray[np.void], bus_ms: float, between_ms: float = 0.0) -> None:
        """One worker's list. The first one writes it for all; every other one says what it would have written. ``bus_ms``: a record's way
        over PCIe to this worker's card lately, 0 if none has come. ``between_ms``: from the last sums' arrival there to this layer's rows."""
        self.bus[turn % 2, worker], self.between[turn % 2, worker] = bus_ms, between_ms
        if worker == 0:
            self.list[...] = made
        self.listed[worker].value = turn << 32 | digest(made)


class TurnSide:
    """prompt.Processor."""

    def __init__(
        self, box: TurnBox, card: int, device: torch.device, bus_ms: Callable[[], float], check: Callable[[], object], patience: float = WAIT_SECONDS,
    ) -> None:
        """``bus_ms``: Stream.pace. ``check``: raises when the program or a card has written down a fault. ``patience``: seconds until a
        step's last answer must be there."""
        if not 0 <= card < CARDS or device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"card {card} of {CARDS} on {device}")
        self.box, self.card, self.device, self.bus_ms, self.check, self.patience = box, card, device, bus_ms, check, patience
        self._pace, self._units = BEFORE, 0.0  # units: of the last list, the times of its experts at 1.0 for one with one row
        self._awaited = BEFORE.start  # how long the last turn waited for the rows
        self._each, self._gap = 0.0, 0.0  # ms a row between two layers' experts: as the last turn told it, and the shorter of the last two
        self._step = 0  # rows of the layer that asked last
        self._fetched: Fetched | None = None  # of the last turn; None: the last layer listed nothing
        self.talk = torch.cuda.Stream(device)
        runtime, driver = CudaRTLibrary().lib, ctypes.CDLL("libcuda.so.1")
        self.host, seen = box.bytes.ctypes.data, ctypes.c_void_p()
        _check(runtime.cudaHostRegister(ctypes.c_void_p(self.host), ctypes.c_size_t(SIZE), _MAPPED), f"registering {box.path}")
        _check(runtime.cudaHostGetDevicePointer(ctypes.byref(seen), ctypes.c_void_p(self.host), 0), f"mapping {box.path}")
        if seen.value is None:
            raise RuntimeError(f"the card has no address for {box.path}")
        self.words: int = seen.value  # the same bytes as the card's streams see them
        p, n = ctypes.c_void_p, ctypes.c_size_t
        self._copy, self._copy2d = runtime.cudaMemcpyAsync, runtime.cudaMemcpy2DAsync
        self._copy.argtypes = [p, p, n, ctypes.c_int, p]
        self._copy2d.argtypes = [p, n, p, n, n, n, ctypes.c_int, p]
        self._wait, self._write = driver.cuStreamWaitValue32_v2, driver.cuStreamWriteValue32_v2
        for call in (self._wait, self._write):
            call.argtypes = [p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint]
        self.copies = box.word(HERE + 64 * card)  # this card's so far
        self.turn = box.listed[card].value >> 32
        # Asked rows on their way out, then their sums on the way in, on one stream: the next rows are ready behind the launch that reads these sums.
        self._moved = torch.empty((ROWS, QUARTER), dtype=torch.float16, device=device)
        self._rows, self._sent = (torch.empty(ROWS, dtype=torch.int64, device=device) for _ in range(2))
        self._ready: torch.cuda.Event | None = None  # behind the rows of the layer that asks next
        self._waiting = False  # they wait for the list; else all of them are on their way

    def pace(self) -> Pace:
        """Half of what it was, half of what the last turn showed. That turn's sums went into the rows of the layer that asks now: so it is
        answered, and all four workers read the same figures (turnbox.h). Of the last two waits for the rows the shorter counts: a worker that
        lost its processor once says nothing about the next layer, and it would leave the program too few experts for many of them."""
        if self._units:
            rows, sums = (self.box.word(TOOK + 4 * i) / 1e3 for i in range(2))
            bus, was = float(self.box.bus[self.turn % 2].max()), self._pace
            self._pace = Pace((was.record + (bus or was.record)) / 2, (was.expert + max(sums, 1e-3) / self._units) / 2, (was.start + min(rows, self._awaited)) / 2)
            self._awaited = rows
            self._units = 0.0
            # So long PCIe has nothing that anybody waits for. Kept by the row, for a long read may follow a short question. Of the last two the shorter counts,
            # for the same reason.
            if (between := float(self.box.between[self.turn % 2].min())) > 0:
                each = between / self._step
                self._gap, self._each = min(each, self._each), each
        else:  # Nothing was listed, and only a list teaches. Times so slow that the processor gets nothing would stay for good: they go half way back.
            was = self._pace
            self._pace = Pace(was.record, *(min(ms, (ms + first) / 2) for ms, first in ((was.expert, BEFORE.expert), (was.start, BEFORE.start))))
        return self._pace

    def ahead(self) -> int:
        return int(self._gap * self._step / self._pace.record)

    def begin(self, *chunks: torch.Tensor) -> None:
        """The rows of a step, or of all chunks that share one list, are ready behind what is launched so far. The caller keeps them until what it
        launches comes behind ``add``, or behind an ``ask`` for nothing: then the stream that sends them has read them. Told of that stream,
        torch would give their memory back only when no loan of the pool is open: 343 MiB for a prompt of 900 rows, in a room of 264."""
        for x in chunks:
            if x.dtype != torch.float16 or x.shape != (len(x), HIDDEN) or not x.is_contiguous() or not 1 <= len(x) <= ROWS:
                raise ValueError(f"rows for the processor are float16 [1 to {ROWS}, {HIDDEN}] in one piece, not {x.dtype} {tuple(x.shape)}")
        ready = torch.cuda.Event(enable_timing=True)
        ready.record()
        self._ready, self._waiting = ready, True
        if len(chunks) == 1 and len(chunks[0]) <= ALL_ROWS:
            self.talk.wait_event(ready)
            self._send(chunks[0].data_ptr() + self.card * 2 * QUARTER, 2 * HIDDEN, len(chunks[0]))
            self._waiting = False

    def _send(self, rows: int, apart: int, n: int) -> None:
        """This card's quarter of the columns of ``n`` rows, which begin ``apart`` bytes from each other."""
        self.copies += 1
        wide, stream = 2 * QUARTER, self.talk.cuda_stream
        _check(self._copy2d(self.host + ROWS_AT + self.card * ROWS * wide, wide, rows, apart, wide, n, _TO_HOST, stream), "sending the rows")
        # The driver puts a fence before this write: whoever sees it sees the rows.
        _check(self._write(stream, self.words + HERE + 64 * self.card, self.copies, 0), "telling of the rows")

    def _gather(self, ready: torch.cuda.Event, rows: NDArray[np.int64], first: Sequence[int], chunks: Sequence[torch.Tensor]) -> None:
        self.talk.wait_event(ready)
        _check(self._copy(self._sent.data_ptr(), rows.ctypes.data, 8 * len(rows), _TO_CARD, self.talk.cuda_stream), "the numbers of the asked rows")
        with torch.cuda.stream(self.talk):
            for x, i, j in pieces(chunks, first):
                torch.index_select(x.narrow(1, self.card * QUARTER, QUARTER), 0, self._sent[i:j], out=self._moved[i:j])
        self._send(self._moved.data_ptr(), 2 * QUARTER, len(rows))

    def ask(self, layer: int, experts: Sequence[int], routes: Routes, *chunks: torch.Tensor) -> Asked | None:
        """``routes``: those of all chunks, one behind the other. None: there are no ``experts`` to ask for."""
        self._step = sum(len(x) for x in chunks)
        if not experts:
            if not self._waiting:  # the rows went all the same
                torch.cuda.current_stream(self.device).wait_stream(self.talk)
            self._fetched = None
            return None
        made, rows = the_list(layer, self.copies + self._waiting, experts, routes, self._waiting)
        rows, first = by_chunk(rows, [len(x) for x in chunks])
        if self._waiting:
            self._gather(self._ready, rows, first, chunks)
        self.turn += 1
        self._units = float(BY_ROWS[np.diff(made["first"][: len(experts) + 1].astype(np.int64)) - 1].sum())
        self.box.tell(self.card, self.turn, made, self.bus_ms(), self._since_the_last(layer))
        return Asked(self.turn, layer, rows, first)

    def fetch(self, asked: Asked) -> None:
        """The sums' way is queued, once a turn and behind the layer's own records. Copies to a card go one behind the other, and nobody has measured whether
        one that still waits for the program lets later ones pass: before the records it could make the layer wait for the processor AND for PCIe."""
        if asked.turn != self.turn or (self._fetched is not None and self._fetched.turn == asked.turn):
            raise RuntimeError(f"layer {asked.layer}: the sums of turn {asked.turn} are fetched twice or late, the last turn is {self.turn}")
        self._fetched = Fetched(asked.turn, asked.layer, self._fetch(len(asked.rows)))

    def _since_the_last(self, layer: int) -> float:
        """Milliseconds from the last layer's sums to this layer's rows, on the card; 0, not measured, where no layer of this step asked just before."""
        if self._fetched is None or self._fetched.layer != layer - 1 or self._ready is None or not self._ready.query():
            return 0.0
        return self._fetched.here.elapsed_time(self._ready)

    def _fetch(self, n: int) -> torch.cuda.Event:
        """The sums set out as soon as the program has them, whatever the card computes then."""
        stream = self.talk.cuda_stream
        _check(self._wait(stream, self.words + DONE, self.turn, _AT_LEAST), "waiting for the sums")
        source = self.host + SUMS_AT + self.card * ROWS * 2 * QUARTER
        _check(self._copy(self._moved.data_ptr(), source, 2 * QUARTER * n, _TO_CARD, stream), "fetching the sums")
        here = torch.cuda.Event(enable_timing=True)
        here.record(self.talk)
        return here

    def here(self, asked: Asked) -> Mark:
        return Mark(asked.turn, self._way_of(asked))

    def _way_of(self, asked: Asked) -> torch.cuda.Event:
        if self._fetched is None or self._fetched.turn != asked.turn:
            raise RuntimeError(f"layer {asked.layer}: nobody has fetched the sums of turn {asked.turn}")
        return self._fetched.here

    def add(self, asked: Asked, *outs: torch.Tensor) -> None:
        """``outs``: this card's FP32 part of the sums of every chunk. Its columns of the processor's part are added when they are there."""
        n, stream = len(asked.rows), torch.cuda.current_stream(self.device)
        _check(self._copy(self._rows.data_ptr(), asked.rows.ctypes.data, 8 * n, _TO_CARD, stream.cuda_stream), "the numbers of the rows")  # so few bytes go along at once
        stream.wait_event(self._way_of(asked))
        for out, i, j in pieces(outs, asked.first):
            out.narrow(1, self.card * QUARTER, QUARTER).index_add_(0, self._rows[i:j], self._moved[i:j].float())

    def close(self) -> None:
        """The card's stream waits for the last answer without an end; the host has one."""
        end = time.monotonic() + self.patience
        while self.box.word(DONE) < self.turn:
            self.check()
            if time.monotonic() > end:
                raise RuntimeError(f"the processor did not answer turn {self.turn} in {self.patience} s")


def _check(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"a turn of the processor: {what} failed with CUDA {status}")
