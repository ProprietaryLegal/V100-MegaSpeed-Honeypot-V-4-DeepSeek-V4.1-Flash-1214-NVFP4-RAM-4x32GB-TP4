# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_KEEPER=1: the experts on the cards follow the chat. A worker's end of it (csrc/v41ram/mover.cpp; the protocol: moves.h).

The keeper, a thread of the program v41ram, decides which expert lies in which place; a thread of the library, in every worker, copies the records
beside the rounds; ``begin`` brings the card's table up to the number of moves that the four workers have settled for the step. No round waits for a move.

A prompt borrows the pool, and so does a chat that takes pages from its end or gives them back (lease.py says when). The borrower gets the table of its
step and what the keeper thinks every expert is worth, the same on all four cards, and gives both back, with the number of places there are now.

With ``Pause`` the copies go in pieces and stand still while a round's layer waits for the program: the link then belongs to what the card reads itself
of the experts that the layer misses (round.Share), and the RAM to the program.
"""

from __future__ import annotations

import ctypes
import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.model_executor.kernels.v41_wait import WAIT_SECONDS

from .arena import Arena
from .layout import CARDS, EXPERTS, LAYERS, RECORD
from .prompt import Loan
from .store import Store

if TYPE_CHECKING:
    from .round import Box

PATIENCE = float(WAIT_SECONDS)
SPARE = 24  # places: rule.h, Pace.spare
_CALLS = ("cudaMemcpyAsync", "cudaEventCreateWithFlags", "cudaEventRecord", "cudaEventQuery", "cudaEventDestroy", "cudaStreamWaitEvent", "cudaSetDevice")


class _Cuda(ctypes.Structure):
    """MoverCuda of mover.cpp: the calls of the runtime that torch has loaded."""

    _fields_ = [(name, ctypes.c_void_p) for name in _CALLS]


class _Place(ctypes.Structure):
    """MoverPlace of mover.cpp."""

    _fields_ = [
        ("moves", ctypes.c_char_p),
        ("card", ctypes.c_int),
        ("device", ctypes.c_int),
        ("places", ctypes.c_int),
        ("absent", ctypes.c_int),
        ("token", ctypes.c_uint64),
        ("pool", ctypes.c_void_p),
        ("store", ctypes.c_void_p),
        ("table", ctypes.c_void_p),
        ("images", ctypes.c_void_p),
        ("copies", ctypes.c_void_p),
        ("patience", ctypes.c_double),
        ("box", ctypes.c_void_p),
        ("piece", ctypes.c_size_t),
        ("pieces", ctypes.c_int),
        ("grace", ctypes.c_double),
    ]


class Pause(NamedTuple):
    """No copy begins while an ask of ``box`` is open."""

    box: Box
    piece: int  # bytes that go at once
    pieces: int = 2  # of them under way at once, so that the link does not wait for the thread
    grace: float = 0  # microseconds of an ask in which one may still begin


class Mover:
    """One a worker, on an empty pool of ``places`` places. ``token``: the same for the four workers of a server and never used before. Making
    it waits for the other three. ``pause``: None: whole records, at any time."""

    spare = SPARE

    def __init__(self, folder: Path, arena: Arena, places: int, records: Store, token: int, library: Path | None = None, *, pause: Pause | None = None) -> None:
        path = (library or Path(__file__).with_name("v41ram_mover.so")).resolve()  # a bare name would be looked for elsewhere
        if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
            raise RuntimeError(f"digest mismatch at {path}")
        p = ctypes.c_void_p
        self._lib = ctypes.CDLL(str(path))
        self._lib.v41ram_mover_wrong.restype = ctypes.c_char_p
        self._lib.v41ram_mover_image_bytes.restype = ctypes.c_size_t
        for name, arguments in (("open", [p, p, p]), ("begin", [p, p]), ("ask", [p, p, p, p]), ("give_back", [p, p, p, ctypes.c_int, p]), ("tell", [p, p]), ("close", [p])):
            getattr(self._lib, f"v41ram_mover_{name}").argtypes = arguments
        self.arena, self.places, self.records, self._pause = arena, places, records, pause  # it reads the box as long as it lives
        runtime = CudaRTLibrary().lib
        self._cuda = _Cuda(*(ctypes.cast(getattr(runtime, name), p).value for name in _CALLS))
        self._images = torch.empty(self._lib.v41ram_mover_image_bytes(), dtype=torch.uint8, pin_memory=True)
        self._copies = torch.cuda.Stream(arena.device)
        # The library counts from the first card's first record of the store (record_at of mailbox.h).
        store = records.address(records.layers[0], 0) - RECORD * EXPERTS * (records.card + CARDS * records.layers[0])
        self._place = _Place(
            str(folder / "moves").encode(), records.card, arena.device.index, places, arena.count, token, arena.base, store,
            arena.table.data_ptr(), self._images.data_ptr(), self._copies.cuda_stream, PATIENCE,
            None if pause is None else pause.box.bytes.data_ptr(), *((0, 1, 0.0) if pause is None else pause[1:]),
        )  # fmt: skip
        self._mover: ctypes.c_void_p | None = None
        mover = p()
        self._call("open", ctypes.byref(self._place), ctypes.byref(self._cuda), ctypes.byref(mover))
        self._mover = mover

    def _call(self, name: str, *arguments: object) -> None:
        if getattr(self._lib, f"v41ram_mover_{name}")(*arguments):
            raise RuntimeError(self._lib.v41ram_mover_wrong().decode())

    def _compute(self) -> int:
        return torch.cuda.current_stream(self.arena.device).cuda_stream

    def begin(self) -> None:
        """At the start of every forward step, before its first launch and outside every graph, on the four cards alike. From here on the card's table
        is this step's."""
        self._call("begin", self._mover, self._compute())

    def borrow(self) -> Loan:
        """Behind ``begin``, before the step's first launch, on the four cards at the same step. Waits for the keeper's answer, then the pool is the
        caller's: what is launched and copied from now on comes behind the copies that the mover began."""
        place, score = np.empty((LAYERS, EXPERTS), np.int32), np.empty((LAYERS, EXPERTS), np.float64)
        self._call("ask", self._mover, self._compute(), place.ctypes.data, score.ctypes.data)
        return Loan(place, self.arena.count, score, self.places)

    def quiet(self) -> None:
        """While the pool is lent: the host waits until none of the mover's copies is under way. It begins no other."""
        self._copies.synchronize()

    def give_back(self, place: NDArray[np.int32], places: int, score: NDArray[np.float64]) -> None:
        """Behind the last launch of the loan, when the stream that computes has waited for every copy of the borrower's. The card's table says
        ``place``, and the pool has ``places`` places from here on."""
        for name, a, dtype in (("place", place, np.int32), ("score", score, np.float64)):
            if a.shape != (LAYERS, EXPERTS) or a.dtype != dtype:
                raise ValueError(f"the pool is given back with a {name} of {a.dtype} {a.shape}")
        place, score = np.ascontiguousarray(place), np.ascontiguousarray(score)
        self._call("give_back", self._mover, self._compute(), place.ctypes.data, places, score.ctypes.data)
        self.places = places

    def tell(self) -> dict[str, int]:
        words = (ctypes.c_uint64 * 4)()
        self._call("tell", self._mover, words)
        return dict(zip(("steps", "entries", "brought", "shown"), words))

    def close(self) -> None:
        mover, self._mover = self._mover, None
        if mover is not None:
            self._call("close", mover)
