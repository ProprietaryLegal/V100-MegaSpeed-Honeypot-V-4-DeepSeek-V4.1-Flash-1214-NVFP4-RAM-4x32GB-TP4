# SPDX-License-Identifier: Apache-2.0
"""A layer's routed experts in a round of one to six rows when the cards hold only some of them (csrc/v41ram/card.cu).

``begin``, right after the router: the experts the cards do not hold are asked of the processor's program (mailbox.h), the others are planned.
``forward``: the experts the card holds, then the program's part; what comes back is this card's FP16 part of the layer's sum, as from
exl3_8r.mixed. Everything a turn changes lies in card memory, so both stand in a CUDA graph.

With the layers' routers ``begin`` also starts a guess of the experts that the next layer will miss: the rows as they are now by that layer's
router. The program reads them ahead. The guess runs on a stream beside the round, and only the next layer's ``begin`` waits for it. It changes
no answer, only how early the program can read.

A draft that was given up before the round (live_rows.py) keeps its row, but nothing is asked or computed for it: the layer's sum for that row is 0.

With a share the cards compute a part of every expert they do not hold themselves, over PCIe while the program reads the rest from RAM: the
first blocks of the inner columns, whose sum is a part of the expert's sum like any other. How many blocks is a fixed number, or the program
says it with every answer: it learns from who waited for whom (share.h, learned.h). The likeliest names of the guess before are left to the
program whole: it has probably read them already.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import torch

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

from .arena import Arena
from .bind import CardLibrary, check
from .layout import EXPERTS, HIDDEN, LAYERS, LEARNED, TOP

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41choose6_bind import Live

ROWS = 6
WAIT_SECONDS = 10.0  # a wait for the processor longer than this is a fault. A round's turn takes half a millisecond; with a hundred threads of others on 24 processors
# one took 0.54 s (measured): a machine with too much to do makes the server slow, it does not end it.
_CLOCK_HZ = 1_530_000_000
_MAPPED = 3  # cudaHostRegisterPortable | cudaHostRegisterMapped


class Head(ctypes.Structure):
    """Head of mailbox.h."""

    _fields_ = [(name, ctypes.c_uint32) for name in ("magic", "version", "ready", "fault", "fault_turn", "fault_layer", "most_share")]


class Box:
    """The words between the four cards and the program: the file ``box`` that the program has made, as the host and this card see it."""

    def __init__(self, path: Path, size: int) -> None:
        with path.open("r+b") as f:
            if (found := os.fstat(f.fileno()).st_size) != size:
                raise ValueError(f"{path} has {found} bytes, not {size}")
            self._map = mmap.mmap(f.fileno(), size)
        self.bytes = torch.frombuffer(self._map, dtype=torch.uint8)
        self.head = Head.from_buffer(self._map)
        runtime = CudaRTLibrary().lib
        host, device = ctypes.c_void_p(self.bytes.data_ptr()), ctypes.c_void_p()
        check(runtime.cudaHostRegister(host, ctypes.c_size_t(size), _MAPPED), "registering the box")
        # Before the file's address is free for another one, which could not be registered there. Not at the process's end.
        weakref.finalize(self, runtime.cudaHostUnregister, host).atexit = False  # type: ignore[misc]  # its stub has no attributes
        check(runtime.cudaHostGetDevicePointer(ctypes.byref(device), host, 0), "mapping the box")
        assert device.value is not None
        self.ptr: int = device.value  # as the card sees it


class Router(NamedTuple):
    """A layer's router as the engine holds it."""

    gate: torch.Tensor  # BF16 [384, 5120]
    bias: torch.Tensor  # FP32 [384]


class Share(NamedTuple):
    """What the cards compute of the experts they do not hold."""

    blocks: int  # of the 18 blocks of 32 inner columns in a record, the first ones; LEARNED: as many as the program says
    records: Callable[[int], int]  # a layer -> this card's 384 records of it in the host's memory, as the card sees them
    alone: int = 0  # so many of a guess's first names, 0 to 2, are the program's alone,
    sure: float = 0.0  # if their score lies so far above a row's sixth


class _Begun(NamedTuple):
    x: int
    ids: int
    weights: int
    rows: int


class Round:
    """What the layers of a round share on one card: the pool, the box, the desk with the turn's number, the buffers of six rows."""

    def __init__(
        self, arena: Arena, box: Box, card: int, library: CardLibrary | None = None, *, routers: Sequence[Router] | None = None, share: Share | None = None
    ) -> None:
        """`routers`: of all layers, for the guess; None: no guess. `share`: None: the program computes the missing experts whole."""
        self.arena, self.box, self.card, self.lib, self.routers, self.share = arena, box, card, library or CardLibrary(), routers, share
        device = arena.device
        if torch.cuda.get_device_capability(device) != (7, 0):
            raise ValueError("v41ram needs SM70")
        if share is not None and share.blocks != LEARNED and not 1 <= share.blocks <= box.head.most_share:
            raise ValueError(f"the program can leave out up to {box.head.most_share} blocks to the cards, not {share.blocks}")
        if share is not None and share.alone and routers is None:
            raise ValueError("what the guess names first can only be left to the program with a guess")
        if routers is not None and len(routers) != LAYERS:
            raise ValueError(f"{len(routers)} routers for {LAYERS} layers")
        for t, dtype, shape in ((t, *want) for router in routers or () for t, want in zip(router, ((torch.bfloat16, (EXPERTS, HIDDEN)), (torch.float32, (EXPERTS,))), strict=True)):
            if t.dtype != dtype or t.shape != shape or t.device != device or not t.is_contiguous() or t.data_ptr() % 16:
                raise ValueError(f"a router needs aligned contiguous {dtype} {shape} on {device}, got {t.dtype} {tuple(t.shape)} on {t.device}")
        # Before any capture: a graph does not run while it is captured, and the counts must be 0 at the first replay.
        self.desk = torch.zeros(self.lib.desk_bytes(), dtype=torch.uint8, device=device)
        self.side = torch.empty(self.lib.side_bytes(ROWS), dtype=torch.uint8, device=device)
        self.wide = torch.empty(self.lib.wide_bytes(ROWS), dtype=torch.uint8, device=device)
        self.beside = torch.cuda.Stream(device)  # where the guesses run
        self.guessing: torch.Tensor | None = None  # the rows of a guess that no layer has waited for: nobody else gets their memory until then

    def layer(self, layer: int) -> PooledLayer:
        if not 0 <= layer < LAYERS:
            raise ValueError(f"no layer {layer}")
        return PooledLayer(self, layer, self.routers[layer + 1] if self.routers is not None and layer + 1 < LAYERS else None)

    def check(self) -> None:
        """After a round, on the host: whether a wait ran out or the program gave up. What the round wrote is then not a result."""
        if fault := self.box.head.fault:
            who = f"card {fault - 1}" if fault < 100 else f"the processor's program (code {fault - 100})"
            raise RuntimeError(f"v41ram: {who} gave up at turn {self.box.head.fault_turn}, layer {self.box.head.fault_layer}")


class PooledLayer:
    """What stands at ``methods[layer].exl3_moe``."""

    def __init__(self, work: Round, layer: int, router: Router | None) -> None:
        """``router``: the next layer's."""
        self.work, self.layer, self.router = work, layer, router
        share = work.share
        self.blocks, self.alone, self.sure = (0, 0, 0.0) if share is None else (share.blocks, share.alone, share.sure)
        self.records: int | None = None if share is None else share.records(layer)
        self._begun: _Begun | None = None

    def _checked(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> _Begun:
        rows, device = len(x), self.work.arena.device
        if not 1 <= rows <= ROWS:
            raise ValueError(f"a round has 1 to {ROWS} rows, got {rows}")
        for t, dtype, width, align in ((x, torch.float16, HIDDEN, 16), (ids, torch.int32, TOP, 4), (weights, torch.float32, TOP, 4)):
            if t.shape != (rows, width) or t.dtype != dtype or t.device != device or not t.is_contiguous() or t.data_ptr() % align:
                raise ValueError(f"v41ram expected aligned contiguous {dtype} [{rows}, {width}] on {device}, got {t.dtype} {tuple(t.shape)} on {t.device}")
        return _Begun(x.data_ptr(), ids.data_ptr(), weights.data_ptr(), rows)

    def _counting(self, live: Live | None, rows: int) -> tuple[int | None, int | None, int]:
        if live is None:
            return None, None, 0
        for t, size in ((live.tokens, rows), (live.drafts, 1)):
            if t.dim() != 1 or len(t) < size or t.dtype != torch.int32 or t.device != self.work.arena.device or not t.is_contiguous():
                raise ValueError(f"v41ram expected {size} contiguous int32 on {self.work.arena.device} for the rows that count, got {t.dtype} {tuple(t.shape)} on {t.device}")
        return live.tokens.data_ptr(), live.drafts.data_ptr(), live.dead

    def begin(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor, live: Live | None) -> None:
        """As soon as the routes are known: the processor works while the card does everything else of the layer. ``live``: None: every row counts."""
        if self._begun is not None:
            raise RuntimeError(f"layer {self.layer} was begun twice")
        work, given = self.work, self._checked(x, ids, weights)
        stream, desk, box, counting = torch.cuda.current_stream(work.arena.device), work.desk.data_ptr(), work.box.ptr, self._counting(live, given.rows)
        if work.guessing is not None:  # it says what this layer leaves to the program whole, and the next guess needs its room
            stream.wait_stream(work.beside)
            work.guessing = None
        if self.router is not None:
            work.beside.wait_stream(stream)
            gate, bias = self.router.gate.data_ptr(), self.router.bias.data_ptr()
            code = work.lib.guess(
                work.beside.cuda_stream, work.arena.pointers, desk, box, self.layer, work.card, given.x, given.rows, gate, bias, self.alone, self.sure, *counting
            )  # fmt: skip
            check(code, f"the guess behind layer {self.layer}")
            work.guessing = x
        code = work.lib.begin(
            stream.cuda_stream, work.arena.pointers, desk, box, self.layer, work.card, given.x, given.ids, given.weights, given.rows, self.blocks, *counting
        )  # fmt: skip
        check(code, f"asking for layer {self.layer}")
        self._begun = given

    def forward(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        if self._begun is None:
            self.begin(x, ids, weights, None)
        given, self._begun = self._begun, None
        if given != self._checked(x, ids, weights):
            raise RuntimeError(f"layer {self.layer} was begun with other rows")
        work, out = self.work, torch.empty_like(x)
        stream = torch.cuda.current_stream(work.arena.device).cuda_stream
        desk, wide = work.desk.data_ptr(), work.wide.data_ptr()
        side = work.side.data_ptr()
        check(work.lib.rows(stream, work.arena.pointers, desk, self.records, given.x, side, wide, given.rows), f"the experts of layer {self.layer}")
        limit = int(WAIT_SECONDS * _CLOCK_HZ)
        check(work.lib.sum(stream, desk, work.box.ptr, self.layer, work.card, wide, given.weights, out.data_ptr(), given.rows, limit), f"the sum of layer {self.layer}")
        return out
