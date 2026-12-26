# SPDX-License-Identifier: Apache-2.0
"""The file ``store`` of the program v41ram (csrc/v41ram/store.h) as one worker sees it: its card's quarter of every expert, registered with CUDA.

A record lies there in the order the card's kernels read, so one copy brings it into a place of the pool. The file is mapped read-only: a
wrong address on a card is a fault and not a changed expert.

MEASURED on a V100 (PCIe 3.0, 8 lanes): registering a card's 72 GB takes 22 s, 58 s when four workers do it at once, and
136 MiB of the card for its page tables, with 2 MB pages too. Copies then run at 6.6 GB/s and the host only starts them; from memory that is
not registered 5.2 GB/s, with the host's hands. So it goes on behind the worker's start, piece after piece.

A driver that registers memory answers nobody else meanwhile. measured: with a layer a piece (1.6 GiB) and four workers at it no
process of the machine had an answer for 6 s, and a watch over other cards took them for dead. So the pieces are small, and the driver rests
between two of them, when the memory is given back as well.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

from .layout import CARDS, DOWN_CODES_AT, DOWN_SCALES_AT, EXPERTS, LAYERS, RECORD, UP_SCALES_AT

_QUARTER = EXPERTS * RECORD  # one card's part of a layer
_FACTORS_AT = LAYERS * CARDS * _QUARTER
_SEAL_AT = _FACTORS_AT + LAYERS * CARDS * EXPERTS * 8
_MAGIC, _VERSION = 0x34584D56, 3
_HUGE = 2 << 20
_READ, _SHARED, _PRIVATE, _FIXED, _ANONYMOUS, _NORESERVE = 1, 1, 2, 16, 32, 0x4000  # PROT_ and MAP_ of Linux
_REGISTER = 1 | 2 | 8  # cudaHostRegisterPortable | Mapped | ReadOnly
PINNED = 64  # records, 277 MiB, registered in one call. No copy crosses from one piece into the next (stream.py): the driver knows them as two
_REST = 0.004  # seconds between two calls: 1 s of a worker's start


def scale_bytes(records: Tensor) -> tuple[Tensor, Tensor]:
    """uint8 [n, RECORD] of the store, on the host or on a card -> their scales with a byte each, in the order in which pack_ahead.permute lays
    them: gate over up [n, 1152 * 160] and down [n, 5120 * 18]. The other way round from csrc/v41ram/scale_word.h."""

    def opened(words: Tensor, tiles: int, count: int) -> Tensor:
        word = words.contiguous().view(torch.int64).view(len(records), tiles, -1, 1, 32)  # stretches, scales of one, lanes
        above = word >> torch.arange(4, 4 + 3 * count, 3, device=word.device)[:, None] & 7  # the bits that a sign brings in are cut off
        return (112 + (word & 15) + above).to(torch.uint8).flatten(1)

    return opened(records[:, UP_SCALES_AT:DOWN_CODES_AT], 36, 20), opened(records[:, DOWN_SCALES_AT:], 160, 18)


class Seal(ctypes.Structure):
    _fields_ = [("magic", ctypes.c_uint32), ("version", ctypes.c_uint32), ("layers", ctypes.c_uint64), ("pack", ctypes.c_char * 64)]


def _map(fd: int, size: int) -> int:
    """The file at an address at which its 2 MB pages, if it has any, stay 2 MB pages."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p

    def mapped(*args: int | None) -> int:
        at = libc.mmap(*args)
        if at is None or at == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap of the store")
        return at

    free = mapped(None, size + _HUGE, 0, _PRIVATE | _ANONYMOUS | _NORESERVE, -1, 0)
    return mapped((free + _HUGE - 1) // _HUGE * _HUGE, size, _READ, _SHARED | _FIXED, fd, 0)


class Store:
    """Lives as long as its worker: the map and the registration end with the process. Copies are right at any time; before ``registered`` is
    done they may be made by the host."""

    def __init__(self, folder: Path, card: int, *, register: bool = True) -> None:
        path = folder / "store"
        if not 0 <= card < CARDS:
            raise ValueError(f"the store has quarters for {CARDS} cards, not for card {card}")
        size, end = _SEAL_AT + ctypes.sizeof(Seal), ctypes.sizeof(Seal)
        fd = os.open(path, os.O_RDONLY)
        try:
            there = os.fstat(fd).st_size
            self.seal = Seal.from_buffer_copy(os.pread(fd, end, max(0, there - end)).ljust(end, b"\0"))  # the end of the file in every version
            if self.seal.magic == _MAGIC and self.seal.version != _VERSION:
                raise ValueError(f"{path} is a store of version {self.seal.version}, this server reads version {_VERSION}: remove it, and the program v41ram makes it anew")
            if self.seal.magic != _MAGIC or there != size:
                raise ValueError(f"{path} with its {there} bytes is not a whole store, which has {size}")
            self._base = _map(fd, size)
        finally:
            os.close(fd)
        whole = np.frombuffer((ctypes.c_uint8 * size).from_address(self._base), np.uint8)
        whole.flags.writeable = False
        self.card = card
        #: [40, 384, RECORD], as the host sees them
        self.records: NDArray[np.uint8] = whole[:_FACTORS_AT].reshape(LAYERS, CARDS, EXPERTS, RECORD)[:, card]
        #: [40, 384, 2]: of gate and up, of down
        self.factors: NDArray[np.float32] = whole[_FACTORS_AT:_SEAL_AT].view(np.float32).reshape(LAYERS, CARDS, EXPERTS, 2)[:, card].copy()
        #: ``registered.result()`` waits for the last layer and raises what went wrong. A server calls it before its first word.
        self.registered: Future[None] = Future()
        self._pieces: list[int] = []  # the addresses that are registered
        self._ends = threading.Event()
        if register:
            self.register()

    def register(self) -> None:
        threading.Thread(target=self._behind, args=(torch.cuda.current_device(),), name="v41ram-register", daemon=True).start()

    def _behind(self, device: int) -> None:
        try:
            self._register(device)
        except BaseException as wrong:
            self.registered.set_exception(wrong)
        else:
            self.registered.set_result(None)

    def _register(self, device: int) -> None:
        torch.cuda.set_device(device)
        runtime = CudaRTLibrary().lib
        for layer, expert in ((layer, expert) for layer in self.layers for expert in range(0, EXPERTS, PINNED)):
            host, seen = ctypes.c_void_p(self.address(layer, expert)), ctypes.c_void_p()
            if status := runtime.cudaHostRegister(host, ctypes.c_size_t(PINNED * RECORD), _REGISTER):
                raise RuntimeError(f"registering layer {layer} of the store from expert {expert} on failed with CUDA {status}")
            self._pieces.append(self.address(layer, expert))
            if status := runtime.cudaHostGetDevicePointer(ctypes.byref(seen), host, 0):
                raise RuntimeError(f"mapping layer {layer} of the store failed with CUDA {status}")
            if seen.value != host.value:
                raise RuntimeError("the card sees the store at another address than the host")
            if self._ends.wait(_REST):
                return

    def give_back(self) -> None:
        """The worker's end: no launch and no copy reads the store any more, and none will. Without this the driver takes everything back in one go
        when the process is gone."""
        self._ends.set()
        self.registered.result()
        runtime = CudaRTLibrary().lib
        while self._pieces:
            if status := runtime.cudaHostUnregister(ctypes.c_void_p(self._pieces.pop())):
                raise RuntimeError(f"giving back a piece of the store failed with CUDA {status}")
            time.sleep(_REST)

    @property
    def layers(self) -> tuple[int, ...]:
        """All 40, unless the store was made for a test."""
        return tuple(layer for layer in range(LAYERS) if self.seal.layers >> layer & 1)

    def address(self, layer: int, expert: int) -> int:
        """Of this card's quarter of an expert, for the host, for cudaMemcpyAsync and for a launch alike. A layer's 384 are neighbours."""
        if not self.seal.layers >> layer & 1 or not 0 <= expert < EXPERTS:
            raise ValueError(f"the store has no expert {expert} of layer {layer}")
        return self._base + RECORD * (EXPERTS * (self.card + CARDS * layer) + expert)
