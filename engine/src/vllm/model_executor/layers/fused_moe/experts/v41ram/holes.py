# SPDX-License-Identifier: Apache-2.0
"""The holes between the weights become places for experts (VLLM_V41_RAM_HOLES).

torch gives a tensor over 10 MiB a segment of its own and packs smaller ones into segments of 20 MiB. Loading makes many tensors that go again,
and what is loaded later lies in what they left: 345 MiB of a card were free that way in segments that some weight keeps.
torch never gives such a segment back, and moving the weights is not safe: graphs and launches have noted their addresses.

So nothing moves. While the weights are loaded torch gets its segments from csrc/v41ram/room.cu, made of pages of 2 MiB that are mapped one by one.
At the end of the start every hole gets a tensor that is never let go, so that torch gives its addresses to nobody else, and the pages that lie
whole under it go back to the card, where the pool takes them. A launch that still used one of them would end the program, at the start: the
first prompts are read once more behind this.

Another process cannot open such memory: a weight that another card reads is copied out first (``outside``).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, NamedTuple, Protocol

import torch

logger = logging.getLogger(__name__)
PAGE = 2 << 20


class Hole(NamedTuple):
    """A free block of torch's in a segment that some tensor keeps."""

    address: int
    size: int

    @property
    def pages(self) -> int:
        """Bytes of the pages that lie whole in it."""
        first, end = -(-self.address // PAGE) * PAGE, (self.address + self.size) // PAGE * PAGE
        return max(0, end - first)


def holes_of(segments: Iterable[Mapping[str, Any]], stream: int) -> list[Hole]:
    """Those of ``stream`` with a whole page in them. torch hands a free block to the stream that had it last and to no other."""
    found = []
    for s in segments:
        if s["stream"] != stream or not s["allocated_size"]:  # without a tensor torch gives the whole segment back
            continue
        found += [Hole(b["address"], b["size"]) for b in s["blocks"] if b["state"].startswith("inactive")]
    return [hole for hole in found if hole.pages]


class Pool(Protocol):
    """A pool of torch's on one card."""

    def segments(self) -> list[dict[str, Any]]: ...  # nothing that was let go still waits for the card

    def take(self, size: int) -> tuple[int, object]: ...  # a new tensor of that size: its address, and what keeps it alive

    def out(self, address: int, size: int) -> int: ...  # the whole pages in there go back to the card: bytes


def give_back(pool: Pool, stream: int) -> tuple[int, list[object]]:
    """Bytes that the card has again, and the tensors that must live as long as the program."""
    segments = pool.segments()
    holes = holes_of(segments, stream)
    free = {b["address"] for s in segments for b in s["blocks"] if b["state"].startswith("inactive")}
    # Of the free blocks that are large enough torch takes the smallest, so one of exactly this size goes first. An empty segment may have the
    # same size: its block is held until the hole's turn has come.
    waiting = {hole.address: hole for hole in holes}
    kept, others = [], []
    for size in sorted(hole.size for hole in holes):
        while True:
            address, tensor = pool.take(size)
            if (hole := waiting.pop(address, None)) is not None:
                break
            if address not in free:
                raise RuntimeError(f"torch did not fill its hole of {size} bytes")
            free.remove(address)
            others.append(tensor)
        if hole.size != size:
            raise RuntimeError(f"torch put {size} bytes into a hole of {hole.size}")
        kept.append(tensor)
    back = 0
    for hole in holes:
        if (got := pool.out(hole.address, hole.size)) != hole.pages:
            raise RuntimeError(f"{got} bytes came back of {hole.pages} in a hole of {hole.size} at {hole.address:#x}")
        back += got
    return back, kept


class LoadPool:
    """What this thread allocates within ``taking`` lies on such pages, until ``settle``."""

    def __init__(self, device: torch.device, lib: ctypes.CDLL) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"the pages lie on the current card, not on {device}")
        self.device, self._lib = device, lib
        lib.v41ram_page_out.argtypes, lib.v41ram_page_out.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_longlong
        take, back = (ctypes.cast(getattr(lib, name), ctypes.c_void_p).value for name in ("v41ram_page_take", "v41ram_page_back"))
        self._allocator = torch._C._cuda_customAllocator(take, back)
        self._pool: torch.cuda.MemPool | None = torch.cuda.MemPool(self._allocator)
        self._inside = False
        self._kept: list[object] = []

    @contextlib.contextmanager
    def taking(self) -> Iterator[None]:
        if self._pool is None or self._inside:
            raise RuntimeError("the weights' pages are given back already, or taken twice")
        with torch.cuda.use_mem_pool(self._pool, self.device):
            self._inside = True
            try:
                yield
            finally:
                self._inside = False

    @contextlib.contextmanager
    def outside(self) -> Iterator[None]:
        """Within ``taking``: what is allocated here is torch's own, and another process can open it."""
        if self._pool is None or not self._inside:
            yield
            return
        index, key = self.device.index, self._pool.id
        torch._C._cuda_endAllocateToPool(index, key)
        try:
            yield
        finally:
            torch._C._cuda_beginAllocateCurrentThreadToPool(index, key)
            torch._C._cuda_releasePool(index, key)  # ``taking`` counts the pool's users once

    def settle(self) -> int:
        """The end of the start, on the stream of the model: bytes that the card has again and torch still counts as its own, the holes'. The empty
        segments' it gives back itself."""
        pool = self._pool
        if pool is None:
            raise RuntimeError("the weights' pages are given back already")
        if not torch.cuda.memory_snapshot(pool.id):
            raise RuntimeError("no weight was loaded into these pages")
        before = torch.cuda.memory_reserved(self.device)
        with self.taking():
            back, self._kept = give_back(self, torch.cuda.current_stream(self.device).cuda_stream)
        self._pool = None
        del pool  # the empty segments go back whole
        whole = before - torch.cuda.memory_reserved(self.device)
        logger.info("between the weights: %d MiB in %d holes and %d MiB of empty segments are the card's again", back >> 20, len(self._kept), whole >> 20)
        return back

    # -- Pool ------------------------------------------------------------------------------------------------------------------------------
    def segments(self) -> list[dict[str, Any]]:
        assert self._pool is not None
        torch.cuda.synchronize(self.device)
        torch.empty(1, device=self.device)  # torch looks through what waited for the card when it is asked for memory
        return torch.cuda.memory_snapshot(self._pool.id)

    def take(self, size: int) -> tuple[int, object]:
        tensor = torch.empty(size, dtype=torch.uint8, device=self.device)
        return tensor.data_ptr(), tensor

    def out(self, address: int, size: int) -> int:
        if (got := self._lib.v41ram_page_out(address, size)) < 0:
            raise RuntimeError(f"taking {size} bytes at {address:#x} from under the weights failed with {got + 1000 if got < -1 else 'no such segment'}")
        return got
