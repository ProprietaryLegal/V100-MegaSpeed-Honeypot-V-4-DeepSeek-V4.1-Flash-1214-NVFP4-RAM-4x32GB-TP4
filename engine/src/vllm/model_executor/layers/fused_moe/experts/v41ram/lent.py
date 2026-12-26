# SPDX-License-Identifier: Apache-2.0
"""torch takes a prompt's tensors from addresses that are lent to it, the last places of the pool (stock.py).

Between ``begin`` and ``end`` everything this thread allocates on the card comes from there, at whatever line it is allocated: a
torch.cuda.MemPool whose allocator is csrc/v41ram/room.cu. One block holds all that the stream of the model needs, so no memory is lost
between the tensors; the small rest is for other streams. What does not fit comes from the driver, as it would without the loan, up to the
line that the card must keep, and beyond it from the host's memory, which the card reads and writes over PCIe. The log says how much.

A tensor that outlives the prompt would be overwritten by experts. Those of up to 1 MiB may: they never lie in a place. For the others
``end`` wants every byte back and names who holds one.

Every loan is a pool of torch's own. The page of a small tensor that goes after its loan stays in that pool, and torch looks into it only when it
empties its caches. MEASURED in a server: 2 MiB a prompt, 146 MiB after 90. So ``begin`` has them emptied when pages run short.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)
LIBRARY = Path(__file__).with_name("v41ram_room.so")
SIDE = 40 << 20  # for other streams: torch asks for 20 MiB at least for each of them


def load(path: Path = LIBRARY) -> ctypes.CDLL:
    if hashlib.sha256(path.read_bytes()).hexdigest() != path.with_suffix(".sha256").read_text().split()[0]:
        raise RuntimeError(f"digest mismatch at {path}")
    lib = ctypes.CDLL(str(path))
    lib.v41ram_lend.argtypes, lib.v41ram_lend.restype = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p], ctypes.c_int
    lib.v41ram_lent_line.argtypes, lib.v41ram_lent_line.restype = [ctypes.c_size_t], None
    sizes = ((name, ctypes.c_size_t) for name in ("small", "over", "host", "host_most"))
    for name, result in (("end", ctypes.c_int), ("idle", ctypes.c_int), *sizes):
        getattr(lib, f"v41ram_lent_{name}").argtypes, getattr(lib, f"v41ram_lent_{name}").restype = [], result
    return lib


def living(segments: Iterable[dict[str, Any]]) -> list[str]:
    """The tensors over 1 MiB in a snapshot of torch's, the largest first, with the lines that made them if torch was told to note those."""
    return [f"{b['size']} bytes" + made(b) for b in sorted(large(segments), key=lambda b: -b["size"])]


def large(segments: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The blocks of living tensors over 1 MiB."""
    return [b for s in segments if s["segment_type"] == "large" for b in s["blocks"] if not b["state"].startswith("inactive")]


class Steps:
    """What a step takes of torch's memory and what it leaves there, for the first prompts, while nothing is lent."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._there = {(b["address"], b["size"]) for b in large(torch.cuda.memory_snapshot())}
        self._reset()

    def _reset(self) -> None:
        self._before = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def behind(self) -> str:
        """A step is over: the most bytes that its tensors had at one time, and those over 1 MiB that were not there before it."""
        most = torch.cuda.max_memory_allocated(self.device) - self._before
        blocks = large(torch.cuda.memory_snapshot())
        new = [b for b in blocks if (b["address"], b["size"]) not in self._there]
        self._there = {(b["address"], b["size"]) for b in blocks}
        self._reset()
        return f"{most >> 20} MiB of tensors at most; over 1 MiB and still there: " + ("; ".join(f"{b['size']} bytes" + made(b) for b in new) or "none")


def made(block: dict[str, Any], most: int = 6) -> str:
    """The lines behind a block, the innermost first, if torch noted them."""
    lines = [f"{f['filename'].rpartition('/vllm/')[2]}:{f['line']} {f['name']}" for f in block.get("frames", ()) if f["filename"].endswith(".py")]
    return " made at " + " < ".join(lines[:most]) if lines else ""


class Lent:
    def __init__(self, device: torch.device, path: Path = LIBRARY, names: bool = False, line: int = 0) -> None:
        """``names``: from here on torch notes the lines that make every tensor, some microseconds for each. ``line``: bytes that the card may hold,
        whoever has them; 0: all it has."""
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"memory is lent on the current card, not on {device}")
        self.device, self._lib = device, load(path)
        if names:
            torch.cuda.memory._record_memory_history("state", context="alloc", stacks="python")
        take, back = (ctypes.cast(getattr(self._lib, name), ctypes.c_void_p).value for name in ("v41ram_lent_take", "v41ram_lent_back"))
        self._allocator = torch._C._cuda_customAllocator(take, back)
        self._pool: torch.cuda.MemPool | None = None
        self._lib.v41ram_lent_line(line)
        self._size = self._before = self._over = 0
        self._share = 1.0  # torch's own limit, a part of the card, while nothing is lent
        self._host = 0.0  # the same for what still lies in the host's memory: torch counts it as the card's
        self.most: dict[int, int] = {}  # by the size lent: the most bytes that lived at one time

    def begin(self, base: int, size: int) -> None:
        """Whoever used these addresses until now is through with them in the order of the current stream; it is the one the model runs on."""
        if self._pool is not None:
            raise RuntimeError("torch has lent memory already")
        if size < 2 * SIDE:
            raise ValueError(f"{size} bytes are too few for a prompt, {2 * SIDE} the least")
        if self._lib.v41ram_lent_idle():
            torch.cuda.empty_cache()
        if status := self._lib.v41ram_lend(base, size, torch.cuda.current_stream(self.device).cuda_stream):
            raise RuntimeError(f"lending {size} bytes at {base:#x} was refused with {status}")
        self._size = size
        # torch counts lent bytes and the host's as the card's against its limit. Until ``end`` the library keeps the line instead.
        self._share = torch.cuda.get_per_process_memory_fraction(self.device) - self._host
        torch.cuda.set_per_process_memory_fraction(1.0, self.device)
        self._pool = pool = torch.cuda.MemPool(self._allocator)
        torch._C._cuda_beginAllocateCurrentThreadToPool(self.device.index, pool.id)
        block = torch.empty(size - SIDE, dtype=torch.uint8, device=self.device)
        if not base <= block.data_ptr() < base + size:
            raise RuntimeError("torch did not take the lent memory")
        del block
        self._before = torch.cuda.memory_allocated(self.device)
        torch.cuda.reset_peak_memory_stats(self.device)

    def end(self) -> int:
        """No tensor lives there any more, and every stream that had one is through with it when this returns. The most bytes that lived at one time."""
        pool, self._pool = self._pool, None
        if pool is None:
            raise RuntimeError("torch has no lent memory")
        used = torch.cuda.max_memory_allocated(self.device) - self._before
        if used > self.most.get(self._size, 0):
            self.most[self._size] = used
            free, total = torch.cuda.mem_get_info(self.device)
            logger.info(
                "a prompt's tensors: %d MiB, %d were lent; pages for small ones %d MiB; the card holds %d",
                used >> 20, self._size >> 20, self._lib.v41ram_lent_small() >> 20, (total - free) >> 20,
            )  # fmt: skip
        if (over := self._lib.v41ram_lent_over()) > self._over:
            self._over = over
            logger.warning(
                "a prompt took %d MiB beyond the %d lent: its room is too small. In host memory, right but slow, were at most %d",
                over >> 20, self._size >> 20, self._lib.v41ram_lent_host_most() >> 20,
            )  # fmt: skip
        key = pool.id
        torch._C._cuda_endAllocateToPool(self.device.index, key)
        torch._C._cuda_releasePool(self.device.index, key)
        del pool  # gives every block back that no tensor holds
        if (left := self._lib.v41ram_lent_end()) > 0:
            held = living(torch.cuda.memory_snapshot(key))
            raise RuntimeError(f"a prompt is through, but {len(held)} of its tensors live on in {left} pieces: " + "; ".join(held))
        if left < 0:
            raise RuntimeError(f"taking back a prompt's memory failed with {left + 1000 if left < -1 else 'nothing lent'}")
        self._host = self._lib.v41ram_lent_host() / torch.cuda.get_device_properties(self.device).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, self._share + self._host), self.device)
        return used
