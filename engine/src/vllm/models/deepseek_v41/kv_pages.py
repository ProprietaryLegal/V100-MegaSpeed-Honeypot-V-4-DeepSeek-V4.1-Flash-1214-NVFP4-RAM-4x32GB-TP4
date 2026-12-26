# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private physical pages behind the existing flat packed KV tensors.

Every slot starts fully mapped. Graph capture and the worker's memory limit
therefore see the cost of ALL slots at maximum context. On first admission
the unused tails are returned to CUDA. A new request keeps its entire prompt
(including a restored prefix), subsequent forwards only grow its mapping.
Only the worker thread changes mappings. No page is loaned to a peer, and
these device-local pointers never enter the index-reduction IPC bank.

VLLM_V41_RAM_CHAT_PAGES: the pages are pieces of the stock that chats and
experts share (experts/v41ram/stock.py). What a chat does not need holds
experts; what it needs comes back from the end of their pool. While the server
starts, its first prompts included, every slot keeps its full length.
"""

from __future__ import annotations

import weakref

import torch
from cuda.bindings import driver as cu

from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView
from vllm.model_executor.layers.fused_moe.experts.v41ram.stock import PIECE, Stock, Stretch
from vllm.models.deepseek_v41 import prompt_cache
from vllm.models.deepseek_v41.kv_pack import C_ROW, I_ROW

_MIB = 1 << 20
_SPARE = 512  # rows behind a text's end: the index scorer's last tile, and drafts
_AHEAD = 4096  # tokens a chat may write before its pages change again


def _check(status: cu.CUresult, operation: str) -> None:
    if status != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"V4.1 KV {operation} failed: {status!r}")


class _Mapping:
    """One address reservation. Each entry is one complete cuMemMap call."""

    def __init__(self, device: torch.device, size: int, page: int) -> None:
        if device.type != "cuda" or device.index != torch.cuda.current_device():
            raise ValueError(f"V4.1 KV pages require the current CUDA device: {device}")
        status, ordinal = cu.cuDeviceGet(device.index)
        _check(status, "cuDeviceGet")
        self.device = device
        self.prop = cu.CUmemAllocationProp()
        self.prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        self.prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        self.prop.location.id = int(ordinal)
        self.access = cu.CUmemAccessDesc()
        self.access.location = self.prop.location
        self.access.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        status, granularity = cu.cuMemGetAllocationGranularity(
            self.prop,
            cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM,
        )
        _check(status, "cuMemGetAllocationGranularity")
        if page % granularity:
            raise ValueError(f"V4.1 KV page {page} incompatible with {granularity}")
        self.page = page
        self.size = ((size + granularity - 1) // granularity) * granularity
        status, base = cu.cuMemAddressReserve(self.size, 0, 0, 0)
        _check(status, "cuMemAddressReserve")
        self.base = int(base)
        self.mapped = 0

    def grow(self, needed: int) -> None:
        """Make the whole prefix resident, including the row crossing a page."""
        if not 0 <= needed <= self.size:
            raise ValueError(f"Invalid KV mapping size {needed} of {self.size}")
        first = self.mapped
        while self.mapped < needed:
            size = min(self.page, self.size - self.mapped)
            status, handle = cu.cuMemCreate(size, self.prop, 0)
            _check(status, "cuMemCreate")
            try:
                (status,) = cu.cuMemMap(self.base + self.mapped, size, 0, handle, 0)
                _check(status, "cuMemMap")
                self.mapped += size
            finally:
                # The mapping retains the allocation until cuMemUnmap.
                (released,) = cu.cuMemRelease(handle)
                _check(released, "cuMemRelease")
        if first != self.mapped:
            (status,) = cu.cuMemSetAccess(
                self.base + first, self.mapped - first, [self.access], 1
            )
            _check(status, "cuMemSetAccess")

    def growth(self, needed: int) -> int:
        """Bytes grow(needed) will map: whole pages, up to the full size."""
        if needed <= self.mapped:
            return 0
        pages = -(-(needed - self.mapped) // self.page)
        return min(self.mapped + pages * self.page, self.size) - self.mapped

    def trim(self, needed: int) -> None:
        """Only after the previous user of these addresses has finished."""
        while self.mapped:
            offset = (self.mapped - 1) // self.page * self.page
            if offset < needed:
                return
            (status,) = cu.cuMemUnmap(self.base + offset, self.mapped - offset)
            _check(status, "cuMemUnmap")
            self.mapped = offset

    def can_release(self, needed: int) -> bool:
        return (self.mapped - 1) // self.page * self.page >= needed

    def close(self) -> None:
        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            self.trim(0)
            (status,) = cu.cuMemAddressFree(self.base, self.size)
            _check(status, "cuMemAddressFree")


class _Shared:
    """The addresses of one table over pieces of the stock."""

    def __init__(self, size: int, stock: Stock) -> None:
        self.stock = stock
        self.stretch = Stretch(stock.memory, -(-size // PIECE) * PIECE)
        self.base, self.size = self.stretch.base, self.stretch.size

    @property
    def mapped(self) -> int:
        return self.stretch.mapped

    def grow(self, needed: int) -> None:
        """At the start: every chat has its full length."""
        self.stretch.put(self.stock.make(self.change(needed)))

    def change(self, needed: int) -> int:
        """Pieces to come, or to go (less than none), until the first ``needed`` bytes have memory and no whole piece more."""
        return -(-needed // PIECE) - len(self.stretch.pieces)

    def close(self) -> None:
        """At the end of the process the driver takes everything back."""


class _Table:
    def __init__(
        self, device: torch.device, rows: int, stride: int, ratio: int, stock: Stock | None
    ) -> None:
        self.stride = stride
        self.ratio = ratio
        size = rows * stride
        self.mapping: _Mapping | _Shared = (
            _Mapping(device, size, (8 if stride == C_ROW else 2) * _MIB) if stock is None else _Shared(size, stock)
        )
        # PyTorch retains the CUDA array interface owner for the storage's
        # lifetime, including views held by store snapshots. At process exit
        # let the context release all pages without calling a torn-down driver.
        view = _DeviceView(self.mapping.base, (rows, stride), "|u1")
        weakref.finalize(view, self.mapping.close).atexit = False
        self.mapping.grow(size)
        self.tensor = torch.as_tensor(view, device=device)
        if self.tensor.data_ptr() != self.mapping.base:
            raise RuntimeError("V4.1 KV view unexpectedly copied the mapping")
        self.tensor.zero_()

    def needed(self, end: int) -> int:
        return min(self.tensor.numel(), (end // self.ratio + 1) * self.stride)

    def grow(self, end: int) -> None:
        start = self.mapping.mapped
        self.mapping.grow(self.needed(end))
        self._clear(start)

    def _clear(self, start: int) -> None:
        if self.mapping.mapped > start:
            # A 288- or 68-byte row can straddle two mappings. Clear only new
            # bytes, never the live prefix on the other side of the boundary.
            self.tensor.view(-1)[start : self.mapping.mapped].zero_()

    def take_from(self, stock: Stock, n: int) -> None:
        """``n`` pieces more, out of the pool: experts lay in them."""
        assert isinstance(self.mapping, _Shared)
        start = self.mapping.mapped
        self.mapping.stretch.put(stock.take(n))
        self._clear(start)

    def give_to(self, stock: Stock, n: int) -> None:
        assert isinstance(self.mapping, _Shared)
        stock.give(self.mapping.stretch.take(n))


class SlotPages:
    """Fixed CUDA graph addresses, private backing, one owner per slot."""

    def __init__(
        self,
        sources: dict[int, int],
        max_len: int,
        device: torch.device,
        stock: Stock | None = None,
    ) -> None:
        self.stock = stock
        self.device = device
        self.max_len = max_len
        self.end = max_len
        self.tables: list[_Table] = []
        self.hot: dict[int, torch.Tensor] = {}
        self.index: dict[int, torch.Tensor] = {}
        for layer, ratio in sources.items():
            if ratio not in (1, 2):
                raise ValueError(f"V4.1 KV pages: unsupported ratio {ratio}")
            rows = max_len // ratio
            for table, stride, n in (
                (self.hot, C_ROW, rows),
                (self.index, I_ROW, rows + 1),
            ):
                allocation = _Table(device, n, stride, ratio, stock)
                self.tables.append(allocation)
                table[layer] = allocation.tensor
        if stock is not None:
            stock.chats.append(self)

    def start(self, prompt: int) -> None:
        if not 0 <= prompt <= self.max_len:
            raise ValueError(f"V4.1 KV prompt length {prompt} outside context")
        if self.stock is not None:
            self._share(self.stock, min(self.max_len, prompt + _SPARE + _AHEAD))
            return
        # Leave space for the index scorer's terminal tile and drafts.
        end = min(self.max_len, prompt + 512)
        if end < self.end:
            if any(t.mapping.can_release(t.needed(end)) for t in self.tables):
                # All KV consumers, including the graph's side streams, join
                # the model stream. Leave unrelated pipeline streams alone.
                torch.cuda.current_stream(self.device).synchronize()
                for table in self.tables:
                    table.mapping.trim(table.needed(end))
            self.end = end
        else:
            self.ensure(prompt)

    def ensure(self, tokens: int) -> None:
        if not 0 <= tokens <= self.max_len:
            raise ValueError(f"V4.1 KV length {tokens} outside context")
        if self.stock is not None:
            if min(self.max_len, tokens + _SPARE) > self.end:
                self._share(self.stock, min(self.max_len, tokens + _SPARE + _AHEAD))
            return
        if tokens <= self.end:
            return
        end = min(self.max_len, tokens + 512)
        if prompt_cache.ENABLED and prompt_cache.resident():
            growth = sum(t.mapping.growth(t.needed(end)) for t in self.tables)
            if growth and not prompt_cache.fits(growth):
                prompt_cache.release()
        for table in self.tables:
            table.grow(end)
        self.end = end

    def _share(self, stock: Stock, end: int) -> None:
        """The first ``end`` rows get memory, the pool of experts gets the rest; the same on all four cards at the same step."""
        if not stock.opened:
            return
        changes = [(t, t.mapping.change(t.needed(end))) for t in self.tables if isinstance(t.mapping, _Shared)]
        if any(n for _, n in changes):
            with stock.moving(sum(n for _, n in changes)):
                for table, n in changes:
                    if n < 0:
                        table.give_to(stock, -n)
                for table, n in changes:
                    if n > 0:
                        table.take_from(stock, n)
        self.end = end
