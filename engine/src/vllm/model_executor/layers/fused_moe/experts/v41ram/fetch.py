# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_MISS=fetch: a layer's missing experts come over PCIe while the layer waits. Right answers, no speed.

Every layer has the same number of places. The host reads a step's routes, lays the missing records over the places
that were used longest ago and runs the native kernels of exl3_native.so as they are. A step that routes to more
experts than a layer has places runs in passes, whose parts are added on the card. In a round of writing there is one
pass, so its words are those of a build that has every expert on its cards. Whatever computes a layer faster is judged
against this.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from vllm.model_executor.layers.fused_moe.experts import pack_ahead
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.mixed import NativeExperts, NativeWorkspace, _Set
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.native_bank import RECORD as PACKED
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.native_bank import read_places
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.runtime import check
from vllm.model_executor.layers.fused_moe.experts.expert_pack576 import Layout
from vllm.model_executor.layers.fused_moe.experts.nvfp4_8r_native import _split_records
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import qpn_fragment_order, rebase_e8m0_for_fp16
from vllm.utils.torch_utils import weak_ref_tensor

from .layout import DOWN_CODES_AT, DOWN_SCALES_AT, EXPERTS, RECORD, TOP, UP_CODES_AT, UP_SCALES_AT
from .segments import Segments
from .store import Store, scale_bytes

SHAPES = ((1152, 2560), (1152, 160), (5120, 288), (5120, 18))  # of an expert as these kernels read it: codes and a byte a scale, up and down
MIN_PLACES = 6 * TOP  # a round's rows may all route apart


@dataclass(frozen=True, slots=True)
class Bank:
    """The places of one layer, as the native kernels read them."""

    codes: tuple[Tensor, Tensor]  # [n, 1152, 2560] gate over up, [n, 5120, 288] down
    scales: tuple[Tensor, Tensor]
    factors: tuple[Tensor, Tensor]  # [n] each
    block: Tensor  # what the four arrays lie in

    @classmethod
    def empty(cls, places: int, device: torch.device) -> Bank:
        sizes = [places * a * b for a, b in SHAPES]
        starts = np.cumsum([0, *((s + 255) // 256 * 256 for s in sizes)]).tolist()
        block = torch.empty(starts[-1], dtype=torch.uint8, device=device)
        up, up_scales, down, down_scales = (
            block[at : at + size].view(places, *shape) for at, size, shape in zip(starts, sizes, SHAPES, strict=False)
        )
        factors = tuple(torch.empty(places, dtype=torch.float32, device=device) for _ in range(2))
        return cls((up, down), (up_scales, down_scales), (factors[0], factors[1]), block)


class Records(ABC):
    """Where this card's quarters of the experts come from."""

    @abstractmethod
    def bring(self, layer: int, experts: list[int], places: list[int], bank: Bank) -> None:
        """In the order of the current stream, each expert into its place."""


class PackRecords(Records):
    """From the packed576 pack; the card puts the words in its kernels' order, as NativeExperts.upload does."""

    def __init__(self, packs: Path, rank: int, device: torch.device) -> None:
        self.packs, self.rank, self.device = packs, rank, device
        self.places = read_places(packs)
        self.order = qpn_fragment_order(device.index)
        self._files: dict[str, NDArray[np.uint8]] = {}

    def _record(self, layer: int, expert: int) -> NDArray[np.uint8]:
        name, at = self.places[layer, self.rank][expert]
        if name not in self._files:
            self._files[name] = np.memmap(self.packs / name, np.uint8, mode="r").reshape(-1, PACKED)
        return self._files[name][at]

    def bring(self, layer: int, experts: list[int], places: list[int], bank: Bank) -> None:
        for i in range(0, len(experts), pack_ahead.PART):
            part = experts[i : i + pack_ahead.PART]
            at = torch.tensor(places[i : i + pack_ahead.PART], device=self.device)
            raw = pack_ahead.upload(np.stack([self._record(layer, e) for e in part]), self.device)
            w1c, w1s, w3c, w3s, w2c, w2s = _split_records(raw, Layout.PACKED)
            halves = ((torch.cat((w1c, w3c), 1), torch.cat((w1s, w3s), 1)), (w2c.contiguous(), w2s.contiguous()))
            for half, (codes, scales) in enumerate(halves):
                bank.factors[half].index_copy_(0, at, rebase_e8m0_for_fp16(scales).to(self.device))
                codes, scales = pack_ahead.permute(codes, scales, self.order)
                bank.codes[half].index_copy_(0, at, codes)
                bank.scales[half].index_copy_(0, at, scales)


class StoreRecords(Records):
    """From the store of v41ram (mailbox.h). The codes lie in the kernels' order already; the words of scales are opened on the card."""

    def __init__(self, records: Tensor, factors: Tensor) -> None:
        """``records``: uint8 [40, 384, RECORD], this card's quarters; ``factors``: float32 [40, 384, 2]."""
        if records.shape[1:] != (EXPERTS, RECORD) or factors.shape != (len(records), EXPERTS, 2):
            raise ValueError(f"the store holds {tuple(records.shape)} records and {tuple(factors.shape)} factors")
        self.records, self.factors = records, factors

    @classmethod
    def of(cls, store: Store) -> StoreRecords:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch knows no tensor that cannot be written; nobody writes this one
            return cls(torch.from_numpy(store.records), torch.from_numpy(store.factors))

    def bring(self, layer: int, experts: list[int], places: list[int], bank: Bank) -> None:
        device = bank.block.device
        for i in range(0, len(experts), pack_ahead.PART):
            part = experts[i : i + pack_ahead.PART]
            at = torch.tensor(places[i : i + pack_ahead.PART], device=device)
            records = torch.empty((len(part), RECORD), dtype=torch.uint8, device=device)
            for into, expert in zip(records, part, strict=True):
                into.copy_(self.records[layer, expert], non_blocking=True)
            codes = records[:, UP_CODES_AT:UP_SCALES_AT], records[:, DOWN_CODES_AT:DOWN_SCALES_AT]
            for half, scales in enumerate(scale_bytes(records)):
                bank.codes[half].index_copy_(0, at, codes[half].reshape(-1, *SHAPES[2 * half]))
                bank.scales[half].index_copy_(0, at, scales.reshape(-1, *SHAPES[2 * half + 1]))
                bank.factors[half].index_copy_(0, at, self.factors[layer, part, half].to(device))


class Residents:
    """Which expert lies in which of a layer's places, and what a step does about the others. Host only."""

    def __init__(self, places: int) -> None:
        if not MIN_PLACES <= places <= EXPERTS:
            raise ValueError(f"a layer needs {MIN_PLACES} to {EXPERTS} places, not {places}")
        self.count = places
        self.place = np.full(EXPERTS, -1, np.int64)  # of each expert
        self.expert = np.full(places, -1, np.int64)  # in each place
        self.used = np.zeros(places, np.int64)  # the step that last read it
        self.step = 0

    def passes(self, routed: NDArray[np.int64]) -> Iterator[tuple[list[int], list[int], NDArray[np.int32]]]:
        """``routed``: a step's experts, each once. Per pass: the experts to bring, their places, and the table of places
        for the kernels, which names this pass's experts and no other. The caller is through with a pass before the next."""
        if len(routed) == 0 or routed.min() < 0 or routed.max() >= EXPERTS or len(np.unique(routed)) != len(routed):
            raise ValueError("a step routes to distinct experts in 0..383")
        self.step += 1
        here = routed[self.place[routed] >= 0]
        missing = routed[self.place[routed] < 0]
        if len(routed) <= self.count:
            groups = [(here, missing)]
        else:
            nobody = routed[:0]
            groups = [(here, nobody)] if len(here) else []
            groups += [(nobody, missing[i : i + self.count]) for i in range(0, len(missing), self.count)]
        for stay, come in groups:
            self.used[self.place[stay]] = self.step
            free = np.ones(self.count, bool)
            free[self.place[stay]] = False
            candidates = np.flatnonzero(free)
            taken = candidates[np.argsort(self.used[candidates], kind="stable")][: len(come)]
            gone = self.expert[taken]
            self.place[gone[gone >= 0]] = -1
            self.expert[taken], self.place[come], self.used[taken] = come, taken, self.step
            table = np.full(EXPERTS, self.count, np.int32)
            now = np.concatenate((stay, come))
            table[now] = self.place[now]
            yield come.tolist(), taken.tolist(), table


class FetchedLayer:
    """The object at a layer's hook (gguf_moe.exl3_moe)."""

    def __init__(self, work: NativeWorkspace, records: Records, layer: int, places: int) -> None:
        self.work, self.records, self.layer = work, records, layer
        self.residents = Residents(places)
        self.bank = bank = Bank.empty(places, work.device)
        self.slot = torch.full((EXPERTS,), places, dtype=torch.int32, device=work.device)
        found = _Set(
            tuple(t.data_ptr() for t in bank.codes),
            tuple(t.data_ptr() for t in bank.scales),
            tuple(t.data_ptr() for t in bank.factors),
            self.slot.data_ptr(),
            places,
        )
        self.native = NativeExperts(work, (bank.block, *bank.factors, self.slot), found)
        self.fetched = 0  # records since the start

    def forward(self, x: Tensor, ids: Tensor, weights: Tensor) -> Tensor:
        check(x, ids, weights, self.work.device)
        out = torch.empty_like(x)
        if torch.cuda.is_current_stream_capturing():
            # The graph keeps these four where they are; a strong reference would keep them from its other layers.
            Segments.cut(partial(self.compute, *(weak_ref_tensor(t) for t in (x, ids, weights, out))))
        else:
            self.compute(x, ids, weights, out)
        return out

    def compute(self, x: Tensor, ids: Tensor, weights: Tensor, out: Tensor) -> None:
        routed = np.unique(ids.cpu().numpy()).astype(np.int64)  # waits for the cards
        side, wide = self.work.buffers(len(x))
        out.zero_()
        for experts, places, table in self.residents.passes(routed):
            if experts:
                self.records.bring(self.layer, experts, places, self.bank)
                self.fetched += len(experts)
            self.slot.copy_(torch.from_numpy(table))
            self.native.rows(x, ids, side, wide)
            self.native.add(ids, weights, wide, out, part=True)
