# SPDX-License-Identifier: Apache-2.0
"""Experts and rows for the card tests of csrc/v41ram, drawn by a seeded generator or real ones:

--store FILE    the file `store` of the program v41ram (mailbox.h). Else records drawn so that a row's values are about 1 and gate and up reach
                past their clamps.
--replay DIR    Lnn-4096.safetensors with x, ids and weights of 4,096 rows of layer nn. Else drawn rows.
--native LIB    exl3_native.so, whose launches serve when every expert is on the cards: its results are the truth, bit for bit. Else those of
                prompt.cu, other code for the same sums.
--libs DIR      v41ram_card.so and v41ram_prompt.so with their digests (csrc/v41ram/build_card.sh DIR 1 2 3 4 5) and fake.so.
"""

from __future__ import annotations

import argparse
import copy
import ctypes
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

import vllm.model_executor.layers.fused_moe.experts as experts

LAYERS, ROWS, TOP, HIDDEN, QUARTER, CARDS, EXPERTS = 40, 6, 6, 5120, 1280, 4, 384
CODES = (1152 * 2560, 5120 * 288)  # bytes of gate over up, of down; behind each its scales, up to twenty of a column in a word (scale_word.h)
SCALES = ((36, 160), (160, 18))  # tiles, scales of a column; a tile has 32 columns
WORDS = tuple(tiles * -(-pairs // 20) * 32 * 8 for tiles, pairs in SCALES)  # bytes
RECORD = sum(CODES) + sum(WORDS)
DOWN_AT = CODES[0] + WORDS[0]  # down's codes: 160 tiles of 36 groups of 256 bytes, two groups a block of 32 inner columns
FACTORS_AT = LAYERS * CARDS * EXPERTS * RECORD


def options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--libs", type=Path, required=True)
    for name in ("--store", "--replay", "--native"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[7])
    parser.add_argument("--tree", type=Path, help="a folder with another v41ram/ than the installed one, for a test before it is installed")


def use(tree: Path | None) -> None:
    if tree is not None:
        experts.__path__.insert(0, str(tree.resolve()))


def worded(scales: torch.Tensor) -> torch.Tensor:
    """[..., scales of a column, 32] bytes -> [..., stretches of twenty, 32] int64, as scale_word.h packs them."""
    out = []
    for some in scales.long().split(20, -2):
        least = some.amin(-2, keepdim=True)
        assert int((some - least).amax()) < 8
        shift = 4 + 3 * torch.arange(some.shape[-2], device=some.device)[:, None]
        out.append(((some - least) << shift).sum(-2) + least[..., 0, :] - 112)
    return torch.stack(out, -2)


def opened(words: torch.Tensor, count: int) -> torch.Tensor:
    """The way back: [..., stretches, 32] int64 -> [..., count, 32] bytes."""
    shift = 4 + 3 * torch.arange(20, device=words.device)[:, None]
    return (112 + (words & 15)[..., None, :] + ((words[..., None, :] >> shift) & 7)).flatten(-3, -2)[..., :count, :].byte()


class _Set(ctypes.Structure):
    """NativeSet of exl3_native.cu."""

    _fields_ = [("codes", ctypes.c_void_p * 2), ("scales", ctypes.c_void_p * 2), ("globals", ctypes.c_void_p * 2), ("slot", ctypes.c_void_p), ("count", ctypes.c_int)]


class Today:
    """The launches that serve when every expert is on the cards, for one layer's experts in four arrays."""

    def __init__(self, library: Path, records: torch.Tensor, factors: torch.Tensor, slot: torch.Tensor) -> None:
        self.lib = lib = ctypes.CDLL(str(library))
        v, i, pointer = ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Set)
        for call in (lib.exl3_native_side, lib.exl3_native_wide):
            call.argtypes, call.restype = [i], ctypes.c_size_t
        lib.exl3_native_rows.argtypes, lib.exl3_native_add.argtypes = [v, pointer, v, v, v, v, i], [v, pointer, v, v, v, v, i, i]
        n, at, self.arrays = len(records), 0, []
        for codes, words, (tiles, pairs) in zip(CODES, WORDS, SCALES, strict=True):  # these launches want a byte a scale
            self.arrays.append(records[:, at : at + codes].contiguous())
            at += codes
            self.arrays.append(opened(records[:, at : at + words].contiguous().view(torch.int64).view(n, tiles, -1, 32), pairs).contiguous())
            at += words
        self.factors, self.slot = factors.T.contiguous(), slot
        p = [t.data_ptr() for t in self.arrays]
        self.set = _Set((p[0], p[2]), (p[1], p[3]), (self.factors[0].data_ptr(), self.factors[1].data_ptr()), slot.data_ptr(), n)

    def rows(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """The routes' own results, FP16 [rows, 6, 5120]."""
        n = len(x)
        side = torch.empty(self.lib.exl3_native_side(n), dtype=torch.uint8, device="cuda")
        wide = torch.empty(self.lib.exl3_native_wide(n), dtype=torch.uint8, device="cuda")
        assert not self.lib.exl3_native_rows(torch.cuda.current_stream().cuda_stream, self.set, x.data_ptr(), ids.data_ptr(), side.data_ptr(), wide.data_ptr(), n)
        return wide[: n * TOP * HIDDEN * 2].view(torch.float16).view(n, TOP, HIDDEN)

    def add(self, ids: torch.Tensor, weights: torch.Tensor, wide: torch.Tensor, out: torch.Tensor, part: bool = False) -> None:
        assert not self.lib.exl3_native_add(torch.cuda.current_stream().cuda_stream, self.set, ids.data_ptr(), weights.data_ptr(), wide.data_ptr(), out.data_ptr(), len(out), part)


class Bank:
    """The experts of some layers for `cards` of the board, in one pool on one card in a drawn order, and rows of these layers."""

    def __init__(self, a: argparse.Namespace, cards: range, rows: int, spare: int = 7, few: bool = False, host: range | None = None) -> None:
        """`few`: only the experts that the rows want, for memcheck. `spare`: places that nobody has. `host`: these cards' records in the host's memory too."""
        use(a.tree)
        from vllm.model_executor.layers.fused_moe.experts.v41ram.arena import Arena

        self.options, self.cards = a, cards
        draw, n = torch.Generator().manual_seed(41), len(a.layers)
        if a.replay is None:
            among = 40 if few else EXPERTS  # so few that several rows share one
            self.ids = torch.stack([torch.stack([torch.randperm(among, generator=draw)[:TOP] for _ in range(rows)]) for _ in a.layers]).int().cuda()
            self.x = torch.randn((n, rows, HIDDEN), generator=draw).half().cuda()
            weights = torch.rand((n, rows, TOP), generator=draw)
            self.weights = (weights / weights.sum(2, keepdim=True) * 1.5).cuda()
        else:
            source = [load_file(a.replay / f"L{layer:02d}-4096.safetensors") for layer in a.layers]
            pick = torch.arange(rows) * (41 if rows < 4096 else 1) % 4096
            self.x, self.ids, self.weights = (torch.stack([s[name][pick] for s in source]).contiguous().cuda() for name in ("x", "ids", "weights"))
        self.used = [sorted(set(ids.flatten().tolist())) if few else list(range(EXPERTS)) for ids in self.ids]
        total = len(cards) * sum(map(len, self.used))
        #: [layer][card]: 384 records as they lie in the store, which the card can read over PCIe
        self.host = [{card: torch.empty((EXPERTS, RECORD), dtype=torch.uint8, pin_memory=True) for card in host} for _ in a.layers] if host else None
        self.arena = Arena(total + spare, torch.device("cuda", torch.cuda.current_device()))
        self.places = torch.full((n, CARDS, EXPERTS), self.arena.count, dtype=torch.int32)
        self.factors = torch.full((n, CARDS, EXPERTS, 2), float("nan"))
        order, taken = torch.randperm(self.arena.count, generator=draw), 0
        for i, layer in enumerate(a.layers):
            for card in cards:
                ids = self.used[i]
                mine = order[taken : taken + len(ids)]
                taken += len(ids)
                self.places[i, card, ids], self.factors[i, card, ids] = mine.int(), self._fill(layer, card, ids, mine, draw)
                for e, place in zip(ids, mine.tolist(), strict=True) if self.host and card in self.host[i] else ():
                    self.host[i][card][e].copy_(self.arena.places[place])
        self.places = self.places.cuda()
        torch.cuda.synchronize()
        print(f"bank: layers {a.layers}, cards {list(cards)}, {total} of {self.arena.count} places, {self.arena.nbytes / 2**30:.2f} GiB, "
              f"{'drawn' if a.store is None else 'real'} experts, {'drawn' if a.replay is None else 'real'} rows", flush=True)  # fmt: skip

    def _fill(self, layer: int, card: int, ids: list[int], places: torch.Tensor, draw: torch.Generator) -> torch.Tensor:
        """The records into their places; returns their factors."""
        store = self.options.store
        if store is not None:
            first = EXPERTS * (card + CARDS * layer)
            records = np.memmap(store, np.uint8, "r", first * RECORD, (EXPERTS, RECORD))
            factors = np.fromfile(store, np.float32, EXPERTS * 2, offset=FACTORS_AT + first * 8).reshape(EXPERTS, 2)
            for i in range(0, len(ids), 32):
                self.arena.places[places[i : i + 32].cuda()] = torch.from_numpy(records[ids[i : i + 32]]).cuda()
            return torch.from_numpy(factors[ids])
        on_card = torch.Generator("cuda").manual_seed(layer * CARDS + card)
        for i in range(0, len(ids), 32):
            some = places[i : i + 32].cuda()
            parts = []
            for codes, shape, low in zip(CODES, SCALES, (120, 115), strict=True):
                parts.append(torch.randint(256, (len(some), codes), dtype=torch.uint8, device="cuda", generator=on_card))
                scales = torch.randint(low, low + 6, (len(some), *shape, 32), dtype=torch.uint8, device="cuda", generator=on_card)
                parts.append(worded(scales).contiguous().view(torch.uint8).view(len(some), -1))
            self.arena.places[some] = torch.cat(parts, 1)
        return torch.rand((len(ids), 2), generator=draw) * 0.7 + 0.7

    def card(self, card: int):
        """The pool as one card of the board sees it: its own table, its own factors. No expert has a place yet."""
        arena = copy.copy(self.arena)
        arena.table = torch.full_like(self.arena.table, arena.count)
        arena.factors = self.factors[torch.arange(LAYERS) % len(self.factors), card].cuda()
        arena.pointers = type(self.arena.pointers)(arena.base, arena.table.data_ptr(), arena.factors.data_ptr(), arena.count)
        return arena

    def today(self, i: int, card: int) -> Today:
        ids = torch.tensor(self.used[i])
        slot = torch.full((EXPERTS,), 1 << 20, dtype=torch.int32)
        slot[ids] = torch.arange(len(ids), dtype=torch.int32)
        return Today(self.options.native, self.arena.places[self.places[i, card, ids.cuda()].long()], self.factors[i, card, ids].cuda(), slot.cuda())

    def prompt(self, card: int):
        from vllm.model_executor.layers.fused_moe.experts.v41ram import (
            bind,
            prompt_rows,
        )

        return prompt_rows.PromptRows(self.card(card), bind.PromptLibrary(self.options.libs / "v41ram_prompt.so"))

    def results(self) -> torch.Tensor:
        """Every route's own result on every card, FP16 [layers, 4, rows, 6, 5120]."""
        n, rows = self.x.shape[:2]
        out = torch.full((n, CARDS, rows, TOP, HIDDEN), float("nan"), dtype=torch.float16, device="cuda")
        for i in range(n):
            for card in self.cards:
                if self.options.native is not None:
                    today = self.today(i, card)
                    for at in range(0, rows, ROWS):
                        out[i, card, at : at + ROWS] = today.rows(self.x[i, at : at + ROWS], self.ids[i, at : at + ROWS])
                    continue
                work = self.prompt(card)
                for j in range(TOP):  # a route alone, times 1: its result as it is
                    one = torch.zeros((rows, TOP), device="cuda")
                    one[:, j] = 1
                    out[i, card, :, j] = work.part(i, self.x[i], self.ids[i], one, table=self.places[i, card])
        return out

    def partial(self, blocks: int) -> torch.Tensor:
        """The same for the first `blocks` of the 18 blocks of 32 inner columns alone: the others' down codes are 0 meanwhile, which stands for 0."""
        others = self.arena.places[:, DOWN_AT : DOWN_AT + CODES[1]].view(self.arena.count, 160, 36, 256)[:, :, 2 * blocks :]
        kept = others.clone()
        others.zero_()
        out = self.results()
        others.copy_(kept)
        return out


def elapsed(run, times: int) -> float:
    """Milliseconds of one, by the card's own clock."""
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(times):
        run()
    last.record()
    torch.cuda.synchronize()
    return first.elapsed_time(last) / times


def summed(here: torch.Tensor, weights: torch.Tensor, results: torch.Tensor) -> torch.Tensor:
    """[..., 6], [..., 6], [..., 6, 5120] -> FP32: the routes that are here in their order, one fused multiply-add each (the product is exact in FP64)."""
    s = torch.zeros((*here.shape[:-1], HIDDEN), dtype=torch.float32, device="cuda")
    for j in range(TOP):
        s = torch.where(here[..., j, None], (weights[..., j, None].double() * results[..., j, :].double() + s.double()).float(), s)
    return s
