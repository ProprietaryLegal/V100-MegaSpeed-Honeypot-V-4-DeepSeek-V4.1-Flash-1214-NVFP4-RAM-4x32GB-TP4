#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The launches of a round (csrc/v41ram/card.cu) on V100s, with fake.cpp's thread in the processor's place. One card, or four with --board.

test_round.py --libs DIR [--rounds N] [--broken 1 2 3 4 5 9 10 11] [--shares K...] [--time] [--few] [--board] and the options of bank.py.
As a pytest: V41RAM_LIBS=DIR.

One captured graph is a round of forty layers of six rows; before a replay each layer gets other rows and another table of what the cards hold:
every expert, all but one, all but a few, half, none.
  truth   the routes' results by other launches (bank.py) from the same records, summed as the card must sum them: the routes that are here in
          FP32 in their order, then the processor's quarter of the columns, one rounding. Every bit must be the same.
  drafts  in every round some of rows 1 to 5 are drafts that were given up (live_rows.py): row 0's experts, nothing asked, a sum of 0. In one round
          of five the same words stand in a prompt's rows, which all count.
  asks    fake.cpp compares every word that the cards write with what must come.
  Seen    the routes of each layer's rows that count and the round's number, read by the host after the round.
  Guess   that there is one in every layer, for the next, and names no expert that is here (test_guess.py looks at the names).
--shares: in place of all that, rounds in which the cards compute the first K of 18 blocks of inner columns of every expert they do not hold, from
the host's memory; the truth is the same launches on records whose other down codes are 0 (18: the whole expert). 19: as many of each expert as
the table says that came with the last answer (share.h); the test sends another one, drawn, with every answer and divides by its own code.
--broken 8 12 13 14: a card that computes one block less than the ask says, that keeps an old table, takes one too early, divides in another order.
The second and the third K leave a guess's first name, or its first two, without a share. With --time how long the experts' three launches take by
K and by the number of experts away. With --board the first K, or none.
One card plays all four of a board, one after the other. --board: four cards, a process and a graph each, with one box between them; every process
draws the same rounds. Each broken build (BREAK in card.cu) must be caught, else FAIL. --time: one card alone, a layer that asks nothing, with a guess
and without, today's launches (--native), a layer that asks and is answered at once or after a while. --few: one layer's experts, only those the test
touches, for memcheck.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import os
import random
import statistics
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import (  # noqa: E402
    CARDS,
    EXPERTS,
    HIDDEN,
    LAYERS,
    QUARTER,
    ROWS,
    TOP,
    Bank,
    elapsed,
    options,
    summed,
)

TURN = np.dtype([("x", "u8"), ("ids", "u8"), ("weights", "u8"), ("answer", "u8"), ("routes", "u8"), ("layer", "u4"), ("rows", "u4"), ("hold", "u4"),
                 ("kind", "u4"), ("divided", "u4"), ("blocks", "u1", 36), ("table", "u1", 12)], align=True)  # as C lays it out  # fmt: skip
SEEN = np.dtype([("expert", "u2", 36), ("rows", "u4"), ("round", "u4"), ("pad", "V48")])
GUESS = np.dtype([("layer", "u2"), ("experts", "u2"), ("expert", "u2", 8), ("above", "f4", 8), ("number", "u4"), ("pad", "V8")])
DEAD = 129279
PARTS, LEARNED, KINDS = 18, 19, 12  # blocks of a record; the table says how many; its entries


class Fake:
    """fake.cpp: the thread in the processor's place, and the box it makes. `cards`: whose bells it waits for."""

    def __init__(self, library: Path, box: Path, cards: int) -> None:
        self.lib = lib = ctypes.CDLL(str(library))
        p = ctypes.c_void_p
        lib.fake_box_bytes.restype = lib.fake_turn_bytes.restype = ctypes.c_size_t
        if TURN.itemsize != lib.fake_turn_bytes():
            raise ValueError(f"a turn has {TURN.itemsize} bytes here and {lib.fake_turn_bytes()} in fake.cpp")
        lib.fake_new.argtypes, lib.fake_new.restype = [p, ctypes.c_uint], p
        lib.fake_round.argtypes, lib.fake_round.restype = [p, p, ctypes.c_int], None
        lib.fake_wait.argtypes, lib.fake_wait.restype = [p], ctypes.c_char_p
        lib.fake_between_us.argtypes, lib.fake_between_us.restype = [p], ctypes.c_double
        lib.fake_seen_at.argtypes, lib.fake_seen_at.restype = [ctypes.c_uint32], ctypes.c_size_t
        lib.fake_ahead_at.restype = ctypes.c_size_t
        lib.fake_free.argtypes, lib.fake_free.restype = [p], None
        self.path, self.size, self.cards, self.this = box, lib.fake_box_bytes(), cards, None
        with box.open("xb") as f:
            f.truncate(self.size)

    def start(self, box) -> None:
        self.this = self.lib.fake_new(box.bytes.data_ptr(), self.cards)

    def round(self, turns: np.ndarray) -> None:
        self.turns = turns
        self.lib.fake_round(self.this, turns.ctypes.data, len(turns))

    def wait(self) -> str:
        said = self.lib.fake_wait(self.this)
        return "" if said is None else said.decode()

    def stop(self) -> None:
        self.lib.fake_free(self.this)


class Different(Exception):
    pass


def drawn_routers(x: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Forty layers' gates and biases; their scores' softplus is of size 1."""
    draw, spread = torch.Generator("cuda").manual_seed(5), 3 / float(x.float().norm(dim=-1).mean())
    return [((torch.randn((EXPERTS, HIDDEN), generator=draw, device="cuda") * spread).bfloat16(), torch.randn(EXPERTS, generator=draw, device="cuda") * 0.2) for _ in range(LAYERS)]


class Run:
    """Forty layers in one graph, for `cards` of the board. `fake`: None in the processes of a board that do not run it; `meet`: where its processes wait for each other."""

    def __init__(
        self, bank: Bank, results: torch.Tensor, library: Path, box: Path, cards: range, fake: Fake | None, rows: int = ROWS, meet=lambda: None, guess: bool = True,
        blocks: int = 0, partial: dict[int, torch.Tensor] | None = None, alone: int = 0,
    ) -> None:  # fmt: skip
        """`blocks`: the cards' share; `partial`: the routes' results by the blocks computed; `alone`: how many of a guess's names are left without one."""
        from vllm.model_executor.kernels.v41choose6_bind import Live
        from vllm.model_executor.layers.fused_moe.experts.v41ram import bind
        from vllm.model_executor.layers.fused_moe.experts.v41ram import round as types

        self.bank, self.results, self.fake, self.cards, self.rows, self.number, self.meet = bank, results, fake, cards, rows, 0, meet
        self.live, self.given_up = Live(torch.zeros(ROWS, dtype=torch.int32, device="cuda"), torch.ones(1, dtype=torch.int32, device="cuda"), DEAD), 0.3
        lib = bind.CardLibrary(library)
        self.box = types.Box(box, lib.box_bytes())
        if fake is not None:
            fake.start(self.box)
        self.arenas = [bank.card(c) for c in cards]
        routers = [types.Router(*r) for r in drawn_routers(bank.x)] if guess else None
        self.guesses, self.blocks, self.partial = guess, blocks, partial or {}
        self.dice, self.table = np.random.default_rng(41), np.zeros(KINDS, np.uint8)  # the table: as the cards have it before the next round
        share = {c: types.Share(blocks, lambda layer, c=c: bank.host[layer % len(bank.x)][c].data_ptr(), alone) if blocks else None for c in cards}
        self.rounds = [types.Round(arena, self.box, c, lib, routers=routers, share=share[c]) for arena, c in zip(self.arenas, cards, strict=True)]
        # A card of its own with a box of its own, which only guesses: whose names a round must leave alone (test_guess.py looks at the names).
        self.own = torch.zeros(lib.box_bytes() + 4096, dtype=torch.uint8).pin_memory()
        scout = SimpleNamespace(ptr=self.own.data_ptr() + -self.own.data_ptr() % 4096, head=self.box.head)
        self.scout = types.Round(self.arenas[0], scout, 0, lib, routers=routers, share=share[cards[0]]) if alone else None
        self.phys = torch.arange(LAYERS, device="cuda") % len(bank.x)
        self.held = tuple(torch.zeros((LAYERS, rows, *t.shape[2:]), dtype=t.dtype, device="cuda") for t in (bank.x, bank.ids, bank.weights))
        self.host = tuple(torch.empty_like(t, device="cpu").pin_memory() for t in (*self.held, self.held[0]))
        self.left = self.unequal = 0  # layers whose ask left an expert to the processor alone; in which two experts' shares differed
        self.graph, self.outs = torch.cuda.CUDAGraph(), []
        with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
            for i in range(LAYERS):
                given = tuple(t[i] for t in self.held)
                layers = [r.layer(i) for r in self.rounds]
                for layer in layers:
                    layer.begin(*given, self.live)
                self.outs.append([layer.forward(*given) for layer in layers])
        meet()

    def _alone(self, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Which routes go to an expert that the guess of the layer before named first. [40, rows, 6]"""
        if self.scout is None:
            return ids < 0
        at, said = self.scout.lib.desk_alone(), []
        for i in range(LAYERS - 1):
            self.scout.layer(i).begin(x[i], ids[i], weights[i], self.live)
            self.scout.beside.synchronize()
            said.append(self.scout.desk[at + (i + 1) % 2 * 16 :][:16].view(torch.int32).clone())  # layer, how many, the experts
        told = torch.stack(said)
        names = torch.where(torch.arange(2, device="cuda") < told[:, 1:2], told[:, 2:], -1)
        return torch.cat((torch.full((1, 2), -1, device="cuda"), names))[:, None, None].eq(ids[..., None]).any(-1)

    def _divided(self, i: int, shared: np.ndarray, ids: np.ndarray, table: np.ndarray) -> tuple[int, int, np.ndarray]:
        """Layer i, the routes whose expert is shared and all routes' experts: the turn's kind, how many experts, the cards' blocks of every route's."""
        blocks, routes_of = np.zeros(ROWS * TOP, np.uint8), dict[int, list[int]]()
        for route in np.flatnonzero(shared[i]) if self.blocks else ():
            routes_of.setdefault(int(ids[i, route]), []).append(int(route))
        if self.blocks != LEARNED or not routes_of:
            blocks[[r for routes in routes_of.values() for r in routes]] = self.blocks
            return KINDS, len(routes_of), blocks
        n, routes = len(routes_of), sum(map(len, routes_of.values()))
        kind = (0, 1, 2, 3, 4, 4, 5)[min(n, 7) - 1] + (6 if routes > n else 0)
        left = (int(table[kind]) * n + 1) // 4
        for _, mine in sorted(routes_of.items(), key=lambda e: (-len(e[1]), e[1][0])):
            blocks[mine] = min(left, PARTS)
            left -= min(left, PARTS)
        self.unequal += len(set(blocks[np.flatnonzero(shared[i])].tolist())) > 1
        return kind, n, blocks

    def round(self, gone_of, hold, again: int = 1) -> None:
        """New rows, new tables, `again` replays, everything compared. `gone_of(ids)`: [40, 384], which experts no card holds."""
        b = self.bank
        pick, phys = torch.randint(b.x.shape[1], (LAYERS, self.rows), device="cuda"), self.phys[:, None]
        for held, source in zip(self.held, (b.x, b.ids, b.weights), strict=True):
            held.copy_(source[phys, pick])
        x, ids, weights = self.held
        named, drafts = torch.rand(self.rows, device="cuda") < self.given_up, bool(torch.rand((), device="cuda") < 0.8)
        self.live.tokens[: self.rows], self.live.drafts[:] = torch.where(named, DEAD, 7).int(), int(drafts)  # row 0 may carry the word too, and counts
        counts = ~named | (torch.arange(self.rows, device="cuda") == 0) | (not drafts)
        ids[:, ~counts], weights[:, ~counts] = ids[:, :1].clone(), weights[:, :1].clone()  # as the router leaves them
        gone = gone_of(ids)
        for arena, card in zip(self.arenas, self.cards, strict=True):
            arena.table[:, :EXPERTS] = torch.where(gone, arena.count, b.places[self.phys, card])
        has, counting = ~gone.gather(1, ids.flatten(1).long()).view(ids.shape), counts[None, :, None]
        here, away = has & counting, ~has & counting
        answer = sum((weights.double()[..., None] * self.results[phys, card, pick].double()).masked_fill(~away[..., None], 0.0).sum(2) for card in range(CARDS)).half()
        asks, whole = away.flatten(1).any(1), away & self._alone(x, ids, weights)
        for host, t in zip(self.host, (x, ids, weights, answer), strict=True):
            host.copy_(t)
        bits = ((away.flatten(1).long() << torch.arange(self.rows * TOP, device="cuda")).sum(1)).tolist()
        asking, left = [i for i, b_ in enumerate(bits) if b_], whole.flatten(1).any(1).tolist()
        # With every answer goes another table, and the layer that asks next divides by it. A round that comes again must find the table it found.
        tables = self.dice.integers(0, 4 * PARTS, (len(asking), KINDS), np.uint8, endpoint=True)
        shared, routed, table, division = (away & ~whole).flatten(1).cpu().numpy(), self.host[1].flatten(1).numpy(), self.table, {}
        for told, i in zip(tables, asking, strict=True):
            division[i], table = self._divided(i, shared, routed, table), told
        blocks = torch.zeros((LAYERS, self.rows * TOP), dtype=torch.int64, device="cuda")
        for i, (_, _, of_route) in division.items():
            blocks[i] = torch.from_numpy(of_route[: self.rows * TOP].astype(np.int64)).cuda()
        blocks, want = blocks.view(ids.shape), []
        for card in self.cards:
            result = self.results[phys, card, pick]
            for n in set(blocks.unique().tolist()) - {0}:  # a part of an expert that is not here
                result = torch.where((blocks == n)[..., None], self.partial[n][phys, card, pick], result)
            s = summed(here | (blocks > 0), weights, result)
            own = slice(card * QUARTER, card * QUARTER + QUARTER)
            s[..., own] = torch.where(asks[:, None, None], s[..., own] + answer[..., own].float(), s[..., own])
            want.append(s.half())
        for time in range(again):
            turns = np.zeros(len(asking), TURN)
            for t, i, told in zip(turns, asking, tables, strict=True):
                t["x"], t["ids"], t["weights"], t["answer"] = (h[i].data_ptr() for h in self.host)
                t["routes"], t["layer"], t["rows"], t["hold"], (t["kind"], t["divided"], t["blocks"]) = bits[i], i, self.rows, hold(), division[i]
                t["table"] = told if time == again - 1 or i != asking[-1] else self.table
                self.left += left[i]
            for out in self.outs:
                for o in out:
                    o.fill_(float("nan"))
            torch.cuda.synchronize()
            self.meet()
            if self.fake is not None:
                self.fake.round(turns)
            self.graph.replay()
            torch.cuda.synchronize()
            self.number += 1
            self.meet()
            said = "" if self.fake is None else self.fake.wait()
            if said:  # first: a program that finds an ask wrong answers no more, and then the cards give up
                raise Different(f"round {self.number}: the ask: {said}")
            for r in self.rounds:
                r.check()
            self._compare(want, bits, ids[:, counts])
        if asking:
            self.table = tables[-1]

    def _compare(self, want: list[torch.Tensor], bits: list[int], ids: torch.Tensor) -> None:
        """`ids`: of the rows that count."""
        for k, card in enumerate(self.cards):
            got = torch.stack([out[k] for out in self.outs])
            wrong = (got.view(torch.int16) != want[k].view(torch.int16)).flatten(1).sum(1)
            if int(wrong.sum()):
                raise Different(f"round {self.number}, card {card}: values differ in layers {[(i, int(v), bin(bits[i]).count('1')) for i, v in enumerate(wrong.tolist()) if v][:6]} (layer, values, routes away)")
        if self.fake is None:
            return
        n = self.number
        if self.guesses and 0 in self.cards:
            said, last = self.box.bytes[self.fake.lib.fake_ahead_at() :][: GUESS.itemsize].numpy().view(GUESS)[0], LAYERS - 1  # the last guess of a round
            if (int(said["number"]), int(said["layer"])) != (n * last, last):
                raise Different(f"round {n}: guess {said['number']} for layer {said['layer']}, not {n * last} for {last}")
            named = torch.from_numpy(said["expert"][: said["experts"]].astype(np.int64)).cuda()
            if bool((self.arenas[0].table[last, named] != self.arenas[0].count).any()):  # all cards hold the same experts
                raise Different(f"round {n}: the guess names an expert that is here")
        if 0 in self.cards:
            at = self.fake.lib.fake_seen_at(n)
            seen = self.box.bytes[at : at + LAYERS * SEEN.itemsize].numpy().view(SEEN)
            rows = ids.shape[1]
            if not ((seen["rows"] == rows).all() and (seen["expert"][:, : rows * TOP] == ids.flatten(1).cpu().numpy()).all() and (seen["round"] == n).all()):
                raise Different(f"round {n}: Seen is not what the routes were (rounds {sorted(set(seen['round'].tolist()))})")


def drawn(kind: str | None = None):
    """Which experts the cards do not hold: a kind for each layer, drawn or given."""

    def gone_of(ids: torch.Tensor) -> torch.Tensor:
        flat = ids.flatten(1).long()
        chance = torch.rand((LAYERS, EXPERTS), device="cuda")
        one = torch.zeros_like(chance, dtype=torch.bool).scatter_(1, flat.gather(1, torch.randint(flat.shape[1], (LAYERS, 1), device="cuda")), True)
        kinds = {"none": one & False, "one": one, "few": chance < 0.12, "half": chance < 0.5, "all": one | True}
        if kind:
            return kinds[kind]
        which = torch.randint(len(kinds), (LAYERS,), device="cuda")
        return torch.stack(tuple(kinds.values()))[which, torch.arange(LAYERS, device="cuda")]

    return gone_of


def a_while() -> int:
    return random.choice((0, 0, 0, 5_000, 60_000))


def times(bank: Bank, results: torch.Tensor, folder: Path) -> None:
    """One card alone, card 3: a round of forty equal layers."""
    a, last = bank.options, len(bank.x) - 1
    runs = {}
    for name, guess in (("the pool", False), ("with a guess", True)):
        fake = Fake(a.libs / "fake.so", folder / name.replace(" ", "-"), 1 << 3)
        runs[name] = run = Run(bank, results, a.libs / "v41ram_card.so", fake.path, range(3, 4), fake, guess=guess)
        run.phys[:], run.given_up = last, 0
        run.arenas[0].factors.copy_(bank.factors[last, 3].cuda().expand_as(run.arenas[0].factors))
        for _ in range(3):
            run.round(drawn("none"), lambda: 0)
    graphs = {name: run.graph for name, run in runs.items()}
    if a.native is not None:
        old, graphs["today"], held = bank.today(last, 3), torch.cuda.CUDAGraph(), runs["the pool"].held
        with torch.cuda.graph(graphs["today"], stream=torch.cuda.current_stream()):
            for i in range(LAYERS):
                x, ids, weights = (t[i] for t in held)
                old.add(ids, weights, old.rows(x, ids), torch.empty_like(x))
    quiet: dict[str, list[float]] = {name: [] for name in graphs}
    for i in range(10):
        for name in sorted(graphs, reverse=bool(i % 2)):
            quiet[name].append(elapsed(graphs[name].replay, 20))
    print("time a layer, every expert here:", ", ".join(f"{name} {statistics.median(ms) * 1000 / LAYERS:.1f} us" for name, ms in quiet.items()), flush=True)
    for run in runs.values():
        run.number += 200
    for kind in ("one", "few", "all"):
        for hold in (0, 100_000, 300_000):
            said = []
            for name, run in runs.items():
                ms, fake = [], run.fake
                for _ in range(6):
                    run.round(drawn(kind), lambda hold=hold: hold)  # rows and tables; then the same round again under the clock
                    fake.round(fake.turns)
                    ms.append(elapsed(run.graph.replay, 1))
                    run.number += 1
                    if wrong := fake.wait():
                        raise Different(wrong)
                said.append(f"{name} {statistics.median(ms) * 1000 / LAYERS:.1f} us ({min(ms) * 25:.1f} to {max(ms) * 25:.1f})")
            print(f"time a layer, away: {kind}, answered after {hold // 1000} us: {', '.join(said)}", flush=True)
    for name, run in runs.items():
        print(f"{name}: {run.fake.lib.fake_between_us(run.fake.this):.1f} us from an answer to the next layer's bell, the mean of all")
        run.fake.stop()


def alone(a: argparse.Namespace, folder: Path) -> list[str]:
    """One card in the place of four."""
    bank = Bank(a, range(CARDS), 12 if a.few else 96, few=a.few)
    results, failed, good = bank.results(), [], a.libs / "v41ram_card.so"

    def run_of(name: str, library: Path, rows: int = ROWS) -> Run:
        fake = Fake(a.libs / "fake.so", folder / name, 15)
        return Run(bank, results, library, fake.path, range(CARDS), fake, rows)

    run = run_of("good", good)
    try:
        for kind in ("none", "one", "few", "half", "all"):
            run.round(drawn(kind), lambda: 0)
            print(f"every layer, away: {kind}: the same bits", flush=True)
        for _ in range(a.rounds):
            run.round(drawn(), a_while)
        print(f"{run.number} rounds of {LAYERS} layers on four cards: every bit, every word of the asks, Seen", flush=True)
        for rows in range(1, ROWS):
            few = run_of(f"rows{rows}", good, rows)
            for _ in range(min(20, a.rounds)):
                few.round(drawn(), lambda: 0)
            few.fake.stop()
        print(f"1 to 5 rows: {min(20, a.rounds)} rounds each, the same", flush=True)
    except Different as e:
        failed.append(str(e))
    run.fake.stop()
    if 3 in a.broken and bank.arena.nbytes < 5 << 30:
        raise ValueError("a 32-bit address must stay inside the pool: broken build 3 needs one of 5 GiB")
    for b in a.broken:
        broken = run_of(f"b{b}", a.libs / "broken" / f"b{b}.so")
        try:
            for _ in range(300):
                broken.round(drawn(), lambda: 20_000)
            failed.append(f"broken build {b} never caught")
        except (Different, RuntimeError) as e:
            print(f"broken build {b} caught: {e}"[:260], flush=True)
        broken.fake.stop()
    if a.time and not failed:
        times(bank, results, folder)
    return failed


def shares(a: argparse.Namespace, folder: Path) -> list[str]:
    """One card in the place of four: every bit with a share, and how long the share takes."""
    bank = Bank(a, range(CARDS), 12 if a.few else 96, few=a.few, host=range(CARDS))
    results, failed, partial = bank.results(), [], functools.cache(bank.partial)

    def run_of(name: str, library: Path, blocks: int, alone: int = 0) -> Run:
        fake = Fake(a.libs / "fake.so", folder / name, 15)
        return Run(bank, results, library, fake.path, range(CARDS), fake, blocks=blocks, partial={n: partial(n) for n in parts_of(blocks)}, alone=alone)

    for n, blocks in enumerate(a.shares):
        run = run_of(f"share{blocks}", a.libs / "v41ram_card.so", blocks, n % 3)
        try:
            for kind in ("none", "one", "few", "half", "all"):
                run.round(drawn(kind), lambda: 0)
            for _ in range(a.rounds):
                run.round(drawn(), a_while)
            print(f"share {'by the table' if blocks == LEARNED else blocks} of 18: {run.number} rounds of {LAYERS} layers on four cards: every bit, every word of the asks, Seen; "
                  f"{n % 3} names of a guess may go without a share, {run.left} layers left one; in {run.unequal} the experts' shares differed", flush=True)  # fmt: skip
        except Different as e:
            failed.append(f"share {blocks}: {e}")
        run.fake.stop()
    for b in a.broken:
        broken = run_of(f"b{b}", a.libs / "broken" / f"b{b}.so", a.shares[-1])
        try:
            for _ in range(50):
                broken.round(drawn(), lambda: 0)
            failed.append(f"broken build {b} never caught")
        except Different as e:
            print(f"broken build {b} caught: {e}"[:260], flush=True)
        broken.fake.stop()
    if a.time and not failed:
        share_times(bank)
    return failed


def parts_of(blocks: int) -> range:
    """How many blocks of an expert the cards may compute with this share."""
    return range(1, PARTS + 1) if blocks == LEARNED else range(blocks, blocks + 1) if blocks else range(0)


def share_times(bank: Bank) -> None:
    """The experts' three launches alone, eager, card 3: n experts away, one row, the rest here."""
    from vllm.model_executor.layers.fused_moe.experts.v41ram import bind
    from vllm.model_executor.layers.fused_moe.experts.v41ram import round as types

    lib = bind.CardLibrary(bank.options.libs / "v41ram_card.so")
    arena, box = bank.card(3), torch.zeros(lib.box_bytes() + 4096, dtype=torch.uint8).pin_memory()
    at = -box.data_ptr() % 4096
    held = SimpleNamespace(ptr=box.data_ptr() + at, head=SimpleNamespace(most_share=18))
    x, ids, weights = (t[0, :ROWS].contiguous() for t in (bank.x, bank.ids, bank.weights))
    for blocks in (0, 1, 2, 3, 4, 5, 6, 8):
        said = []
        for n in (1, 2, 3, 6):
            work = types.Round(arena, held, 3, lib, share=types.Share(blocks, lambda layer: bank.host[0][3].data_ptr()) if blocks else None)
            layer = work.layer(0)
            arena.table[0, :EXPERTS] = bank.places[0, 3]
            for route in range(n):  # one row's, so each expert has one row, or more if the rows share it
                arena.table[0, int(ids[0, route])] = arena.count
            layer.begin(x, ids, weights, None)
            layer._begun = None

            def rows(work=work, layer=layer) -> None:
                stream = torch.cuda.current_stream().cuda_stream
                assert not work.lib.rows(stream, arena.pointers, work.desk.data_ptr(), layer.records, x.data_ptr(), work.side.data_ptr(), work.wide.data_ptr(), ROWS)

            rows()
            said.append(f"{n}: {statistics.median(elapsed(rows, 20) for _ in range(5)) * 1000:.0f} us")
        print(f"up, act, down with a share of {blocks} blocks, by how many experts are away: {', '.join(said)}", flush=True)


def one_of_four(card: int, a: argparse.Namespace, folder: str, barrier, said) -> None:
    torch.cuda.set_device(card)
    torch.manual_seed(41), torch.cuda.manual_seed(41), random.seed(41)
    with torch.cuda.stream(torch.cuda.Stream()):
        blocks = a.shares[0] if a.shares else 0
        bank = Bank(a, range(CARDS), 48, host=range(card, card + 1) if blocks else None)
        results, box, partial = bank.results(), Path(folder) / "box", {n: bank.partial(n) for n in parts_of(blocks)}
        fake = Fake(a.libs / "fake.so", box, 15) if card == 0 else None
        barrier.wait(120)
        run = Run(bank, results, a.libs / "v41ram_card.so", box, range(card, card + 1), fake, meet=lambda: barrier.wait(60), blocks=blocks, partial=partial)
        try:
            for kind in ("none", "one", "few", "half", "all"):
                run.round(drawn(kind), lambda: 0)
            while run.number < a.rounds:
                run.round(drawn(), a_while, again=4)
            said.put((card, f"{run.number} rounds", True))
        except (Different, RuntimeError) as e:
            said.put((card, str(e), False))
            barrier.abort()
            raise
        if fake is not None:
            fake.stop()


def board(a: argparse.Namespace, folder: Path) -> list[str]:
    context = mp.get_context("spawn")
    said, barrier = context.Queue(), context.Barrier(CARDS)  # both live here until the processes have them
    began = mp.spawn(one_of_four, (a, str(folder), barrier, said), nprocs=CARDS, join=False)
    try:
        while not began.join():
            pass
    except mp.ProcessRaisedException as e:
        words = [said.get() for _ in range(said.qsize())]
        return [f"card {card}: {what}" for card, what, good in words if not good] or [str(e)[-1500:]]
    words = sorted(said.get() for _ in range(CARDS))
    print(*(f"card {card}: {what}: every bit" + (", every word of the asks, Seen" if card == 0 else "") for card, what, _ in words), sep="\n", flush=True)
    return []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--shares", nargs="+", type=int, default=[])
    p.add_argument("--broken", nargs="+", type=int, default=[], help="1 to 5, 9 to 11; with --shares 8, and with 19 as the last of them 12 to 14; 6 and 7 are test_guess.py's")
    for flag in ("--time", "--few", "--board"):
        p.add_argument(flag, action="store_true")
    a = p.parse_args(argv)
    if any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(CARDS if a.board else 1)):
        raise RuntimeError("needs V100s")
    with tempfile.TemporaryDirectory(prefix="v41ram-test-", dir="/dev/shm") as folder:
        if a.board:
            failed = board(a, Path(folder))
        else:
            torch.manual_seed(41), random.seed(41)
            with torch.cuda.stream(torch.cuda.Stream()):
                failed = shares(a, Path(folder)) if a.shares else alone(a, Path(folder))
    print(*failed, sep="\n")
    print("FAIL" if failed else "PASS", flush=True)
    return bool(failed)


@pytest.mark.skipif(not os.environ.get("V41RAM_LIBS") or not torch.cuda.is_available(), reason="needs a V100 and V41RAM_LIBS, the folder that build_card.sh has filled")
def test_a_round_on_one_card() -> None:
    assert main(["--libs", os.environ["V41RAM_LIBS"], "--rounds", "50", "--broken", "1", "2", "3", "4", "5", "9", "10", "11"]) == 0


if __name__ == "__main__":
    sys.exit(main())
