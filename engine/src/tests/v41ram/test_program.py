#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The cards' launches and the program v41ram together, on four cards: a round's routed experts as a server computes them.

test_program.py --program FILE --lane WORDS --store FILE --replay DIR --libs DIR [--layers 10 11 ...] [--shares 4 5 6] [--cases N] [--broken 8] [--time]
--program: what csrc/v41ram/build.sh makes; --lane: its own words, as behind v41ram's --lane; --store: its file, whole. As a pytest: the same in
V41RAM_PROGRAM, V41RAM_LANE, V41RAM_STORE, V41RAM_REPLAY and V41RAM_LIBS.

A captured graph is a round: neighbouring layers one behind the other, six rows of captured text that follow each other. Of the experts that the
rows ask, the cards hold all, all but a few as in a chat, or none. The program computes the others from the store: whole, or what the cards'
share leaves of them, and whole again those that a guess has named before.
  truth   every expert opened from its record into FP64 and computed there; the four cards' parts are added.
  rule    a row's error is the 2-norm of what it is off over that of the truth. With any share the largest of all rows is at most a tenth above
          the largest with every expert on the cards. --broken 8, cards that compute one block less than their ask says, must break the rule.
A share of 19: as many blocks of each expert as the program says, which learns it in passing (share.h, learned.h).
--time: microseconds a layer when 1, 2, 3, 6 or 12 experts are away in every layer, and as in a chat, by the share, the four cards at once.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import (  # noqa: E402
    CARDS,
    CODES,
    EXPERTS,
    HIDDEN,
    LAYERS,
    RECORD,
    ROWS,
    SCALES,
    TOP,
    WORDS,
    elapsed,
    opened,
    options,
    use,
    worded,
)

ROUTES = ROWS * TOP
LEARNED = 19
# How many experts a layer misses in a round of a chat whose experts the cards follow, a third of all on them: in so many of a hundred layers.
MISSES = (8, 17, 21, 18, 14, 9, 6, 4, 3)
E2M1 = (0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6)


def values(record: torch.Tensor, at: int, which: int) -> torch.Tensor:
    """A matrix of a record in FP64, [columns, K] without the expert's own factor: gate over up (0) or down (1)."""
    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        QpnFragmentOrder,
        _fragment_tables,
    )

    (tiles, pairs), codes, words = SCALES[which], CODES[which], WORDS[which]
    column, k, scale_column = _fragment_tables(QpnFragmentOrder.M8N8K4, record.device)
    assert torch.equal(column[:, 0], scale_column)
    lanes = record[at : at + codes].view(tiles, 2 * pairs, 32, 8)
    nibbles = torch.stack((lanes & 15, lanes >> 4), -1).view(tiles, pairs, 2, 32, 16)
    scales = opened(record[at + codes : at + codes + words].contiguous().view(torch.int64).view(tiles, -1, 32), pairs)
    value = torch.tensor(E2M1, dtype=torch.float64, device=record.device)[nibbles.long()] * torch.exp2(scales.double() - 127)[:, :, None, :, None]
    by_lane = value.view(tiles, 2 * pairs, 32, 16).transpose(1, 2)  # [tiles, lanes, groups of K, 16]
    by_column, out = torch.empty_like(by_lane), torch.empty_like(by_lane)
    by_column[:, column[:, 0]] = by_lane
    out[..., k[0]] = by_column
    return out.reshape(tiles * 32, pairs * 32)


def truth(record: torch.Tensor, factors: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """This card's part of an expert's result for the rows x, in FP64."""
    up, down = values(record, 0, 0) * factors[0].double(), values(record, CODES[0] + WORDS[0], 1) * factors[1].double()
    gate, other = (x.double() @ up.T).chunk(2, 1)
    return (torch.nn.functional.silu(gate.clamp(max=10)) * other.clamp(-10, 10)) @ down.T


class Card:
    """One of the four, in a process of its own."""

    def __init__(self, card: int, a: argparse.Namespace, folder: Path) -> None:
        use(a.tree)
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
        from vllm.model_executor.layers.fused_moe.experts.v41ram import bind
        from vllm.model_executor.layers.fused_moe.experts.v41ram import round as types
        from vllm.model_executor.layers.fused_moe.experts.v41ram.arena import Arena
        from vllm.model_executor.layers.fused_moe.experts.v41ram.store import Store

        class Some(Store):
            layers = property(lambda self: tuple(a.layers))  # so many are registered

        self.card, self.layers, self.runtime, self.check = card, a.layers, CudaRTLibrary().lib, bind.check
        self.store = Some(folder, card)
        self.arena = Arena(len(a.layers) * ROUTES, torch.device("cuda", card))
        factors = self.store.factors.copy()
        factors[[layer for layer in range(LAYERS) if layer not in a.layers]] = 1  # a test's store may lack these; nobody asks them
        self.arena.load_factors(factors)
        rows = [load_file(a.replay / f"L{layer:02d}-4096.safetensors", device=f"cuda:{card}") for layer in a.layers]
        self.rows = tuple([r[name] for r in rows] for name in ("x", "ids", "weights"))
        self.held = tuple(torch.zeros((len(a.layers), ROWS, *of[0].shape[1:]), dtype=of[0].dtype, device="cuda") for of in self.rows)
        draw = torch.Generator("cuda").manual_seed(5)
        gates = [(torch.randn((EXPERTS, HIDDEN), generator=draw, device="cuda") * 1e-3).bfloat16() for _ in range(LAYERS)]
        self.bias = torch.zeros((LAYERS, EXPERTS), device="cuda")  # makes the guesses name what is asked
        routers = [types.Router(gate, bias) for gate, bias in zip(gates, self.bias, strict=True)]
        self.store.registered.result()
        good = bind.CardLibrary(a.libs / "v41ram_card.so")
        box = types.Box(folder / "box", good.box_bytes())
        self.graphs: dict[str, tuple[torch.cuda.CUDAGraph, list[torch.Tensor], types.Round]] = {}
        name = {k: "learned" if k == LEARNED else str(k) for k in a.shares}
        forms = [("0", good, 0, 0)] + [(name[k], good, k, 0) for k in a.shares] + [(f"{name[k]}, guessed ones whole", good, k, 2) for k in a.shares[:1]]
        forms += [(f"broken {b}", bind.CardLibrary(a.libs / "broken" / f"b{b}.so"), a.shares[0], 0) for b in a.broken]
        desk = None
        for name, library, blocks, alone in forms:
            share = types.Share(blocks, lambda layer: self.store.address(layer, 0), alone) if blocks else None
            work = types.Round(self.arena, box, card, library, routers=routers if alone else None, share=share)
            work.desk = desk = work.desk if desk is None else desk  # one count of the turns, as the program has
            graph, outs = torch.cuda.CUDAGraph(), []
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                for i, layer in enumerate(a.layers):
                    given = tuple(t[i] for t in self.held)
                    # as in a whole round the last layer guesses nothing: the program would read a layer that a test's store lacks, and in RAM its holes would fill
                    method = work.layer(layer) if layer + 1 in a.layers else types.PooledLayer(work, layer, None)
                    method.begin(*given, None)
                    outs.append(method.forward(*given))
            self.graphs[name] = graph, outs, work

    def case(self) -> torch.Tensor:
        """New rows, their experts in the pool; returns this card's part of the truth."""
        at, x_ids_weights = random.randrange(4096 - ROWS), zip(self.held, self.rows, strict=True)
        for held, rows in x_ids_weights:
            for i, of in enumerate(rows):
                held[i].copy_(of[at : at + ROWS])
        self.asked = [sorted(set(ids.flatten().tolist())) for ids in self.held[1]]
        self.often = [torch.bincount(ids.flatten(), minlength=EXPERTS).tolist() for ids in self.held[1]]
        total = torch.zeros((len(self.layers), ROWS, HIDDEN), dtype=torch.float64, device="cuda")
        self.bias.zero_()
        for i, layer in enumerate(self.layers):
            x, ids, weights = (t[i] for t in self.held)
            self.bias[layer, self.asked[i]] = 2.0
            for j, expert in enumerate(self.asked[i]):
                place = i * ROUTES + j
                to, source = ctypes.c_void_p(self.arena.address(place)), ctypes.c_void_p(self.store.address(layer, expert))
                self.check(self.runtime.cudaMemcpy(to, source, ctypes.c_size_t(RECORD), 1), "a record to its place")
                rows, routes = (ids == expert).nonzero(as_tuple=True)
                part = truth(self.arena.places[place], self.arena.factors[layer, expert], x[rows])
                total[i].index_add_(0, rows, part * weights[rows, routes, None].double())
        return total

    def away(self, count) -> None:
        """What the cards do not hold: in layer i count(i) of the asked experts, those of one row first."""
        self.arena.table[:, :EXPERTS] = self.arena.count
        for i, layer in enumerate(self.layers):
            order = random.sample(self.asked[i], len(self.asked[i]))
            order.sort(key=self.often[i].__getitem__)
            gone = set(order[: count(i)])
            for j, expert in enumerate(self.asked[i]):
                if expert not in gone:
                    self.arena.table[layer, expert] = i * ROUTES + j

    def run(self, name: str) -> torch.Tensor:
        graph, outs, work = self.graphs[name]
        for out in outs:
            out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        work.check()
        return torch.stack(outs).double()


def as_in_a_chat(_: int) -> int:
    return random.choices(range(len(MISSES)), MISSES)[0]


def one_of_four(card: int, a: argparse.Namespace, folder: str, barrier, parts: torch.Tensor, truths: torch.Tensor) -> None:
    torch.cuda.set_device(card)
    random.seed(41)
    say = (lambda *words, sep=" ": print(*words, sep=sep, flush=True)) if card == 0 else lambda *words, sep=" ": None
    with torch.cuda.stream(torch.cuda.Stream()):
        me = Card(card, a, Path(folder))
        errors: dict[str, list[torch.Tensor]] = {name: [] for name in ("every expert on the cards", *me.graphs)}

        def compared(name: str, out: torch.Tensor) -> None:
            parts[card].copy_(out)
            barrier.wait(60)
            if card == 0:
                want = truths.sum(0)
                errors[name].append((parts.sum(0) - want).norm(dim=-1) / want.norm(dim=-1))
            barrier.wait(60)

        barrier.wait(200)
        for _ in range(a.cases):
            truths[card].copy_(me.case())
            me.away(lambda i: 0)
            compared("every expert on the cards", me.run("0"))
            for count in (as_in_a_chat, lambda i: ROUTES):
                me.away(count)
                for name in me.graphs:
                    barrier.wait(60)
                    compared(name, me.run(name))
        failed = []
        if card == 0:
            worst = {name: float(torch.stack(e).nan_to_num(float("inf")).max()) for name, e in errors.items()}
            limit = 1.1 * worst["every expert on the cards"]
            for name, e in errors.items():
                rows = torch.stack(e)
                say(f"share {name}: " if name in me.graphs else f"{name}: ", f"a row's error {worst[name]:.2e} at most, {float(rows.mean()):.2e} in the mean of {rows.numel()}")
                if (worst[name] <= limit) == name.startswith("broken"):
                    failed.append(f"share {name}: {worst[name]:.2e}, the limit is {limit:.2e}")
        if a.time:
            say(f"microseconds a layer, the four cards at once, the middle of {a.laps} rounds (fastest to slowest), a round of each share in turn:")
            for what, count in (("none away", lambda i: 0), *((f"{n} away", lambda i, n=n: n) for n in (1, 2, 3, 6, 12)), ("as in a chat", as_in_a_chat)):
                me.away(count)
                ms: dict[str, list[float]] = {name: [] for name in me.graphs if not name.startswith("broken")}
                for lap in range(a.laps):
                    for name in sorted(ms, reverse=bool(lap % 2)):
                        graph, _, work = me.graphs[name]
                        barrier.wait(60)
                        ms[name].append(elapsed(graph.replay, 1) * 1000 / len(me.layers))
                        work.check()
                say(f"  {what}: share " + "; ".join(f"{name}: {statistics.median(us):.0f} ({min(us):.0f} to {max(us):.0f})" for name, us in ms.items()))
                if card == 0 and LEARNED in a.shares:
                    said = subprocess.run([str(a.program.resolve()), "counts", "--dir", folder], capture_output=True, text=True, check=True).stdout
                    say("    the table now, quarters of a block:", json.loads(said)["shared_quarters"])
        say(*failed, "FAIL" if failed else "PASS", sep="\n")
        barrier.wait(60)
        if failed:
            sys.exit(1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--lane", required=True)
    p.add_argument("--shares", nargs="+", type=int, default=[4, 5, 6])
    p.add_argument("--cases", type=int, default=5)
    p.add_argument("--broken", nargs="+", type=int, default=[], help="8")
    p.add_argument("--time", action="store_true")
    p.add_argument("--laps", type=int, default=10)
    p.set_defaults(layers=list(range(10, 30)))
    a = p.parse_args(argv)
    if a.store is None or a.replay is None:
        raise ValueError("needs --store and --replay")
    if torch.cuda.device_count() < CARDS or any(torch.cuda.get_device_capability(i) != (7, 0) for i in range(CARDS)):
        raise RuntimeError("needs four V100s")
    lanes = {int(n) for n in a.lane.split("/")[0].split(",")}
    beside = {int(t) for n in lanes for t in _numbers(Path(f"/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list").read_text())}
    with tempfile.TemporaryDirectory(prefix="v41ram-share-", dir="/dev/shm") as folder:
        (Path(folder) / "store").symlink_to(a.store.resolve())
        program = subprocess.Popen([str(a.program.resolve()), "--dir", folder, "--lane", a.lane])
        try:
            box, until = Path(folder) / "box", time.monotonic() + 60
            while not (box.exists() and box.stat().st_size >= 12 and box.read_bytes()[8:12] == b"\1\0\0\0"):
                if program.poll() is not None or time.monotonic() > until:
                    raise RuntimeError(f"v41ram is not ready (its exit: {program.poll()})")
                time.sleep(0.05)
            os.sched_setaffinity(0, os.sched_getaffinity(0) - lanes - beside)  # these processors are the lane's alone
            shape = (CARDS, len(a.layers), ROWS, HIDDEN)
            parts, truths = (torch.zeros(shape, dtype=torch.float64).share_memory_() for _ in range(2))
            barrier = mp.get_context("spawn").Barrier(CARDS)
            try:
                mp.spawn(one_of_four, (a, folder, barrier, parts, truths), nprocs=CARDS)
            except mp.ProcessExitedException as e:
                print(f"FAIL: {e}", flush=True)
                return 1
        finally:
            program.terminate()
            program.wait(20)
    return 0


def _numbers(text: str) -> list[int]:
    out = []
    for item in text.strip().split(","):
        first, _, last = item.partition("-")
        out += range(int(first), int(last or first) + 1)
    return out


NEEDED = {name: os.environ.get(f"V41RAM_{name.upper()}", "") for name in ("program", "lane", "store", "replay", "libs")}


def test_a_record_opens_into_the_values_it_was_made_of() -> None:
    """The truth's own proof, without a card: codes and scales as a checkpoint has them, laid out by the engine, packed, opened again."""
    from vllm.model_executor.layers.fused_moe.experts.pack_ahead import permute
    from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import (
        QpnFragmentOrder,
    )

    draw, parts, want = torch.Generator().manual_seed(1), [], []
    for (tiles, pairs), size in zip(SCALES, CODES, strict=True):
        codes = torch.randint(256, (1, tiles * 32, pairs * 16), dtype=torch.uint8, generator=draw)
        scales = torch.randint(118, 125, (1, tiles * 32, pairs), dtype=torch.uint8, generator=draw)
        two = torch.tensor(E2M1, dtype=torch.float64)[torch.stack((codes[0] & 15, codes[0] >> 4), -1).flatten(1).long()]  # the low half first
        want.append(two * torch.exp2(scales[0].double() - 127).repeat_interleave(32, 1))
        laid, by_lane = permute(codes, scales, QpnFragmentOrder.M8N8K4)
        assert laid.numel() == size
        parts += [laid.reshape(-1), worded(by_lane.reshape(tiles, pairs, 32)).contiguous().view(torch.uint8).reshape(-1)]
    record = torch.cat(parts)
    assert len(record) == RECORD
    assert torch.equal(values(record, 0, 0), want[0]) and torch.equal(values(record, CODES[0] + WORDS[0], 1), want[1])


@pytest.mark.skipif(not all(NEEDED.values()) or torch.cuda.device_count() < CARDS, reason="needs four V100s, a store and " + ", ".join(f"V41RAM_{n.upper()}" for n in NEEDED))
def test_the_cards_and_the_program_together() -> None:
    assert main([word for name, value in NEEDED.items() for word in (f"--{name}", value)] + ["--broken", "8"]) == 0


if __name__ == "__main__":
    sys.exit(main())
