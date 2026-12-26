#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What `guess` (csrc/v41ram/card.cu) tells the processor: which experts the next layer will probably miss.

test_guess.py --libs DIR [--cases N] [--broken 6 7] [--time] and --replay, --layers, --tree of bank.py. As a pytest: V41RAM_LIBS=DIR.

One card plays all four of a board. A case has one to six rows of which some are drafts that do not count (they carry row 0's experts), a layer,
and a table that holds all, all but three, a third or none of the experts of the next one.
  truth   the router in FP64 (sqrt(softplus(x gate)) + bias); by how much an expert's score passes its row's sixth; the most of the rows that
          count; the experts without a place, by size. The eight that card 0 names must have the eight largest of these values within 0.001,
          in their order, and say them as closely. All four cards must remember the same first names for the processor alone.
Each broken build (BREAK in card.cu) must be caught, else FAIL.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import random
import statistics
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import (  # noqa: E402
    CARDS,
    EXPERTS,
    HIDDEN,
    LAYERS,
    ROWS,
    TOP,
    elapsed,
    options,
    use,
)

GUESS = np.dtype([("layer", "u2"), ("experts", "u2"), ("expert", "u2", 8), ("above", "f4", 8), ("number", "u4"), ("pad", "V8")])
NAMES, CLOSE = 8, 1e-3


class Different(Exception):
    pass


class Board:
    """Four cards' `begin` and `guess` on one card. The pool has one place: a table says 0 for an expert that is here and 1 for one that is not."""

    def __init__(self, a: argparse.Namespace, library: Path, path: Path) -> None:
        use(a.tree)
        from vllm.model_executor.kernels.v41choose6_bind import Live
        from vllm.model_executor.layers.fused_moe.experts.v41ram import arena, bind
        from vllm.model_executor.layers.fused_moe.experts.v41ram import round as types

        lib, device = bind.CardLibrary(library), torch.device("cuda", torch.cuda.current_device())
        with path.open("xb") as f:
            f.truncate(lib.box_bytes())
        self.box = types.Box(path, lib.box_bytes())
        self.at = ctypes.CDLL(str(a.libs / "fake.so")).fake_ahead_at()  # below 2 GB, as ctypes returns it
        self.arena = arena.Arena(1, device)
        self.arena.factors.fill_(2.0)
        draw = torch.Generator(device).manual_seed(5)
        if a.replay is None:
            self.x = torch.randn((512, HIDDEN), generator=draw, device=device).half()
        else:
            self.x = torch.cat([load_file(a.replay / f"L{layer:02d}-4096.safetensors")["x"] for layer in a.layers]).to(device)
        spread = 3 / float(self.x.float().norm(dim=1).mean())  # so that a score's softplus is a number of size 1
        self.routers = [
            types.Router((torch.randn((EXPERTS, HIDDEN), generator=draw, device=device) * spread).bfloat16(), torch.randn(EXPERTS, generator=draw, device=device) * 0.2)
            for _ in range(LAYERS)
        ]
        self.guessing = [types.Round(self.arena, self.box, card, lib, routers=self.routers) for card in range(CARDS)]
        self.silent = types.Round(self.arena, self.box, 0, lib)
        self.told, self.alone = 0, lib.desk_alone()
        self.live = Live(torch.zeros(ROWS, dtype=torch.int32, device=device), torch.ones(1, dtype=torch.int32, device=device), 129279)

    def rows(self, n: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, object]:
        x = self.x[torch.randint(len(self.x), (n,), device="cuda")].contiguous()
        ids = torch.rand((n, EXPERTS), device="cuda").topk(TOP, 1).indices.int().contiguous()
        self.counts = torch.rand(n, device="cuda") > 0.3
        self.counts[0] = True
        ids[~self.counts] = ids[0].clone()
        self.live.tokens[:n] = torch.where(self.counts, 7, self.live.dead).int()
        return x, ids, torch.full((n, TOP), 0.25, device="cuda"), self.live

    def table(self) -> None:
        chance = torch.rand((LAYERS, EXPERTS), device="cuda")
        kinds = torch.stack((chance < 0, chance <= chance.topk(3, 1, largest=False).values[:, 2:], chance < 0.67, chance < 2))
        self.arena.table[:, :EXPERTS] = kinds[torch.randint(len(kinds), (LAYERS,), device="cuda"), torch.arange(LAYERS, device="cuda")].int()

    def truth(self, coming: int, x: torch.Tensor) -> torch.Tensor:
        gate, bias = self.routers[coming]
        score = torch.nn.functional.softplus(x.double() @ gate.double().T).sqrt() + bias.double()
        above = (score - score.topk(TOP, 1).values[:, -1:])[self.counts].amax(0)
        return above.masked_fill(self.arena.table[coming, :EXPERTS] < self.arena.count, -torch.inf)

    def said(self) -> np.void:
        return self.box.bytes[self.at :][: GUESS.itemsize].numpy().view(GUESS)[0]

    def case(self) -> None:
        self.table()
        rows, layer = self.rows(random.randint(1, ROWS)), random.randrange(LAYERS)
        before, what, alone, sure = self.said().copy(), f"layer {layer}, {len(rows[0])} rows", random.randint(0, 2), random.choice((-0.2, 0.0, 0.1))
        for work in self.guessing:
            turn = work.layer(layer)
            turn.alone, turn.sure = alone, sure
            turn.begin(*rows)
        torch.cuda.synchronize()
        said = self.said()
        if layer + 1 >= LAYERS:
            if said != before:
                raise Different(f"{what}: a guess for no layer")
            return
        self.told += 1
        above = self.truth(layer + 1, rows[0])
        n = min(NAMES, int((above > -torch.inf).sum()))
        if (int(said["number"]), int(said["layer"]), int(said["experts"])) != (self.told, layer + 1, n):
            raise Different(f"{what}: number, layer, experts {said['number']}, {said['layer']}, {said['experts']}, not {self.told}, {layer + 1}, {n}")
        named = torch.from_numpy(said["expert"][:n].astype(np.int64)).cuda()
        if len(set(named.tolist())) != n or (n and int(named.max()) >= EXPERTS):
            raise Different(f"{what}: names an expert twice, or none that exists")
        best, theirs, told = above.sort(descending=True).values[:n], above[named], torch.from_numpy(said["above"][:n].copy()).cuda()
        for name, off in (("names others than the likeliest", theirs - best), ("says other values", told - theirs)):
            if n and not float(off.abs().max()) < CLOSE:
                raise Different(f"{what}: {name}, off by {float(off.abs().max()):.4f}")
        left = min(alone, int((said["above"][:n] >= sure).sum()))
        want = [layer + 1, left, *named[:left].tolist()]
        for card, work in enumerate(self.guessing):
            desk = work.desk[self.alone + (layer + 1) % 2 * 16 :][:16].view(torch.int32)[: len(want)].tolist()
            if desk != want:
                raise Different(f"{what}, card {card}: leaves {desk} to the processor (layer, how many, experts), not {want}")

    def time(self) -> str:
        self.arena.table[:, :EXPERTS] = 0
        given, ms = self.rows(ROWS), {}
        for name, work in (("without", self.silent), ("with", self.guessing[0])):
            layer = work.layer(3)

            def once(layer=layer) -> None:
                layer._begun = None
                layer.begin(*given)

            ms[name] = statistics.median(elapsed(once, 200) for _ in range(9)) * 1000
        return "begin, six rows, nothing to ask: " + ", ".join(f"{us:.1f} us {name} a guess" for name, us in ms.items()) + " (one waits for the other; in a round it runs beside)"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--cases", type=int, default=200)
    p.add_argument("--broken", nargs="+", type=int, default=[])
    p.add_argument("--time", action="store_true")
    a = p.parse_args(argv)
    if torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("needs a V100")
    torch.manual_seed(43), torch.cuda.manual_seed(43), random.seed(43)
    failed = []
    with tempfile.TemporaryDirectory(prefix="v41ram-guess-", dir="/dev/shm") as folder, torch.cuda.stream(torch.cuda.Stream()):
        board = Board(a, a.libs / "v41ram_card.so", Path(folder) / "good")
        try:
            for _ in range(a.cases):
                board.case()
            print(f"{a.cases} cases, {board.told} guesses: the likeliest experts, their order, their values; the same on four cards", flush=True)
        except Different as e:
            failed.append(str(e))
        for b in a.broken:
            broken = Board(a, a.libs / "broken" / f"b{b}.so", Path(folder) / f"b{b}")
            try:
                for _ in range(200):
                    broken.case()
                failed.append(f"broken build {b} never caught")
            except Different as e:
                print(f"broken build {b} caught: {e}", flush=True)
        if a.time and not failed:
            print(board.time(), flush=True)
    print(*failed, sep="\n")
    print("FAIL" if failed else "PASS", flush=True)
    return bool(failed)


@pytest.mark.skipif(not os.environ.get("V41RAM_LIBS") or not torch.cuda.is_available(), reason="needs a V100 and V41RAM_LIBS, the folder that build_card.sh has filled")
def test_the_guess_names_the_likeliest_experts() -> None:
    assert main(["--libs", os.environ["V41RAM_LIBS"], "--broken", "6", "7"]) == 0


if __name__ == "__main__":
    sys.exit(main())
