#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The prompt launches on the pool (csrc/v41ram/prompt.cu) on one V100, against those that serve when every expert is on the cards.

test_prompt.py --libs DIR --native LIB [--rows N ...] [--time] [--few] and the options of bank.py.

For each number of rows, on real or drawn rows and experts: every expert here, in one pass into FP16; some here, the others left out; every
expert in three passes into FP32, rounded once. Every bit must be that of exl3_native_rows with exl3_native_add. Two experts that change their
places in the table alone must give other bits, else the comparison proves nothing. --time: microseconds of both. --few: for memcheck.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import EXPERTS, HIDDEN, Bank, elapsed, options, summed  # noqa: E402


def same(a: torch.Tensor, b: torch.Tensor) -> int:
    kind = torch.int16 if a.dtype == torch.float16 else torch.int32
    return int((a.view(kind) != b.view(kind)).sum())


def times(bank: Bank, work, i: int, card: int, sizes: list[int]) -> None:
    """Microseconds of today's launches and of the pool's, with every expert here and with a third."""
    old, table, count = bank.today(i, card), bank.places[i, card], bank.arena.count
    third = torch.where(torch.rand(EXPERTS, device="cuda") < 0.33, table, count)

    def calls(n: int):
        x, ids, weights = (t[i, -n:].contiguous() for t in (bank.x, bank.ids, bank.weights))
        routes, out = max(int((third < count)[ids.long()].sum()), 1), torch.empty_like(x)
        return {
            "today": lambda: old.add(ids, weights, old.rows(x, ids), out),
            "the pool": lambda: work.part(i, x, ids, weights, table=table),
            "a third here": lambda: work.part(i, x, ids, weights, routes=routes, table=third),
        }

    for n in sizes:
        each = calls(n)
        ms: dict[str, list[float]] = {name: [] for name in each}
        for turn in range(8):
            for name in sorted(each, reverse=bool(turn % 2)):
                ms[name].append(elapsed(each[name], 5))
        print(f"time, layer {bank.options.layers[i]}, {n} rows: " + ", ".join(f"{name} {statistics.median(v) * 1000:.0f} us" for name, v in ms.items()), flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--rows", nargs="+", type=int, default=[1, 5, 6, 7, 40, 64, 65, 200, 900, 1024, 2048, 4096])
    p.add_argument("--time", action="store_true")
    p.add_argument("--few", action="store_true")
    a = p.parse_args(argv)
    if a.native is None or torch.cuda.get_device_capability() != (7, 0):
        raise RuntimeError("needs --native and a V100")
    failed: list[str] = []
    torch.manual_seed(41)
    with torch.cuda.stream(torch.cuda.Stream()):
        card, most = 2, max(a.rows)
        bank = Bank(a, range(card, card + 1), most, spare=60 if a.few else 1200, few=a.few)
        work, count = bank.prompt(card), bank.arena.count
        for i, layer in enumerate(a.layers):
            old, table = bank.today(i, card), bank.places[i, card]
            for n in a.rows:
                # The last rows: with captured ones another part of the text for every number.
                x, ids, weights = (t[i, most - n :].contiguous() for t in (bank.x, bank.ids, bank.weights))
                wide = old.rows(x, ids)
                want = torch.zeros_like(x)
                old.add(ids, weights, wide, want, part=True)  # the other launch wants all 384 experts
                got = work.part(i, x, ids, weights, table=table)
                bad = {"all here": same(got, want)}
                here = torch.rand(EXPERTS, device="cuda") < 0.4
                some, on = torch.where(here, table, count), here[ids.long()]
                routes = max(int(on.sum()), 1)
                bad["some here"] = same(work.part(i, x, ids, weights, routes=routes, table=some), summed(on, weights, wide).half())
                sums, total = torch.full((n, HIDDEN), float("nan"), device="cuda"), None
                part = torch.randint(3, (EXPERTS,), device="cuda")
                for turn in range(3):
                    on = (part == turn)[ids.long()]
                    s = summed(on, weights, wide)
                    total = s if total is None else s + total
                    work.add(i, x, ids, weights, sums, first=turn == 0, routes=max(int(on.sum()), 1), table=torch.where(part == turn, table, count))
                bad["three passes, FP32"], bad["rounded once"] = same(sums, total), same(work.rounded(sums), total.half())
                swapped = table.clone()
                two = ids[0, :2].long()
                swapped[two] = table[two.flip(0)]
                if not same(work.part(i, x, ids, weights, table=swapped), want):
                    failed.append(f"layer {layer}, {n} rows: two experts in each other's place were not noticed")
                failed += [f"layer {layer}, {n} rows, {what}: {v} values differ" for what, v in bad.items() if v]
                print(f"layer {layer}, {n} rows, {len(ids.unique())} experts, places to {int(table[table < count].max())}: {'the same bits' if not any(bad.values()) else bad}", flush=True)
            if a.time and not failed:
                times(bank, work, i, card, [n for n in (6, 64, 256, 512, 900, 1024, 2048, 4096) if n <= most])
            del old
    print(*failed, sep="\n")
    print("FAIL" if failed else "PASS", flush=True)
    return bool(failed)


if __name__ == "__main__":
    sys.exit(main())
