#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_ROUND_READY on a V100: rounds of a lone chat, launched ahead of their steps by the engine's own RoundAhead, whose graph is the captured
one of test_round.py: forty layers of six rows, one card in the place of the board's four, fake.cpp's thread in the processor's place.

test_round_ready.py --libs DIR [--rounds N] [--drawn N] and the options of bank.py. As a pytest: V41RAM_LIBS=DIR.

Beforehand some rounds are drawn, each with its rows, its tokens and its table of what the cards hold, and what must come of it. Then they are played
in a drawn order as the engine plays them: the graph, the choice, the drafter, the next round's inputs behind them, ``before``, the tokens on the
host, ``behind``. The table goes to the stream that computes, as the mover puts it there. After every 19th round the chat ends, and the next one is
another chat's, whose step finds no round ahead. The same with the switch at 0, 1 and laps.
  asks     fake.cpp compares every word that the cards write with what must come of this round's rows and table, and none of its neighbours'.
  answers  every bit of the forty sums.
  Seen     the routes of the rows that count, with the round's number.
Broken on purpose, and each must be caught (``BROKEN``).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS
from typing import NamedTuple

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bank import CARDS, EXPERTS, LAYERS, QUARTER, ROWS, TOP, Bank, options, summed  # noqa: E402
from test_round import DEAD, KINDS, PARTS, SEEN, TURN, Different, Fake, Run, a_while, drawn  # noqa: E402

STOP, CHAT = 1, 19  # the token that ends a chat; its rounds
BROKEN = {
    "old table": "a round made ready without its table, launched with the one before",
    "no order": "the table goes to a stream of its own, and nobody waits for the running round",
    "late inputs": "the graph is launched before its inputs",
    "kept table": "a chat ended, and the step of the next one takes the table that was made ready",
}


class Drawn(NamedTuple):
    """A round and what must come of it."""

    held: tuple[torch.Tensor, ...]  # rows, routes, weights of forty layers, on the card
    tokens: torch.Tensor
    drafts: torch.Tensor
    tables: list[torch.Tensor]  # of each card, whole, page-locked
    host: tuple[torch.Tensor, ...]  # what fake.cpp compares with, and what it answers
    turns: np.ndarray
    want: torch.Tensor  # [cards, 40, 6, 5120]
    counting: np.ndarray  # the experts of the rows that count [40, routes]


def draw(run: Run) -> Drawn:
    b = run.bank
    pick, phys = torch.randint(b.x.shape[1], (LAYERS, ROWS), device="cuda"), run.phys[:, None]
    x, ids, weights = (source[phys, pick].clone() for source in (b.x, b.ids, b.weights))
    named, drafts = torch.rand(ROWS, device="cuda") < run.given_up, random.random() < 0.8
    counts = ~named | (torch.arange(ROWS, device="cuda") == 0) | (not drafts)
    ids[:, ~counts], weights[:, ~counts] = ids[:, :1].clone(), weights[:, :1].clone()  # as the router leaves them
    gone = drawn()(ids)
    tables = []
    for arena, card in zip(run.arenas, run.cards, strict=True):
        table = torch.full_like(arena.table, arena.count)
        table[:, :EXPERTS] = torch.where(gone, arena.count, b.places[run.phys, card])
        tables.append(table.cpu().pin_memory())
    has, counting = ~gone.gather(1, ids.flatten(1).long()).view(ids.shape), counts[None, :, None]
    here, away = has & counting, ~has & counting
    answer = sum((weights.double()[..., None] * run.results[phys, card, pick].double()).masked_fill(~away[..., None], 0.0).sum(2) for card in range(CARDS)).half()
    asks, want = away.flatten(1).any(1), []
    for card in run.cards:
        s, own = summed(here, weights, run.results[phys, card, pick]), slice(card * QUARTER, card * QUARTER + QUARTER)
        s[..., own] = torch.where(asks[:, None, None], s[..., own] + answer[..., own].float(), s[..., own])
        want.append(s.half())
    host = tuple(t.cpu().pin_memory() for t in (x, ids, weights, answer))
    bits = (away.flatten(1).long() << torch.arange(ROWS * TOP, device="cuda")).sum(1).tolist()
    asking = [i for i, some in enumerate(bits) if some]
    turns = np.zeros(len(asking), TURN)
    for t, i in zip(turns, asking, strict=True):
        t["x"], t["ids"], t["weights"], t["answer"] = (h[i].data_ptr() for h in host)
        t["routes"], t["layer"], t["rows"], t["hold"], t["kind"] = bits[i], i, ROWS, a_while(), KINDS
        t["table"] = np.random.default_rng(i).integers(0, 4 * PARTS, KINDS, np.uint8, endpoint=True)
    tokens = torch.where(named, DEAD, 7).int()
    return Drawn((x, ids, weights), tokens, torch.tensor([int(drafts)], dtype=torch.int32, device="cuda"), tables, host, turns, torch.stack(want), ids[:, counts].flatten(1).cpu().numpy())


class Engine:
    """What RoundAhead has of its worker, and the worker's steps around it. ``broken``: a name of BROKEN."""

    def __init__(self, run: Run, rounds: list[Drawn], switch: str, broken: str | None = None) -> None:
        from vllm.v1.worker.gpu import v41_round_ahead as module

        os.environ[module.READY] = switch
        self.run, self.rounds, self.broken = run, rounds, broken
        self.ahead: NS | None = None  # InputsAhead's: the next round, when its inputs are launched
        self.coming, self.aside, self.said = rounds[0], torch.cuda.Stream(), Counter[str]()
        self.busy = torch.rand((2048, 2048), device="cuda", dtype=torch.float32) / 1024
        state = object.__new__(module.DeepseekV41ModelState)
        state.before_round_ahead = lambda upto: None
        graphs = NS(select_attention_graph=lambda desc, upto: desc, run_fullgraph=self._graph)
        runner = NS(
            cudagraph_manager=graphs, max_model_len=1 << 20, round_clock=None, model_state=state, _live_rows=None, pp_handler=None,
            v41_ram=NS(begins_ahead=lambda: self._table(self.coming), step=lambda rows: contextlib.nullcontext()),
            get_model=lambda: NS(model=NS(leaves6=None, uncommitted=list)),
        )  # fmt: skip
        self.at = module.RoundAhead(runner, self)
        self.at.ends["chat"] = module.End(frozenset((STOP,)), 0, 1 << 20)
        if broken == "no order":
            self.at.through = NS(record=lambda: None, synchronize=lambda: None)
        self.wrong: list[torch.Tensor] = []

    def _table(self, of: Drawn) -> None:
        """As mover.cpp does it at the beginning of a step."""
        if self.broken == "old table" and self.ahead is not None:
            return
        stream = torch.cuda.stream(self.aside) if self.broken == "no order" else contextlib.nullcontext()
        with stream:
            for arena, table in zip(self.run.arenas, of.tables, strict=True):
                arena.table.copy_(table, non_blocking=True)

    def _inputs(self, of: Drawn) -> None:
        for held, given in zip((*self.run.held, self.run.live.tokens, self.run.live.drafts), (*of.held, of.tokens, of.drafts), strict=True):
            held.copy_(given)

    def _graph(self, desc: str) -> str:
        self.run.graph.replay()
        return desc

    def _answers(self, of: Drawn) -> None:
        """Behind the round on its stream, where the choice of the tokens stands. The next round finds nothing of this one's."""
        for k in range(len(self.run.cards)):
            got = torch.stack([out[k] for out in self.run.outs])
            self.wrong.append((got.view(torch.int16) != of.want[k].view(torch.int16)).sum())
        for out in self.run.outs:
            for o in out:
                o.fill_(float("nan"))

    def _landed(self, of: Drawn) -> None:
        run = self.run
        if said := run.fake.wait():
            raise Different(f"round {run.number}: the ask: {said}")
        for r in run.rounds:
            try:
                r.check()
            except RuntimeError as e:
                raise Different(f"round {run.number}: {e}") from e
        n, at = run.number, run.fake.lib.fake_seen_at(run.number)
        seen = run.box.bytes[at : at + LAYERS * SEEN.itemsize].numpy().view(SEEN)
        if not ((seen["round"] == n).all() and (seen["expert"][:, : of.counting.shape[1]] == of.counting).all() and (seen["rows"] * TOP == of.counting.shape[1]).all()):
            raise Different(f"round {n}: Seen is not what the routes were")

    def play(self, steps: int) -> None:
        now = self.rounds[0]
        for n in range(steps):
            coming = self.coming = random.choice([r for r in self.rounds if r is not now])
            begun, ends = self.at.take("graph", True), n % CHAT == CHAT - 1
            if begun is None:
                if self.broken != "kept table" or not n:
                    self._table(now)
                self._inputs(now)
                self.run.fake.round(now.turns)
                self._graph("graph")
            self.said["taken" if begun else "launched by its step"] += 1
            self.run.number += 1
            self.at.ran()
            self._answers(now)
            chosen = torch.cuda.Event()
            chosen.record()
            self.busy @ self.busy  # the drafter: about a millisecond
            if self.broken != "late inputs":
                self._inputs(coming)
            tokens = NS(batch=NS(num_computed_tokens_np=[n]))
            self.ahead = NS(round=NS(request="chat", desc="graph", schedule=NS(v41_concurrent=False)), inputs=tokens)
            self.at.before()
            self.said["made ready"] += self.at.ready is not None
            chosen.synchronize()
            self._landed(now)
            if not ends:
                self.run.fake.round(coming.turns)
            self.at.behind(NS(req_ids=["chat"], sampled_token_ids=[[STOP if ends else 7]]))
            self.ahead = None
            if self.broken == "late inputs":
                self._inputs(coming)
            now = random.choice([r for r in self.rounds if r is not now and r is not coming]) if ends else coming
        torch.cuda.synchronize()
        if self.at.begun is not None:  # the last one's step does not come
            self.run.fake.wait()
            self.run.number += 1
        if wrong := [i // len(self.run.cards) + 1 for i, w in enumerate(torch.stack(self.wrong).tolist()) if w]:
            raise Different(f"values differ in {len(wrong)} of {steps} rounds, the first is {wrong[0]}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options(p)
    p.add_argument("--rounds", type=int, default=290, help="for each of 0, 1 and laps; more than 3 * 64 * 19 / 18 are three laps and a piece")
    p.add_argument("--drawn", type=int, default=24)
    a = p.parse_args(argv)
    if torch.cuda.get_device_capability(0) != (7, 0):
        raise RuntimeError("needs a V100")
    torch.manual_seed(41), random.seed(41)
    failed = []
    with tempfile.TemporaryDirectory(prefix="v41ram-test-", dir="/dev/shm") as folder, torch.cuda.stream(torch.cuda.Stream()):
        bank = Bank(a, range(CARDS), 96)
        results = bank.results()

        def played(name: str, switch: str, steps: int, broken: str | None = None) -> Engine:
            gc.collect()  # a graph of the run before that went during the next one's capture would end that
            fake = Fake(a.libs / "fake.so", Path(folder) / name.replace(" ", "-"), 15)
            run = Run(bank, results, a.libs / "v41ram_card.so", fake.path, range(CARDS), fake)
            engine = Engine(run, [draw(run) for _ in range(a.drawn if broken is None else 6)], switch, broken)
            try:
                engine.play(steps)
            finally:
                torch.cuda.synchronize()
                fake.stop()
            return engine

        for switch in ("0", "1", "laps"):
            try:
                said = played(f"switch {switch}", switch, a.rounds).said
            except Different as e:
                failed.append(f"{switch}: {e}")
                continue
            print(f"switch {switch}: {a.rounds} rounds, every word of the asks, every bit of the answers, Seen: {dict(said)}", flush=True)
            taken = {"0": said["made ready"] == 0, "1": said["made ready"] == a.rounds, "laps": 0 < said["made ready"] < a.rounds}[switch]
            if not taken or said["taken"] < a.rounds * 0.9:
                failed.append(f"{switch}: not the rounds that this switch makes: {dict(said)}")
        for broken, what in BROKEN.items():
            try:
                played(broken, "1", 60, broken)
                failed.append(f"never caught: {what}")
            except Different as e:  # nothing else is a catch: a test that did not come to its rounds has shown nothing
                print(f"caught: {what}: {e}"[:260], flush=True)
    print(*failed, sep="\n")
    print("FAIL" if failed else "PASS", flush=True)
    return bool(failed)


@pytest.mark.skipif(not os.environ.get("V41RAM_LIBS") or not torch.cuda.is_available(), reason="needs a V100 and V41RAM_LIBS, the folder that build_card.sh has filled")
def test_rounds_made_ready_on_a_card() -> None:
    assert main(["--libs", os.environ["V41RAM_LIBS"]]) == 0


if __name__ == "__main__":
    sys.exit(main())
