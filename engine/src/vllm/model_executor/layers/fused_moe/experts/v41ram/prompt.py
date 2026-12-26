# SPDX-License-Identifier: Apache-2.0
"""A prompt step's experts, layer by layer, when most of them are not on the cards: steps of one chunk.

The routes of a layer are known only behind its attention. From then on four things run side by side: the cards compute the experts
they hold; the missing ones with many rows come over PCIe into free places and are computed as they land; those with few rows are
computed by the processor where they lie; the host waits for the last of the three. Every part is added to the same sum on the card.

What came stays if it is worth more than what the layer held, so behind the prompt's last rows the cards hold what the first round
of the answer will want. The four workers read the same routes and do the same; nobody asks another.

Between a layer's last record and the next layer's routes PCIe would stand still. With ``ahead`` it brings the experts of the next layer
that the text before used most and the cards do not hold (of long turns nearly all of them are wanted): as many as there is time for, behind
the processor's sums, which take the same way.

This file is the order of things. What touches a card is behind ``Card`` (card_side.py), what asks the processor behind ``Processor``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .books import Books, Mark
from .layout import EXPERTS, LAYERS
from .split import Pace, split
from .stream import Copy

DECAY = 0.997  # what an expert's use still counts a row later (the keeper's rule), if VLLM_V41_RAM_FORGET does not say it


@dataclass(frozen=True, slots=True)
class Routes:
    """A step's routes in one layer, on the host."""

    experts: NDArray[np.int32]  # [rows, 6]
    weights: NDArray[np.float32]  # [rows, 6]

    def rows_of(self) -> NDArray[np.int64]:
        """How many rows want each expert. A row's six are different."""
        return np.bincount(self.experts.ravel(), minlength=EXPERTS)

    def worth(self, before: NDArray[np.float64], decay: float) -> NDArray[np.float64]:
        """What every expert is worth behind these rows, by its uses: one counts ``decay`` times as much with every row that follows."""
        n = len(self.experts)
        weight = np.repeat(decay ** np.arange(n - 1, -1, -1, dtype=np.float64), self.experts.shape[1])
        return before * decay**n + np.bincount(self.experts.ravel(), weights=weight, minlength=EXPERTS)


class Card(Protocol):
    """One card: what the prompt asks of it, in the order of the calls. Only ``routes`` waits on the host."""

    def begin(self, ids: Any, weights: Any) -> None: ...  # the routes start on their way to the host

    def compute(self, layer: int, places: NDArray[np.int32] | None, x: Any, ids: Any, weights: Any, out: Any | None) -> Any: ...
    # the rows of the experts that have a place: by the card's own table (None) or by this row of it; added to ``out`` if it is there

    def routes(self) -> Routes: ...

    def bring(self, copies: list[Copy], behind: Mark) -> None: ...  # what is computed from now on may read them

    def send(self, copies: list[Copy], behind: Mark) -> Any: ...  # the same in two calls: they start on their way,

    def land(self, sent: Any) -> None: ...  # and what is computed from now on may read them

    def hold(self, behind: Mark) -> None: ...  # what is sent from now on starts behind it

    def mark(self) -> Mark: ...  # the last launch so far

    def table(self, layer: int, places: NDArray[np.int32]) -> None: ...  # the card's own table, for what is computed from now on

    def finish(self, out: Any) -> Any: ...  # a layer's sums, rounded once

    # A step's begin and end. Its buffers lie behind the first ``places`` of the pool.
    def open(self, rows: int, places: int, table: NDArray[np.int32]) -> None: ...  # copies from now on are behind every launch so far

    def close(self) -> None: ...


class Processor(Protocol):
    def pace(self) -> Pace: ...  # what the next layer is divided by; behind the routes of that layer, before it asks

    def begin(self, x: Any) -> None: ...  # the layer's rows start on their way, before anybody knows whether they are asked for

    def ask(self, layer: int, experts: Sequence[int], routes: Routes, x: Any) -> Any: ...  # called for every layer; None where ``experts`` is empty

    def fetch(self, asked: Any) -> None: ...  # the answer's way is queued; called once, behind the layer's own records

    def here(self, asked: Any) -> Mark: ...  # behind it the answer has reached the card

    def add(self, asked: Any, out: Any) -> None: ...  # waits for the answer, then adds it on the card

    def ahead(self) -> int: ...  # so many experts PCIe has time for before the next layer's routes are known; the same number on all four cards

    def close(self) -> None: ...  # a step's end: every answer has come, or this raises


def batches(experts: Sequence[int], most: int) -> Iterator[Sequence[int]]:
    for i in range(0, len(experts), most):
        yield experts[i : i + most]


@dataclass(frozen=True, slots=True)
class Early:
    """Experts of a layer that are on their way before its routes are known. No table names them yet."""

    layer: int
    places: dict[int, int]
    sent: Any


class OneChunk:
    """The experts of a step whose rows go through all layers at once."""

    def __init__(self, card: Card, processor: Processor | None, batch: int, ahead: int = 0, decay: float = DECAY) -> None:
        """``processor`` None: everything that is missing comes over PCIe. ``batch``: experts that land before their rows are computed.
        ``ahead``: the most experts of the next layer that come before its routes are known; it takes a processor, for the four workers
        agree on their number through its box."""
        if batch < 1 or ahead < 0 or (ahead and processor is None):
            raise ValueError(f"a batch of {batch} experts, {ahead} ahead{'' if processor else ', no processor'}")
        self.card, self.processor, self.batch, self.ahead, self.decay = card, processor, batch, ahead, decay
        self.books: Books | None = None
        self.score: NDArray[np.float64] | None = None
        self.early: Early | None = None

    @property
    def spare(self) -> int:
        """Free places that a step needs: one batch lands while another is computed, and then the next layer's."""
        return 2 * self.batch + self.ahead

    def begin(self, books: Books, score: NDArray[np.float64]) -> None:
        """The pool is the prompt's until ``end``. ``score``: [40, 384], the worth of every expert so far."""
        if self.books is not None:
            raise RuntimeError("a prompt step begins inside another")
        if len(books.free) < self.spare:
            raise ValueError(f"{len(books.free)} free places for batches of {self.batch} and {self.ahead} ahead")
        self.books, self.score = books, score

    def end(self) -> tuple[Books, NDArray[np.float64]]:
        books, score = self.books, self.score
        if books is None or score is None:
            raise RuntimeError("no prompt step is open")
        if self.early is not None:  # for a layer that this step did not run
            layer, places = self.early.layer, self.early.places
            self.card.land(self.early.sent)
            books.settle(layer, places, score[layer], self.card.mark())
            self.card.table(layer, books.place[layer])
        self.books = self.score = self.early = None
        return books, score

    def _go_ahead(self, layer: int, books: Books, worth: NDArray[np.float64], asked: Any) -> None:
        """Those of ``layer`` that are not here and were used most lately. They go behind the answer to ``asked``, which takes the same way."""
        assert self.processor is not None
        likely = np.flatnonzero(books.missing(layer) & (worth > 0))
        experts = likely[np.argsort(-worth[likely], kind="stable")][: min(self.processor.ahead(), self.ahead)].tolist()
        if experts:
            if asked is not None:
                self.card.hold(self.processor.here(asked))
            places, behind = books.take(len(experts))
            came = dict(zip(experts, places, strict=True))
            self.early = Early(layer, came, self.card.send([Copy(layer, e, p) for e, p in sorted(came.items())], behind))

    def forward(self, layer: int, x: Any, ids: Any, weights: Any) -> Any:
        books, score, card = self.books, self.score, self.card
        if books is None or score is None:
            raise RuntimeError(f"layer {layer}: a prompt's experts outside a prompt step")
        card.begin(ids, weights)
        if self.processor is not None:
            self.processor.begin(x)
        out, changed = card.compute(layer, None, x, ids, weights, None), False
        routes = card.routes()
        worth = score[layer] = routes.worth(score[layer], self.decay)
        early, self.early = self.early, None
        if early is not None and early.layer != layer:
            raise RuntimeError(f"experts of layer {early.layer} came ahead, and layer {layer} runs")
        rows, missing = routes.rows_of(), books.missing(layer)
        if early is not None:
            missing[list(early.places)] = False
        plan = split(rows, missing, self.processor.pace() if self.processor is not None else None)
        asked = self.processor.ask(layer, plan.processor, routes, x) if self.processor is not None else None
        for experts in batches(plan.bus, self.batch) if plan.bus or early is None else [()]:
            places, behind = books.take(len(experts))
            came = dict(zip(experts, places, strict=True))
            if came:
                card.bring([Copy(layer, e, p) for e, p in sorted(came.items())], behind)
            if early is not None:  # they are computed with the first batch, which lands behind them
                card.land(early.sent)
                came |= early.places
                early = None
            row = np.full(EXPERTS, books.absent, np.int32)
            row[list(came)] = list(came.values())
            if rows[list(came)].any():
                card.compute(layer, row, x, ids, weights, out)
            books.settle(layer, came, worth, card.mark())
            changed = True
        if changed:
            card.table(layer, books.place[layer])
        if asked is not None:
            assert self.processor is not None
            self.processor.fetch(asked)
        if self.ahead and layer + 1 < LAYERS:
            self._go_ahead(layer + 1, books, score[layer + 1], asked)
        if asked is not None:
            assert self.processor is not None
            self.processor.add(asked, out)
        return card.finish(out)


@dataclass(frozen=True, slots=True)
class Loan:
    """The pool, as whoever keeps it between prompts hands it over."""

    place: NDArray[np.int32]  # [40, 384], ``absent`` where an expert is not on the cards
    absent: int
    score: NDArray[np.float64]  # [40, 384], what each expert is worth so far
    places: int  # how many there are for experts; ``place`` names none behind them


class Lender(Protocol):
    """Owns the pool between prompt steps. All four workers borrow and give back at the same steps."""

    def borrow(self, rows: int) -> Loan: ...  # for a step of ``rows`` rows. What is computed and copied from now on comes behind the copies that the
    # lender began, and behind the loan's places there is room for the step's buffers

    def give_back(self, place: NDArray[np.int32], score: NDArray[np.float64]) -> None: ...  # behind the step's last launch


class Prompts:
    """One a card: the experts of its prompt steps."""

    def __init__(
        self, card: Card, lender: Lender, processor: Processor | None, batch: int, bare: Callable[[], bool] = lambda: False, ahead: int = 0, decay: float = DECAY
    ) -> None:
        """``bare``: for a test, a step begins with no expert on the cards (VLLM_V41_RAM_BARE). ``ahead``, ``decay``: OneChunk's."""
        self.card, self.lender, self.processor, self.chunk, self.bare = card, lender, processor, OneChunk(card, processor, batch, ahead, decay), bare

    @contextmanager
    def step(self, rows: int) -> Iterator[None]:
        """One forward of ``rows`` rows; behind an error nothing is given back, and the server ends."""
        loan = self.lender.borrow(rows)
        spare = loan.places if self.bare() else self.chunk.spare
        books = Books.lent(loan.place, loan.absent, loan.places, spare, loan.score)
        self.card.open(rows, loan.places, books.place)
        self.chunk.begin(books, loan.score.copy())
        yield
        books, score = self.chunk.end()
        self.card.close()
        if self.processor is not None:
            self.processor.close()
        self.lender.give_back(books.place, score)

    @property
    def open(self) -> bool:
        return self.chunk.books is not None


@dataclass(frozen=True, slots=True)
class PromptLayer:
    """What computes a layer's experts during a prompt step."""

    prompts: Prompts
    layer: int

    def forward(self, x: Any, ids: Any, weights: Any) -> Any:
        return self.prompts.chunk.forward(self.layer, x, ids, weights)
