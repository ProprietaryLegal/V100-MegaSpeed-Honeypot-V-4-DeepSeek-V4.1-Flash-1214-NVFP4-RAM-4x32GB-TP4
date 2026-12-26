# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP: a layer's experts for several prompt chunks one behind the other (models/deepseek_v41/sweep.py has the why).

The chunks of a step, its lanes, come to a layer in turn. Nobody asks what they want: eight chunks want 376 of a layer's 384 experts, two want
346. So all that are missing come, each once, while the cards compute the layer before:

    enter(l)     the rest of l's missing experts starts on its way, behind it those of l+1 as far as places are free
    forward      a lane's rows, in one pass, behind the copies of l; its routes go to the host
    leave(l)     the host has the routes of every lane: what each expert of l is worth now, and who gives way

Places. ``free`` ones and those of experts under way are the stream's; their number stays the same from layer to layer, so what l gives up
is what l+2 comes into. The last layers of a step that several lanes run give up only what is still wanted: their experts stay.

With a processor (VLLM_V41_RAM_TURNS) nobody has to guess: every lane stops behind its router, and then

    decide(l)    the routes of all lanes are one list. Of what is missing the experts with many rows come over PCIe, the processor computes
                 those with few where they lie (split.py), and behind the last copy and the processor's answer the likeliest of l+1 start on
                 their way, as many as cross before the lanes ask for l+1
    forward      the first lane's call computes the rows of every lane, each in one pass, and adds the processor's part; each call rounds its own

A layer that one lane runs, near a prompt's end, goes as every chunk's does (prompt.OneChunk), in the same books. So do the lanes of a layer that
have few rows between them (VLLM_V41_LAST_ROWS), one after the other, if there is no processor: all that a layer misses is far more than they want.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .books import Books, Free, Mark
from .layout import EXPERTS, LAYERS
from .prompt import Lender, OneChunk, Routes, batches
from .split import split
from .stream import Copy

BATCH = 32  # experts of one call to the stream: it waits for the last reader of any place among them
FEWEST = 2  # lanes that run a layer together. A test sets 1: a chunk of its own, too, gets every expert before one pass
FEW = 2046  # rows of all lanes from which they do so without a processor. With a quarter on the cards 288 experts of a layer are missing. Two lanes
# one after the other bring 195 at 288 rows each, 273 at 800, 294 at 1,000 (measured routes of a public text, layers 20 to 39)
RECORDS_A_LANE = 40  # at most, that cross PCIe while the cards compute a layer of one chunk: 28.5 ms, 0.71 ms a record (measured)


class WideCard(Protocol):
    """One card: what a step of several chunks asks of it beyond prompt.Card. Only ``routes`` waits on the host."""

    def begin(self, lane: int, ids: Any, weights: Any) -> None: ...  # a lane's routes start on their way to the host

    def routes(self, lane: int) -> Routes: ...

    def compute(self, layer: int, x: Any, ids: Any, weights: Any) -> Any: ...  # a lane's rows by the card's own table, in one pass, rounded once

    def add(self, lane: int, layer: int, x: Any, ids: Any, weights: Any) -> Any: ...  # the same into the lane's own FP32 sums, not rounded

    def rounded(self, sums: Any) -> Any: ...  # a lane's, once

    def bring(self, copies: list[Copy], behind: Mark) -> object: ...  # what the copies are through with; nobody waits for it yet

    def hold(self, behind: Mark) -> None: ...  # what is brought from now on is behind it

    def landed(self, copies: object) -> None: ...  # what is computed from now on is behind them

    def mark(self) -> Mark: ...  # the last launch so far

    def table(self, layer: int, places: NDArray[np.int32]) -> None: ...

    def open(self, rows: int, places: int, table: NDArray[np.int32]) -> None: ...  # a step: its buffers lie behind the first ``places``

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Idle:
    """Between two layers."""


@dataclass(slots=True)
class Alone:
    """Every lane runs the layer as a chunk of its own does."""

    layer: int
    lanes: int
    done: int = 0


@dataclass(slots=True)
class Wide:
    """Several lanes run the layer."""

    layer: int
    lanes: int
    came: dict[int, int]  # expert -> place: every one that was missing
    done: int = 0  # lanes whose rows are launched


@dataclass(slots=True)
class Telling:
    """The lanes say one after the other what they want of the layer."""

    layer: int
    lanes: int
    told: list[tuple[Any, Any, Any]] = field(default_factory=list)  # a lane's rows, experts and weights


@dataclass(slots=True)
class Decided:
    """What the lanes want is here, on its way, or asked of the processor."""

    layer: int
    told: list[tuple[Any, Any, Any]]
    came: dict[int, int]  # expert -> place
    landed: object | None  # behind it all of them are there
    asked: Any | None
    sums: list[Any] = field(default_factory=list)  # of every lane, from the first lane's call on
    done: int = 0


@dataclass(slots=True)
class Coming:
    """What is on its way to a layer."""

    places: dict[int, int] = field(default_factory=dict)  # expert -> place
    last: object | None = None  # behind it all of them have landed


def spare(missing: int, lanes: int, least: int) -> int:
    """How many places the stream wants where a layer misses so many experts: those of the layer that is computed, and of the next one as many
    as cross meanwhile. ``least``: what a layer of one lane needs (OneChunk.spare)."""
    return max(least, min(2 * missing, missing + RECORDS_A_LANE * lanes))


def together(rows: Sequence[int], processor: bool) -> bool:
    """Whether lanes with so many rows run a layer's experts together."""
    return len(rows) >= FEWEST and (processor or FEWEST == 1 or sum(rows) >= FEW)


def lent(place: NDArray[np.int32], absent: int, places: int, worth: NDArray[np.float64], wide: Mapping[int, int], least: int) -> Books:
    """The pool as such a step gets it. ``wide``: the layers whose lanes run them together, and how many they are."""
    free = least
    while True:  # whoever leaves for the stream is missing too; a layer misses EXPERTS at most, so this ends
        books = Books.lent(place, absent, places, free, worth)
        wanted = max((spare(int(books.missing(layer).sum()), lanes, least) for layer, lanes in wide.items()), default=free)
        if wanted <= free:
            return books
        free = wanted


def settle(books: Books, layer: int, came: Mapping[int, int], worth: NDArray[np.float64], behind: Mark, leaving: int) -> None:
    """Books.settle where fewer may leave than came."""
    row = books.place[layer]
    if any(row[e] != books.absent for e in came) or not 0 <= leaving <= len(came):
        raise ValueError(f"layer {layer}: {leaving} of {len(came)} experts give way, or one came that was there")
    row[list(came)] = list(came.values())
    here = np.flatnonzero(row != books.absent)
    gone = here[np.argsort(worth[here], kind="stable")][:leaving]
    books.free.extend(Free(int(p), behind) for p in row[gone])
    row[gone] = books.absent


class Sweep:
    """One a card: the experts of its steps of several chunks."""

    def __init__(
        self, card: WideCard, lender: Lender, chunk: OneChunk, settled: Callable[[], None] = lambda: None, bare: Callable[[], bool] = lambda: False
    ) -> None:
        """``chunk``: what computes a layer for one lane. ``settled``: a step's end, for the processor's part of it. ``bare``: as Prompts has it."""
        self.card, self.lender, self.chunk, self.settled, self.bare = card, lender, chunk, settled, bare
        self.lanes: tuple[int, ...] = ()  # of the open step, by layer
        self.wide: dict[int, int] = {}  # the layers among them whose lanes go together
        self.now: Idle | Alone | Wide | Telling | Decided = Idle()
        self.coming: dict[int, Coming] = {}

    @property
    def open(self) -> bool:
        return bool(self.lanes)

    @contextmanager
    def step(self, rows: int, lanes: Sequence[Sequence[int]]) -> Iterator[None]:
        """One forward of ``rows`` rows; ``lanes``: the rows of each chunk that runs a layer's experts, layer by layer. Behind an error nothing
        is given back, and the server ends."""
        wide = {layer: len(each) for layer, each in enumerate(lanes) if together(each, self.chunk.processor is not None)}
        if self.open or len(lanes) != LAYERS or max(map(len, lanes)) < FEWEST:
            raise ValueError(f"a step of {rows} rows with lanes {tuple(lanes)}, while {self.now} is there")
        loan = self.lender.borrow(rows)
        books = lent(loan.place, loan.absent, loan.places, loan.score, wide, loan.places if self.bare() else self.chunk.spare)
        self.card.open(rows, loan.places, books.place)
        self.chunk.begin(books, loan.score.copy())
        self.lanes, self.wide = tuple(map(len, lanes)), wide
        yield
        if self.coming or not isinstance(self.now, Idle):
            raise RuntimeError(f"a step ends in {self.now}, with experts on their way to the layers {sorted(self.coming)}")
        self.lanes, self.wide = (), {}
        books, score = self.chunk.end()
        self.card.close()
        self.settled()
        self.lender.give_back(books.place, score)

    def asks(self, layer: int) -> bool:
        """Whether the lanes of this layer stop behind their routers."""
        return self.chunk.processor is not None and layer in self.wide

    # -- a layer ---------------------------------------------------------------------------------------------------------------------
    def enter(self, layer: int) -> None:
        """Before the first lane's rows of a layer."""
        if not isinstance(self.now, Idle):
            raise RuntimeError(f"layer {layer} begins in {self.now}")
        lanes = self.lanes[layer]
        if layer not in self.wide:
            self.now = Alone(layer, lanes) if lanes else Idle()
            return
        if self.asks(layer):
            self.now = Telling(layer, lanes)
            return
        books = self._books()
        self._fetch(layer, len(books.free))
        came = self.coming[layer].places
        if len(came) != int(books.missing(layer).sum()):
            raise RuntimeError(f"layer {layer}: {len(came)} experts on their way, {int(books.missing(layer).sum())} are missing")
        self.now = Wide(layer, lanes, came)
        if self._next(layer):
            self._fetch(layer + 1, len(books.free))

    def tell(self, layer: int, x: Any, ids: Any, weights: Any) -> None:
        """A lane's routes are known on the card. Its rows stay where they are until its ``forward``."""
        now = self.now
        if not isinstance(now, Telling) or now.layer != layer or len(now.told) == now.lanes:
            raise RuntimeError(f"a lane says what it wants of layer {layer} in {type(now).__name__}")
        self.card.begin(len(now.told), ids, weights)
        now.told.append((x, ids, weights))

    def decide(self, layer: int) -> None:
        """Behind the last lane's router: who brings and who computes what."""
        now, processor, books = self.now, self.chunk.processor, self._books()
        if processor is None or not isinstance(now, Telling) or now.layer != layer or len(now.told) != now.lanes:
            raise RuntimeError(f"nothing to decide about layer {layer} in {type(now).__name__}")
        rows = [x for x, _, _ in now.told]
        processor.begin(*rows)
        each = [self.card.routes(lane) for lane in range(now.lanes)]
        score = self._score()
        for routes in each:  # in the order of the text
            score[layer] = routes.worth(score[layer], self.chunk.decay)
        whole = Routes(np.concatenate([r.experts for r in each]), np.concatenate([r.weights for r in each]))
        early = self.coming.pop(layer, Coming())
        missing = books.missing(layer)
        missing[list(early.places)] = False
        plan = split(whole.rows_of(), missing, processor.pace())
        asked = processor.ask(layer, plan.processor, whole, *rows)
        self._send(layer, plan.bus, early)
        if asked is not None:
            processor.fetch(asked)
        self.now = Decided(layer, now.told, early.places, early.last, asked)
        if self._next(layer):
            if asked is not None:
                self.card.hold(processor.here(asked))
            self._ahead(layer + 1, min(len(books.free), RECORDS_A_LANE * now.lanes, processor.ahead()))

    def _together(self, now: Decided) -> None:
        """The rows of every lane by the experts that are here or came, then the processor's part."""
        if now.landed is not None:
            self.card.landed(now.landed)
        row = self._books().place[now.layer].copy()
        row[list(now.came)] = list(now.came.values())
        self.card.table(now.layer, row)
        now.sums = [self.card.add(lane, now.layer, *told) for lane, told in enumerate(now.told)]
        if now.asked is not None:
            assert self.chunk.processor is not None
            self.chunk.processor.add(now.asked, *now.sums)

    def forward(self, layer: int, x: Any, ids: Any, weights: Any) -> Any:
        match self.now:
            case Decided(layer=at, told=told, done=done) as now if at == layer and done < len(told) and len(x) == len(told[done][0]):
                if done == 0:
                    self._together(now)
                now.done += 1
                return self.card.rounded(now.sums[done])
            case Alone(layer=at, lanes=lanes, done=done) as alone if at == layer and done < lanes:
                alone.done += 1
                return self.chunk.forward(layer, x, ids, weights)
            case Wide(layer=at, lanes=lanes, done=done) if at == layer and done < lanes:
                card = self.card
                card.begin(done, ids, weights)
                if done == 0:
                    if (last := self.coming[layer].last) is not None:
                        card.landed(last)
                    row = self._books().place[layer].copy()
                    row[list(self.now.came)] = list(self.now.came.values())
                    card.table(layer, row)
                self.now.done += 1
                return card.compute(layer, x, ids, weights)
        raise RuntimeError(f"rows of layer {layer} in {self.now}")

    def leave(self, layer: int) -> None:
        """Behind the last lane's rows of a layer."""
        now, self.now = self.now, Idle()
        match now:
            case Alone(layer=at, lanes=lanes, done=done) if at == layer and done == lanes:
                return
            case Idle() if self.lanes[layer] == 0:
                return
            case Wide(layer=at, lanes=lanes, came=came, done=done) if at == layer and done == lanes:
                behind = self.card.mark()
                score = self._score()
                for lane in range(lanes):  # in the order of the text
                    routes = self.card.routes(lane)
                    score[layer] = routes.worth(score[layer], self.chunk.decay)
                del self.coming[layer]
                self._settle(layer, came, score[layer], behind)
                self.card.table(layer, self._books().place[layer])
                return
            case Decided(layer=at, told=told, came=came, done=done) if at == layer and done == len(told):
                self._settle(layer, came, self._score()[layer], self.card.mark())
                self.card.table(layer, self._books().place[layer])
                return
        raise RuntimeError(f"layer {layer} ends in {type(now).__name__}")

    # --------------------------------------------------------------------------------------------------------------------------------
    def _books(self) -> Books:
        if self.chunk.books is None:
            raise RuntimeError("no prompt step is open")
        return self.chunk.books

    def _score(self) -> NDArray[np.float64]:
        if self.chunk.score is None:
            raise RuntimeError("no prompt step is open")
        return self.chunk.score

    def _next(self, layer: int) -> bool:
        """Whether several lanes run the layer behind this one."""
        return layer + 1 in self.wide

    def _fetch(self, layer: int, most: int) -> None:
        """Up to ``most`` of the layer's experts that are neither here nor on their way."""
        coming = self.coming.setdefault(layer, Coming())
        missing = [e for e in np.flatnonzero(self._books().missing(layer)).tolist() if e not in coming.places]
        self._send(layer, missing[:most], coming)

    def _ahead(self, layer: int, most: int) -> None:
        """Before anybody has asked: the missing experts of the layer that the text before used most."""
        missing, worth = np.flatnonzero(self._books().missing(layer)), self._score()[layer]
        likely = missing[np.argsort(-worth[missing], kind="stable")][:most]
        self._send(layer, likely.tolist(), self.coming.setdefault(layer, Coming()))

    def _send(self, layer: int, wanted: Sequence[int], coming: Coming) -> None:
        for experts in batches(wanted, BATCH):
            places, behind = self._books().take(len(experts))
            came = dict(zip(experts, places, strict=True))
            coming.last = self.card.bring([Copy(layer, e, p) for e, p in came.items()], behind)
            coming.places |= came

    def _settle(self, layer: int, came: dict[int, int], worth: NDArray[np.float64], behind: Mark) -> None:
        """Of all experts of the layer, which are here now, those of least worth give way: as many as came, or fewer where the layers to come
        want fewer places than are free then."""
        books = self._books()
        wide = [k for k in self.wide if k > layer]
        under_way = sum(len(c.places) for c in self.coming.values())
        wanted = max(self.chunk.spare, sum(int(books.missing(k).sum()) for k in wide) - under_way)
        settle(books, layer, came, worth, behind, min(len(came), max(0, wanted - len(books.free))))
