# SPDX-License-Identifier: Apache-2.0
"""The prompt's experts (experts/v41ram): the order of copies, launches and askings, without a card.

A card is two streams here. Every launch and copy has a number on its stream, and each stream knows up to which number of the other
it has waited. A launch that reads a place must be behind the copy that filled it; a copy must be behind every launch that read what it
overwrites. The arithmetic is real: an expert's row is a number that only it gives, so a sum tells who was computed how often.
"""

from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import attach
from vllm.model_executor.layers.fused_moe.experts.v41ram import prompt as prompt_module
from vllm.model_executor.layers.fused_moe.experts.v41ram import turn_side
from vllm.model_executor.layers.fused_moe.experts.v41ram.books import EXPERTS, LAYERS, Books, Mark
from vllm.model_executor.layers.fused_moe.experts.v41ram.prompt import Loan, OneChunk, PromptLayer, Prompts, Routes
from vllm.model_executor.layers.fused_moe.experts.v41ram.split import BY_ROWS, MOST_ROUTES, MOST_ROWS, Pace, split
from vllm.model_executor.layers.fused_moe.experts.v41ram.stream import RECORD, Copy, Run, Stream, runs

PACE = Pace(record=0.71, expert=0.29, start=0.6)


def value(layer: int, expert: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0 + layer * EXPERTS + expert)


class Unordered(AssertionError):
    pass


class FakeCard:
    """Two streams, a pool that knows what each place holds, and who may read it when."""

    def __init__(self, place: np.ndarray, count: int) -> None:
        self.count = count
        self.rows = place.copy()  # the table on the card
        self.holds: dict[int, tuple[int, int]] = {}
        for layer, expert in zip(*np.nonzero(place != count), strict=True):
            self.holds[int(place[layer, expert])] = (int(layer), int(expert))
        self.now = {"compute": 0, "side": 0}
        self.knows = {"compute": 0, "side": 0}  # of the other stream
        self.written: dict[int, int] = {}  # place -> number of the copy on the side stream
        self.read: dict[int, int] = {}  # place -> number of the last launch that read it
        self.asked: tuple[np.ndarray, np.ndarray] | None = None
        self.held: list[int] = []  # the answers that copies were put behind
        self.log: list[tuple[str, int]] = []  # with a processor's in one: calls_of
        self.copies = 0

    def begin(self, ids, weights) -> None:
        self.asked = ids, weights

    def routes(self) -> Routes:
        assert self.asked is not None
        return Routes(*self.asked)

    def compute(self, layer, places, x, ids, weights, out):
        self.now["compute"] += 1
        row = self.rows[layer] if places is None else places
        total = np.zeros(len(ids)) if out is None else out
        there = row[ids] != self.count
        for place in np.unique(row[ids][there]).tolist():
            expert = int(np.flatnonzero(row == place)[0])
            if self.holds.get(place) != (layer, expert):
                raise Unordered(f"place {place} holds {self.holds.get(place)}, not {(layer, expert)}")
            if self.written.get(place, 0) > self.knows["compute"]:
                raise Unordered(f"place {place} is read before its record is known to have landed")
            self.read[place] = self.now["compute"]
        total += (there * weights * value(layer, ids)).sum(1) * x
        return total

    def bring(self, copies: list[Copy], behind: Mark) -> None:
        self.land(self.send(copies, behind))

    def hold(self, behind: Mark) -> None:
        self.held.append(behind.number)
        self.log.append(("hold", 0))

    def land(self, sent: int) -> None:
        self.knows["compute"] = max(self.knows["compute"], sent)

    def send(self, copies: list[Copy], behind: Mark) -> int:
        self.log += [("copy", c.layer) for c in copies]
        self.knows["side"] = max(self.knows["side"], behind.number)
        for c in copies:
            self.now["side"] += 1
            if self.read.get(c.place, 0) > self.knows["side"]:
                raise Unordered(f"place {c.place} is overwritten under a launch that reads it")
            self.holds[c.place] = (c.layer, c.expert)
            self.written[c.place] = self.now["side"]
        self.copies += len(copies)
        return self.now["side"]

    def mark(self) -> Mark:
        return Mark(self.now["compute"])

    def table(self, layer, places) -> None:
        self.rows[layer] = places

    def finish(self, out):
        return out


class FakeProcessor:
    def __init__(self, ahead: int = 0) -> None:
        self.experts, self.answers, self.fetched, self._ahead = 0, 0, 0, ahead
        self.log: list[tuple[str, int]] = []

    def ahead(self) -> int:
        return self._ahead

    def pace(self) -> Pace:
        return PACE

    def begin(self, x) -> None:
        self.x = x

    def ask(self, layer, experts, routes, x):
        self.log.append(("ask", layer))
        assert self.x is x
        if not experts:
            return None
        self.experts += len(experts)
        self.answers += 1
        mine = np.isin(routes.experts, experts)
        rows = np.bincount(routes.experts[mine], minlength=EXPERTS)
        assert rows.max() <= MOST_ROWS and mine.sum() <= MOST_ROUTES
        return (mine * routes.weights * value(layer, routes.experts)).sum(1) * x

    def fetch(self, asked) -> None:
        assert self.fetched == self.answers - 1, "the sums are fetched twice or not at all"
        self.fetched = self.answers
        self.log.append(("fetch", 0))

    def here(self, asked) -> Mark:
        assert self.fetched == self.answers, "nobody has fetched the sums"
        return Mark(self.answers)

    def add(self, asked, out) -> None:
        assert self.fetched == self.answers, "nobody has fetched the sums"
        self.log.append(("add", 0))
        out += asked


class GetsNothing(FakeProcessor):
    """So slow that every missing expert comes over PCIe."""

    def pace(self) -> Pace:
        return Pace(0.7, 1e6, 1e6)


def calls_of(log: list[tuple[str, int]]) -> dict[int, list[str]]:
    """By layer, from its list on: every kind of call where it comes first and where another one was between. A copy is the layer's own or ahead for the next."""
    out: dict[int, list[str]] = {}
    for what, layer in log:
        if what == "ask":
            now = out[layer] = []
            own = layer
        elif out:
            word = what if what != "copy" else "own" if layer == own else "ahead"
            if now[-1:] != [word]:
                now.append(word)
    return out


ORDER = ["own", "fetch", "hold", "ahead", "add"]


def pool(rng: np.random.Generator, held: int, free: int) -> tuple[np.ndarray, int, list[int]]:
    """``held`` experts of any layers, scattered over a pool with ``free`` places more."""
    count = held + free
    order = rng.permutation(count).astype(np.int32)
    place = np.full(LAYERS * EXPERTS, count, np.int32)
    place[rng.choice(LAYERS * EXPERTS, held, replace=False)] = order[:held]
    return place.reshape(LAYERS, EXPERTS), count, order[held:].tolist()


def step(rng: np.random.Generator, rows: int, skew: float) -> tuple[np.ndarray, np.ndarray]:
    """Six different experts a row, some of them much more often than others."""
    use = rng.permutation(np.arange(1, EXPERTS + 1) ** -skew)
    keys = rng.gumbel(size=(rows, EXPERTS)) + np.log(use)
    ids = np.argsort(-keys, axis=1)[:, :6].astype(np.int32)
    return ids, rng.random((rows, 6)).astype(np.float32)


def run(seed: int, rows: int, held: int, free: int, batch: int, processor: bool, layers: int = LAYERS, ahead: int = 0) -> tuple[FakeCard, FakeProcessor, Books]:
    rng = np.random.default_rng(seed)
    place, count, empty = pool(rng, held, free)
    card, cpu = FakeCard(place, count), FakeProcessor(ahead)
    prompts = OneChunk(card, cpu if processor else None, batch, ahead)
    books = Books(place, count, count, empty)
    score = np.zeros((LAYERS, EXPERTS))
    for _ in range(2):  # two steps one after the other
        prompts.begin(books, score.copy())
        for layer in range(layers):
            ids, weights = step(rng, rows, 0.8)
            x = 1.0 + rng.random(rows)
            before = int((books.place[layer] != count).sum())
            early = 0 if prompts.early is None else len(prompts.early.places)
            assert early == (min(ahead, int(((books.place[layer] == count) & (prompts.score[layer] > 0)).sum())) if layer else 0)
            out = prompts.forward(layer, x, ids, weights)
            np.testing.assert_allclose(out, (weights * value(layer, ids)).sum(1) * x, rtol=1e-12)
            on_the_way = 0 if prompts.early is None else len(prompts.early.places)
            assert int((books.place[layer] != count).sum()) == before and len(books.free) == free - on_the_way
            np.testing.assert_array_equal(card.rows[layer], books.place[layer])
        books, score = prompts.end()
        books.check()
        assert len(books.free) == free
        np.testing.assert_array_equal(card.rows, books.place)
        assert (score[:layers].sum(1) > 0).all()
        for layer, expert in zip(*np.nonzero(books.place != count), strict=True):
            assert card.holds[int(books.place[layer, expert])] == (layer, expert)
    return card, cpu, books


@pytest.mark.parametrize(("rows", "layers"), ((7, 40), (64, 40), (877, 12), (4092, 4)))
@pytest.mark.parametrize("processor", (False, True))
def test_every_route_is_computed_once_and_no_place_changes_under_a_reader(rows: int, layers: int, processor: bool) -> None:
    card, cpu, _ = run(rows, rows, held=2000, free=96, batch=24, processor=processor, layers=layers)
    assert card.copies > 0
    assert (cpu.experts > 0) == processor


@pytest.mark.parametrize(("rows", "layers"), ((7, 40), (300, 40), (877, 12)))
def test_experts_of_the_next_layer_come_before_its_routes(rows: int, layers: int) -> None:
    card, cpu, _ = run(rows, rows, held=2000, free=2 * 24 + 9, batch=24, processor=True, layers=layers, ahead=9)
    alone, all_by_itself, _ = run(rows, rows, held=2000, free=2 * 24 + 9, batch=24, processor=True, layers=layers)
    assert cpu.experts < all_by_itself.experts  # what is there already the processor need not compute


def test_what_came_ahead_for_a_layer_that_does_not_run_is_settled() -> None:
    """A chunk far from its prompt's end stops behind layer 20."""
    rng = np.random.default_rng(12)
    place, count, empty = pool(rng, 2000, 60)
    card, prompts = FakeCard(place, count), None
    prompts = OneChunk(card, FakeProcessor(10), 24, 10)
    score = rng.random((LAYERS, EXPERTS))
    prompts.begin(Books(place, count, count, empty), score)
    for layer in range(21):
        ids, weights = step(rng, 300, 0.8)
        prompts.forward(layer, np.ones(300), ids, weights)
    assert prompts.early is not None and prompts.early.layer == 21
    before = place[21] != count
    books, _ = prompts.end()
    books.check()
    assert prompts.early is None and len(books.free) == 60 and (books.place[21] != count).sum() == before.sum()
    np.testing.assert_array_equal(card.rows, books.place)
    held = books.place[21] != count
    assert (held & ~before).any() and score[21][held].min() >= np.sort(score[21][before])[0]


@pytest.mark.parametrize("decay", [None, 0.95])
def test_a_use_counts_less_with_every_row_that_follows(decay) -> None:
    rng = np.random.default_rng(14)
    place, count, empty = pool(rng, 2000, 60)
    prompts = OneChunk(FakeCard(place, count), None, 24) if decay is None else OneChunk(FakeCard(place, count), None, 24, decay=decay)
    score = rng.random((LAYERS, EXPERTS))
    worth = score[7].copy()
    prompts.begin(Books(place, count, count, empty), score)
    ids, weights = step(rng, 300, 0.8)
    prompts.forward(7, np.ones(300), ids, weights)
    for row in ids:
        worth *= decay or 0.997
        worth[row] += 1
    np.testing.assert_allclose(prompts.end()[1][7], worth, rtol=1e-9)


def test_free_places_for_two_batches_are_enough() -> None:
    run(3, 877, held=1500, free=16, batch=8, processor=False, layers=6)


def test_a_layer_keeps_what_its_last_rows_want() -> None:
    rng = np.random.default_rng(5)
    place, count, empty = pool(rng, 4000, 200)
    prompts = OneChunk(FakeCard(place, count), None, 100)
    prompts.begin(Books(place, count, count, empty), np.zeros((LAYERS, EXPERTS)))
    ids, weights = step(rng, 877, 0.8)
    prompts.forward(0, np.ones(877), ids, weights)
    books, score = prompts.end()
    held = books.place[0] != count
    assert score[0][held].min() >= score[0][~held].max()


class StepCard(FakeCard):
    """With a step's begin and end: behind the loan's places lie the step's buffers, whoever reads an expert there reads garbage."""

    BUFFERS = 30

    def open(self, rows, places, table) -> None:
        self.rows[:] = table
        self.knows["side"] = self.now["compute"]
        for place in range(places, self.count):
            self.holds.pop(place, None)

    def close(self) -> None:
        pass


class Keeper:
    """Owns the pool between the steps."""

    def __init__(self, place: np.ndarray, count: int, score: np.ndarray) -> None:
        self.loan, self.out = Loan(place, count, score, count - StepCard.BUFFERS), False

    def borrow(self, rows) -> Loan:
        assert not self.out
        self.out = True
        return self.loan

    def give_back(self, place, score) -> None:
        assert self.out
        self.loan, self.out = replace(self.loan, place=place.copy(), score=score), False


def test_steps_borrow_the_pool_and_give_it_back() -> None:
    rng = np.random.default_rng(8)
    place, count, _ = pool(rng, 1500, 20)
    score = rng.random((LAYERS, EXPERTS))
    card, keeper = StepCard(place, count), Keeper(place, count, score)
    prompts = Prompts(card, keeper, None, 24)
    usable = count - StepCard.BUFFERS
    for rows in (300, 40):
        before = keeper.loan
        with prompts.step(rows):
            assert prompts.open and keeper.out
            for layer in (0, 1, 2, 39):
                n = rows if layer < 39 else 32  # a prompt's last layers run fewer rows
                ids, weights = step(rng, n, 0.8)
                out = PromptLayer(prompts, layer).forward(np.ones(n), ids, weights)
                np.testing.assert_allclose(out, (weights * value(layer, ids)).sum(1), rtol=1e-12)
        assert not prompts.open and not keeper.out
        after = keeper.loan
        named = after.place[after.place != count]
        assert named.max() < usable and len(named) == len(np.unique(named)) == usable - 48
        np.testing.assert_array_equal(card.rows, after.place)
        # the layers that did not run lost only what made room, and nobody of more worth than one who stayed
        idle = slice(3, 39)
        there, stays = before.place[idle] < usable, after.place[idle] != count
        assert not (stays & ~there).any()
        gone = before.score[idle][there & ~stays]
        assert not len(gone) or gone.max() <= before.score[idle][stays].min()


class ToldCard(StepCard):
    """And it tells what came, in which order, to which place."""

    def __init__(self, place: np.ndarray, count: int) -> None:
        super().__init__(place, count)
        self.told: list[tuple[int, int, int]] = []

    def bring(self, copies: list[Copy], behind: Mark) -> None:
        super().bring(copies, behind)
        self.told += [(c.layer, c.expert, c.place) for c in copies]


@pytest.mark.parametrize("bare", [True, False])
def test_a_bare_step_does_the_same_work_whatever_the_cards_held(bare: bool) -> None:
    """VLLM_V41_RAM_BARE: one text over two pools that hold other experts of other worth. The same experts come in the same order, so the sums are the same
    to the bit. Without it they are not: which part of a row's sum is added first is what the cards happened to hold. (The places may differ: which is
    free first depends on the experts' worth, and no sum depends on a place.)"""

    def reading(held: int) -> tuple[list[tuple[int, int]], np.ndarray]:
        rng, text = np.random.default_rng(held), np.random.default_rng(1)
        place, count, _ = pool(rng, 1500, 20)
        card, keeper = ToldCard(place, count), Keeper(place, count, rng.random((LAYERS, EXPERTS)))
        prompts, sums, wanted = Prompts(card, keeper, None, 24, lambda: bare), [], set()
        with prompts.step(300):
            for layer in range(LAYERS):
                ids, weights = step(text, 300, 0.8)
                wanted |= {(layer, int(e)) for e in np.unique(ids)}
                sums.append(PromptLayer(prompts, layer).forward(np.ones(300), ids, weights))
                np.testing.assert_allclose(sums[-1], (weights * value(layer, ids)).sum(1), rtol=1e-12)
        came = [(layer, expert) for layer, expert, _ in card.told]
        assert (set(came) == wanted and len(came) == len(wanted) and (keeper.loan.place == count).all()) if bare else set(came) < wanted
        return came, np.stack(sums)

    one, other = reading(11), reading(12)
    assert (one[0] == other[0]) is bare
    assert np.array_equal(one[1], other[1]) is bare


def test_a_step_that_fails_gives_nothing_back() -> None:
    rng = np.random.default_rng(9)
    place, count, _ = pool(rng, 1500, 20)
    keeper = Keeper(place, count, np.zeros((LAYERS, EXPERTS)))
    with pytest.raises(ZeroDivisionError), Prompts(StepCard(place, count), keeper, None, 24).step(300):
        raise ZeroDivisionError
    assert keeper.out


class NoWait(FakeCard):
    """Broken: launches do not wait for the copies."""

    def land(self, sent) -> None:
        pass


class NoBehind(FakeCard):
    """Broken: copies do not wait for the readers."""

    def send(self, copies, behind) -> int:
        return super().send(copies, Mark(0))


@pytest.mark.parametrize("broken", (NoWait, NoBehind))
def test_a_missing_wait_is_found(broken: type[FakeCard], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "FakeCard", broken)
    with pytest.raises(Unordered):
        run(1, 877, held=1500, free=48, batch=24, processor=False, layers=8)


def test_an_early_expert_that_nobody_waits_for_is_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broken: a layer reads what came ahead for it without a wait of its own."""
    forward = prompt_module.OneChunk.forward

    def hasty(self, layer, *rest):
        if self.early is not None:
            self.early = replace(self.early, sent=0)
        return forward(self, layer, *rest)

    monkeypatch.setattr(prompt_module.OneChunk, "forward", hasty)
    # so many experts are here that some layer brings no batch, whose landing would be behind the early ones'
    with pytest.raises(Unordered):
        for seed in range(20):
            run(seed, 60, held=14900, free=2 * 24 + 9, batch=24, processor=True, layers=12, ahead=9)


def test_places_free_too_early_are_found(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broken: a layer's leaving experts are given away behind the launch before the last."""
    settle = Books.settle
    monkeypatch.setattr(prompt_module.Books, "settle", lambda self, layer, came, worth, behind: settle(self, layer, came, worth, Mark(behind.number - 1)))
    with pytest.raises(Unordered):
        run(1, 877, held=1500, free=48, batch=24, processor=False, layers=8)


def test_split_ends_both_at_the_same_time() -> None:
    rng = np.random.default_rng(2)
    for _ in range(50):
        rows = (rng.geometric(rng.uniform(0.05, 0.6), EXPERTS) * (rng.random(EXPERTS) < 0.7)).astype(np.int64)
        missing = rng.random(EXPERTS) < 0.6
        got = split(rows, missing, PACE)
        assert sorted(got.bus + got.processor) == np.flatnonzero(missing & (rows > 0)).tolist()
        counts = rows[list(got.bus + got.processor)]
        assert (np.diff(counts) <= 0).all()

        def ends(k: int, order=got.bus + got.processor, rows=rows) -> float:
            mine = [rows[e] for e in order[k:]]
            if any(r > MOST_ROWS for r in mine) or sum(mine) > MOST_ROUTES:  # does not fit the box
                return np.inf
            return max(k * PACE.record, PACE.expert * sum(BY_ROWS[r - 1] for r in mine) + PACE.start if mine else 0.0)

        best = min(ends(k) for k in range(len(counts) + 1))
        assert got.ms == pytest.approx(best) and ends(len(got.bus)) == pytest.approx(best)


def test_the_table_by_rows_is_what_the_program_takes() -> None:
    """measured on the serving machine (3945WX, 16 threads on 8 cores, the lane by units, official experts), ms an expert, two runs each."""
    seen = {1: (0.465, 0.469), 2: (0.571, 0.482), 3: (0.570, 0.568), 4: (0.628, 0.600), 5: (0.718, 0.730), 6: (0.867, 0.783), 8: (1.240, 1.066), 12: (1.675, 1.564),
            18: (2.653, 2.194), 30: (4.089, 3.467), 60: (8.005, 7.137)}  # fmt: skip
    assert len(BY_ROWS) == MOST_ROWS and BY_ROWS[0] == 1.0 and (np.diff(BY_ROWS) > 0).all()
    for rows, times in seen.items():
        assert BY_ROWS[rows - 1] == pytest.approx(np.mean(times) / np.mean(seen[1]), rel=0.1), rows


def test_split_keeps_to_the_box() -> None:
    rows = np.full(EXPERTS, 40, np.int64)
    got = split(rows, np.ones(EXPERTS, bool), Pace(record=50.0, expert=0.001, start=0.0))
    assert len(got.processor) == MOST_ROUTES // 40
    rows[:] = MOST_ROWS + 1
    assert not split(rows, np.ones(EXPERTS, bool), PACE).processor


def test_neighbours_go_in_one_copy() -> None:
    copies = [Copy(2, 5, 10), Copy(2, 6, 11), Copy(2, 7, 12), Copy(2, 9, 13), Copy(3, 10, 14), Copy(3, 11, 16)]
    assert list(runs(copies, 8)) == [Run(copies[0], 3), Run(copies[3], 1), Run(copies[4], 1), Run(copies[5], 1)]
    assert [r.records for r in runs([Copy(0, e, e) for e in range(10)], 4)] == [4, 4, 2]
    assert not list(runs([], 4))
    # The store is registered 64 records at a time, and no copy may lie in two of these pieces.
    assert [(r.first.expert, r.records) for r in runs([Copy(0, e, e) for e in range(60, 140)], 8)] == [(60, 4), *((e, 8) for e in range(64, 136, 8)), (136, 4)]
    assert RECORD == 1152 * 2560 + 1152 * 8 * 8 + 5120 * 288 + 5120 * 8  # codes, and a word of 8 bytes for up to 20 scales of a column


def test_the_stream_refuses_a_place_twice_or_outside() -> None:
    stream = Stream.__new__(Stream)
    stream.places = type("Pool", (), {"count": 4})()
    with pytest.raises(ValueError, match="one place"):
        stream.bring([Copy(0, 1, 2), Copy(0, 2, 2)], None)
    with pytest.raises(ValueError, match="outside"):
        stream.bring([Copy(0, 1, 4)], None)


def box_file(tmp_path: Path) -> Path:
    path = tmp_path / "turnbox"
    with path.open("wb") as f:
        f.truncate(turn_side.SIZE)
    return path


def test_the_list_names_every_asked_route_once() -> None:
    rng = np.random.default_rng(4)
    for rows, asked in ((7, 3), (877, 88), (4092, 60)):
        ids, weights = step(rng, rows, 0.8)
        routes = Routes(ids, weights)
        wanted = np.flatnonzero(np.bincount(ids.ravel(), minlength=EXPERTS))
        experts = rng.permutation(wanted)[:asked].tolist()
        made, at = turn_side.the_list(5, 9, experts, routes)
        n, of = int(made["routes"]), made["first"].astype(int)
        assert (int(made["layer"]), int(made["copy"]), int(made["experts"]), int(made["rows"])) == (5, 9, len(experts), len(at))
        told = [(int(e), int(made["row"][i]), float(made["weight"][i])) for k, e in enumerate(experts) for i in range(of[k], of[k + 1])]
        assert made["expert"][: len(experts)].tolist() == experts and len(told) == n
        assert sorted(told) == sorted((int(e), r, float(w)) for r in range(rows) for e, w in zip(ids[r], weights[r], strict=True) if e in experts)
        assert at.tolist() == sorted({r for _, r, _ in told})
        # The same list for a box that gets the asked rows alone.
        alone, same = turn_side.the_list(5, 9, experts, routes, gathered=True)
        assert same.tolist() == at.tolist() and at[alone["row"][:n]].tolist() == made["row"][:n].tolist()
        assert all((alone[name] == made[name]).all() for name in made.dtype.names if name != "row")
        other = made.copy()
        other["weight"][n - 1] += 0.5
        assert turn_side.digest(other) != turn_side.digest(made)


def bare(side: turn_side.TurnSide) -> None:
    """What a side without a card starts from."""
    side._pace, side._units, side._awaited, side._each, side._gap, side._step = turn_side.BEFORE, 0.0, turn_side.BEFORE.start, 0.0, 0.0, 0
    side._fetched, side._ready, side._waiting, side._fetch = None, None, False, lambda n: None


@pytest.mark.parametrize("broken", (False, True))
def test_four_workers_divide_by_the_same_pace(tmp_path: Path, broken: bool) -> None:
    """One may be a whole turn ahead of another: it has told the next list while the other still looks at the last turn's figures."""
    path, rng = box_file(tmp_path), np.random.default_rng(6)
    sides = []
    for card in range(4):
        side = turn_side.TurnSide.__new__(turn_side.TurnSide)
        side.box, side.card, side.turn, side.copies = turn_side.TurnBox(path), card, 0, 0
        bare(side)
        side.bus_ms, side._since_the_last = lambda: float(rng.uniform(0.5, 1.0)), lambda layer: float(rng.uniform(0.0, 4.0))
        if broken:  # the same words for even and odd turns
            side.box.bus, side.box.between = (np.lib.stride_tricks.as_strided(of[0], (2, 4), (0, 4)) for of in (side.box.bus, side.box.between))
        sides.append(side)
    program = turn_side.TurnBox(path)
    took = np.ndarray(3, np.uint32, program._map, turn_side.TOOK)
    ids, weights = step(rng, 877, 0.8)
    seen = []
    for _ in range(30):
        paces = []
        for card in rng.permutation(4):
            paces.append((sides[card].pace(), sides[card].ahead()))
            sides[card].ask(3, np.unique(ids)[:20].tolist(), Routes(ids, weights), ids)
        took[:] = rng.integers(100, 40000, 3)
        seen.append(len(set(paces)))
    assert (max(seen) > 1) == broken


def test_one_late_card_does_not_teach_a_slow_start(tmp_path: Path) -> None:
    """The rows are 0.5 ms behind the list. A worker that lost its processor for half a second says nothing about the next layer; rows that are late time and again do."""
    side = turn_side.TurnSide.__new__(turn_side.TurnSide)
    side.box, side.card, side.turn, side.copies = turn_side.TurnBox(box_file(tmp_path)), 0, 0, 0
    bare(side)
    side.bus_ms = lambda: 0.7
    took = np.ndarray(3, np.uint32, side.box._map, turn_side.TOOK)
    ids, weights = step(np.random.default_rng(8), 877, 0.8)

    def after(*rows_ms: float) -> float:
        for ms in rows_ms:
            side.pace()
            side.ask(3, np.unique(ids)[:20].tolist(), Routes(ids, weights), ids)
            took[:] = round(ms * 1000), 10000, 10
        return side.pace().start

    assert after(*[0.5] * 10) == pytest.approx(0.5, abs=0.01)
    assert after(500.0) < 0.6 and after(0.5) < 0.6
    assert after(*[4.0] * 10) == pytest.approx(4.0, abs=0.1)


def test_two_late_waits_do_not_take_the_processor_away_for_good(tmp_path: Path) -> None:
    """Found by the checker 2026-12-26: only a list teaches, and behind two waits of 500 ms a prompt of 18 rows listed nothing in 379 layers."""
    side = turn_side.TurnSide.__new__(turn_side.TurnSide)
    side.box, side.card, side.turn, side.copies = turn_side.TurnBox(box_file(tmp_path)), 0, 0, 0
    bare(side)
    side.bus_ms, side.talk, rng = lambda: 0.7, None, np.random.default_rng(9)
    took = np.ndarray(3, np.uint32, side.box._map, turn_side.TOOK)

    def listed(rows_ms: float) -> int:
        ids, weights = step(rng, 18, 0.8)
        routes, missing = Routes(ids, weights), rng.random(EXPERTS) < 0.67
        plan = split(routes.rows_of(), missing, side.pace())
        side._waiting = True  # a layer that lists nothing has no rows under way
        side._gather = lambda *_: None
        side.ask(3, plan.processor, routes, ids)
        took[:] = round(rows_ms * 1000), round(0.3e3 * len(plan.processor)), 10
        return len(plan.processor)

    before = np.mean([listed(0.5) for _ in range(40)])
    listed(500.0), listed(500.0)
    after = [listed(0.5) for _ in range(40)]
    assert before > 5 and after[0] == 0 and np.mean(after[12:]) > 0.8 * before
    side._pace, side._units = Pace(0.7, 0.25, 0.1), 0.0  # faster than the first guess: a layer that misses nothing takes nothing of it away
    assert side.pace() == side.pace() == Pace(0.7, 0.25, 0.1)


class Clocked:
    """torch.cuda.Event with a time of its own."""

    def __init__(self, ms: float, there: bool = True) -> None:
        self.ms, self.there = ms, there

    def query(self) -> bool:
        return self.there

    def elapsed_time(self, end: "Clocked") -> float:
        return end.ms - self.ms


def test_so_many_go_ahead_as_cross_between_the_sums_and_the_next_rows(tmp_path: Path) -> None:
    """A record takes 0.8 ms. From a layer's sums to the next layer's rows it is 9.3 ms on this card and longer on the others: eleven records."""
    side = turn_side.TurnSide.__new__(turn_side.TurnSide)
    side.box, side.card, side.turn, side.copies = turn_side.TurnBox(box_file(tmp_path)), 0, 0, 0
    bare(side)
    took = np.ndarray(3, np.uint32, side.box._map, turn_side.TOOK)
    took[:] = 1000, 20000, 10
    side.bus_ms, now = lambda: 0.8, 0.0
    side._fetch = lambda n: Clocked(now + 30.0)  # the sums, 30 ms after the rows
    ids, weights = step(np.random.default_rng(1), 100, 0.8)

    def layers(*between: tuple[int, float], rows: int = 877) -> list[int]:
        nonlocal now
        seen = []
        for layer, ms in between:
            now += ms
            side._ready = Clocked(now)
            side.pace()
            side.box.bus[1 - side.turn % 2], side.box.between[1 - side.turn % 2] = 0.8, ms + 5  # the other three
            side.fetch(side.ask(layer, np.unique(ids)[:20].tolist(), Routes(ids, weights), range(rows)))
            seen.append(side.ahead())
            now += 30.0
        return seen

    seen = layers(*((layer, 9.3) for layer in range(40)))
    assert seen[:2] == [0, 0] and set(seen[4:]) == {11}
    # A minute between two prompts is not PCIe's, and neither is the one layer for which a card lost its processor.
    assert set(layers((0, 60000.0), (1, 9.3), (2, 9.3), (3, 500.0), (4, 9.3), (5, 9.3), (6, 9.3))) == {11}
    # Eight chunks behind that short prompt: their first layers get what is likely for so many rows, not the short prompt's number.
    long = layers(*((layer, 120.4) for layer in range(40)), rows=8 * 4092)  # 150.5 records
    assert min(long) >= 150 and set(long[4:]) == {150}
    assert max(layers((0, 60000.0), (1, 9.3), (2, 9.3), (3, 9.3), (4, 9.3))) == 11  # and back again never more than there is time for
    side._ready = Clocked(now, there=False)
    assert side._since_the_last(5) == 0.0


def test_the_sums_are_fetched_once_and_before_anybody_builds_on_them(tmp_path: Path) -> None:
    side = turn_side.TurnSide.__new__(turn_side.TurnSide)
    side.box, side.card, side.turn, side.copies = turn_side.TurnBox(box_file(tmp_path)), 0, 0, 0
    bare(side)
    side.bus_ms = lambda: 0.7
    ids, weights = step(np.random.default_rng(1), 100, 0.8)
    first, second = (side.ask(layer, [int(ids[0, 0])], Routes(ids, weights), ids) for layer in (0, 1))
    with pytest.raises(RuntimeError, match="nobody has fetched the sums of turn 2"):
        side.here(second)
    with pytest.raises(RuntimeError, match="twice or late"):
        side.fetch(first)
    side.fetch(second)
    assert side.here(second).number == 2
    with pytest.raises(RuntimeError, match="twice or late"):
        side.fetch(second)


@pytest.mark.parametrize(("processor", "order"), ((FakeProcessor, ORDER), (GetsNothing, ["own", "ahead"])))
def test_the_order_of_a_layer_s_calls(processor: type[FakeProcessor], order: list[str]) -> None:
    rng, cpu = np.random.default_rng(3), processor(16)
    place, count, empty = pool(rng, 2000, 64)
    card = FakeCard(place, count)
    card.log = cpu.log
    prompts = OneChunk(card, cpu, 24, 16)
    prompts.begin(Books(place, count, count, empty), rng.random((LAYERS, EXPERTS)))
    for layer in range(12):
        ids, weights = step(rng, 300, 0.8)
        prompts.forward(layer, np.ones(300), ids, weights)
    assert calls_of(cpu.log) == {layer: order for layer in range(12)}


@dataclass(frozen=True)
class Queued:
    """A copy to a card, in the order in which the host queued it."""

    what: str
    ms: float
    ready: float = 0.0  # not before: the program's word
    behind: str = ""  # not before that one is through: hold


def through(queue: list[Queued], stands: bool) -> dict[str, float]:
    """When the last of every kind is through. One copy at a time goes to a card (measured t8). Whether one that still waits lets later ones pass
    nobody has measured: ``stands`` says it does not."""
    now, ends, left = 0.0, {}, list(queue)
    while left:
        begins = [max(now, c.ready, ends.get(c.behind, np.inf) if c.behind else 0.0) for c in (left[:1] if stands else left)]
        first = int(np.argmin(begins))
        assert begins[first] < np.inf, "a copy waits for one that stands behind it"
        now = begins[first] + left[first].ms
        ends[left.pop(first).what] = now
    return ends


@pytest.mark.parametrize("order", ("right", "nothing held", "fetched with the list"))
def test_neither_the_sums_nor_the_layer_s_own_records_stand_in_line_for_nothing(order: str) -> None:
    """16 records of the next layer before the sums cost every layer 11 ms (measured, t8: "nothing held"). Sums that wait for the program before the layer's own
    records could cost the program's whole time ("fetched with the list", 09675422). Right is: whichever driver it is, and however long the program takes, the
    own records are through after their own time and the sums after the longer of the two, but for the sums' own 0.2 ms."""

    class Line(FakeCard):
        def begin(self, *asked) -> None:
            super().begin(*asked)
            self.queue, self.behind = [], ""

        def send(self, copies, behind) -> int:
            layer = cpu.log[-1][1] if cpu.log[-1][0] == "ask" else self.layer
            self.layer = layer
            own = copies[0].layer == layer
            self.queue.append(Queued("own" if own else "ahead", 0.7 * len(copies), behind="" if own else self.behind))
            return super().send(copies, behind)

        def hold(self, behind) -> None:
            super().hold(behind)
            if order != "nothing held":
                self.behind = "sums"

    class Cpu(FakeProcessor):
        def ask(self, layer, experts, routes, x):
            if experts and order == "fetched with the list":
                card.queue.append(Queued("sums", 0.2))
            return super().ask(layer, experts, routes, x)

        def fetch(self, asked) -> None:
            super().fetch(asked)
            if order != "fetched with the list":
                card.queue.append(Queued("sums", 0.2))

        def add(self, asked, out) -> None:
            super().add(asked, out)
            own = sum(c.ms for c in card.queue if c.what == "own")
            for answer in (0.5 * own, own + 5.0, 3.0 * own):
                for stands in (False, True):
                    ends = through([replace(c, ready=answer) if c.what == "sums" else c for c in card.queue], stands)
                    late.append(max(ends["own"] - own, ends["sums"] - max(own, answer)))

    late: list[float] = []
    rng, cpu = np.random.default_rng(3), Cpu(16)
    place, count, empty = pool(rng, 2000, 64)
    card = Line(place, count)
    prompts = OneChunk(card, cpu, 24, 16)
    prompts.begin(Books(place, count, count, empty), rng.random((LAYERS, EXPERTS)))
    for layer in range(20):
        ids, weights = step(rng, 300, 0.8)
        prompts.forward(layer, np.ones(300), ids, weights)
    assert len(late) == 20 * 6 and {c.what for c in card.queue} == {"own", "sums", "ahead"}
    assert (max(late) <= 0.2 + 1e-9) == (order == "right")


def test_rows_of_several_chunks_are_told_apart() -> None:
    rows = np.array([0, 5, 99, 100, 101, 350, 999], np.int64)
    of, first = turn_side.by_chunk(rows, [100, 200, 50, 650])
    assert first == (0, 3, 5, 5, 7) and of.tolist() == [0, 5, 99, 0, 1, 0, 649]
    with pytest.raises(ValueError, match="rows 0 to 999"):
        turn_side.by_chunk(rows, [100, 200])


@pytest.mark.parametrize("lengths", [[1000], [100, 200, 50, 650]])
def test_asked_rows_leave_their_chunks_and_come_back_to_them(lengths) -> None:
    """What TurnSide does with a card's streams around it: out of every chunk its asked rows, one behind the other, and each back to its own place."""
    rows = np.array([0, 5, 99, 100, 101, 350, 999], np.int64)
    step = torch.arange(3000, dtype=torch.float32).reshape(1000, 3)
    of, first = turn_side.by_chunk(rows, lengths)
    numbers, moved = torch.from_numpy(of), torch.full((len(rows), 3), torch.nan)
    for x, i, j in turn_side.pieces(step.split(lengths), first):
        moved[i:j] = x[numbers[i:j]]
    assert torch.equal(moved, step[torch.from_numpy(rows)])
    outs = torch.zeros_like(step)
    for out, i, j in turn_side.pieces(outs.split(lengths), first):
        out.index_add_(0, numbers[i:j], moved[i:j])
    want = torch.zeros_like(step)
    want[torch.from_numpy(rows)] = step[torch.from_numpy(rows)]
    assert torch.equal(outs, want)
    with pytest.raises(ValueError, match="zip"):
        turn_side.pieces(step.split(lengths), first[:-1])


def test_what_is_put_together_at_the_start_exists():
    """attach.py imports its parts where it needs them, on a card: a name that is gone would show only there."""
    for node in ast.walk(ast.parse(Path(attach.__file__).read_text())):
        if isinstance(node, ast.ImportFrom) and node.level == 1:
            module = importlib.import_module(f".{node.module}", attach.__package__)
            assert not [a.name for a in node.names if not hasattr(module, a.name)], node.module
