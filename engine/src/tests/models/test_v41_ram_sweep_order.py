# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP, the experts of a step of several chunks (experts/v41ram/sweep.py): the order of copies, launches and places, no card.

The card is test_v41_ram_prompt's: two streams that know up to where the other one has got, places that hold one expert's record, and an
expert's row that is a number only it gives. Here a copy is waited for where the sweep says so and not at once. Expected values: a lane's sum
is the sum over its own routes; every missing expert crosses once a step; what is held afterwards is worth more than what is not."""

from dataclasses import replace

import numpy as np
import pytest

from tests.models.test_v41_ram_prompt import FakeCard, Keeper, StepCard, Unordered, pool, step, value
from vllm.model_executor.layers.fused_moe.experts.v41ram import sweep as module
from vllm.model_executor.layers.fused_moe.experts.v41ram.books import EXPERTS, LAYERS, Mark
from vllm.model_executor.layers.fused_moe.experts.v41ram.prompt import OneChunk, Routes
from vllm.model_executor.layers.fused_moe.experts.v41ram.sweep import Idle, Sweep, spare

DECAY = 0.96  # not the prompts' own: the sweep takes it from the chunk that it is given


class Card(StepCard):
    """FakeCard for several lanes: a layer's own table on the card, copies that nobody waits for until ``landed``."""

    def __init__(self, place, count) -> None:
        super().__init__(place, count)
        self.lanes: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.crossed: list[tuple[int, int]] = []
        self.opened = 0

    def bring(self, copies, behind) -> None:  # one chunk's; Wide has its own
        super().bring(copies, behind)
        self.crossed += [(c.layer, c.expert) for c in copies]

    def begin(self, *asked) -> None:
        if len(asked) == 2:  # one chunk's side of it
            return super().begin(*asked)
        lane, ids, weights = asked
        assert lane not in self.lanes, "routes nobody read"
        self.lanes[lane] = ids, weights

    def routes(self, lane=None) -> Routes:
        return super().routes() if lane is None else Routes(*self.lanes.pop(lane))


class Wide:
    """sweep.WideCard over it."""

    def __init__(self, card: Card) -> None:
        self.card = card
        self.begin, self.routes, self.open, self.close = card.begin, card.routes, card.open, card.close

    def mark(self):
        return self.card.mark()

    def table(self, layer, places) -> None:
        self.card.table(layer, places)

    def compute(self, layer, x, ids, weights):
        assert (self.card.rows[layer][ids] != self.card.count).all(), "a route without its expert"
        return FakeCard.compute(self.card, layer, None, x, ids, weights, None)

    def bring(self, copies, behind):
        knows = self.card.knows["compute"]
        FakeCard.bring(self.card, copies, behind)
        self.card.knows["compute"] = knows
        self.card.crossed += [(c.layer, c.expert) for c in copies]
        return self.card.now["side"]

    def hold(self, behind) -> None:
        self.card.hold(behind)

    def landed(self, copies) -> None:
        self.card.knows["compute"] = max(self.card.knows["compute"], copies)


@pytest.fixture(autouse=True)
def few_rows_are_enough(monkeypatch) -> None:
    """The lanes of these tests are short, so that a test takes seconds; they go together all the same."""
    monkeypatch.setattr(module, "FEW", 0)


def lanes_of(count, deep):
    return [count] * 20 + [deep] * 20


def runs(rows, lanes):
    """The rows of the lanes that run each layer's experts: the last ones."""
    return [tuple(rows[len(rows) - n :]) for n in lanes]


def play(sweep, rng, rows, lanes, x=1.0):
    """One step; the routes of every layer and lane."""
    said = {}
    with sweep.step(sum(rows), runs(rows, lanes)):
        assert sweep.open
        for layer in range(LAYERS):
            sweep.enter(layer)
            for lane, n in list(enumerate(rows))[len(rows) - lanes[layer] :]:
                ids, weights = step(rng, n, 0.8)
                said[layer, lane] = ids
                out = sweep.forward(layer, np.full(n, x), ids, weights)
                np.testing.assert_allclose(out, (weights * value(layer, ids)).sum(1) * x, rtol=1e-12)
            sweep.leave(layer)
    assert not sweep.open
    return said


def made(seed, held, batch=16, card=Card, buffers=30, processor=None):
    rng = np.random.default_rng(seed)
    place, count, _ = pool(rng, held, buffers)
    it, keeper = card(place, count), Keeper(place, count, rng.random((LAYERS, EXPERTS)))
    ended = []
    return rng, it, keeper, Sweep(Wide(it), keeper, OneChunk(it, processor, batch, decay=DECAY), lambda: ended.append(1)), ended


@pytest.mark.parametrize(("held", "rows", "deep"), [
    (3840, [300, 300], 0), (3840, [300, 300], 1), (3840, [300, 90], 2), (3840, [200] * 8, 1), (3840, [200] * 7 + [40], 2), (5400, [200] * 4, 1), (1500, [120] * 3, 1),
])  # fmt: skip
def test_every_lane_finds_its_experts_and_no_place_changes_under_a_reader(held, rows, deep) -> None:
    rng, card, keeper, sweep, ended = made(7, held)
    lanes = lanes_of(len(rows), deep)
    for turn in range(2):
        before, card.crossed = keeper.loan, []
        said = play(sweep, rng, rows, lanes)
        after, usable = keeper.loan, before.places
        assert len(card.crossed) == len(set(card.crossed)), "an expert crossed twice for one step"
        named = after.place[after.place != after.absent]
        assert len(named) == len(np.unique(named)) == usable - 2 * 16 and named.max() < usable  # what the stream had holds experts again
        np.testing.assert_array_equal(card.rows, after.place)
        for layer, expert in zip(*np.nonzero(after.place != after.absent), strict=True):
            assert card.holds[int(after.place[layer, expert])] == (layer, expert)
        for layer in range(LAYERS):
            if lanes[layer] < 2:
                continue
            there = after.place[layer] != after.absent
            assert after.score[layer][there].min() >= after.score[layer][~there].max(initial=0.0)
            worth = before.score[layer].copy()  # lane after lane, and row after row: the newest counts most
            for lane in range(len(rows) - lanes[layer], len(rows)):
                for ids in said[layer, lane]:
                    worth *= DECAY
                    worth[ids] += 1
            np.testing.assert_allclose(after.score[layer], worth, rtol=1e-9)
        assert len(ended) == turn + 1


def test_the_stream_is_ahead() -> None:
    """In the middle of a step every expert of a layer is on its way before the layer in front of it is computed (eight lanes, places for two layers)."""
    rng, card, keeper, sweep, _ = made(3, 3840)
    early = []
    enter = sweep.enter

    def watched(layer):
        early.append(len(sweep.coming[layer].places) if layer in sweep.coming else 0)
        books = sweep.chunk.books
        missing = int(books.missing(layer).sum())
        enter(layer)
        if 2 <= layer < 20:
            assert early[-1] == missing
        if layer < 19:
            assert len(sweep.coming[layer + 1].places) == int(books.missing(layer + 1).sum())

    sweep.enter = watched
    play(sweep, rng, [60] * 8, lanes_of(8, 1))


def test_lanes_with_few_rows_between_them_bring_what_they_want(monkeypatch) -> None:
    """Behind layer 20 VLLM_V41_LAST_ROWS leaves a few hundred rows. There nothing crosses that no lane wants, and what the first lane brought and
    what stayed of it serves the second."""
    monkeypatch.setattr(module, "FEW", 601)
    rng, card, keeper, sweep, _ = made(4, 3840)
    lanes = [3] * 20 + [2] * 10 + [1] * 10
    said = play(sweep, rng, [300, 300, 300], lanes)
    asked = {(layer, e) for (layer, _), ids in said.items() for e in np.unique(ids).tolist()}
    crossed = [pair for pair in card.crossed if pair[0] >= 20]
    assert crossed and set(crossed) <= asked and max(crossed.count(pair) for pair in crossed) <= 2
    assert not {pair for pair in card.crossed if pair[0] < 20} <= asked  # and before it all that is missing comes
    after = keeper.loan.place[keeper.loan.place != keeper.loan.absent]
    assert len(after) == len(np.unique(after)) == keeper.loan.places - 2 * 16


@pytest.mark.parametrize(("rows", "processor", "go"), [
    ((4092, 9), False, True), ((4092,), False, False), ((4092,), True, False), ((), True, False), ((1023, 1023), False, True), ((1023, 1022), False, False),
    ((288, 288), True, True), ((288, 288), False, False),
])  # fmt: skip
def test_which_lanes_go_together(monkeypatch, rows, processor, go) -> None:
    monkeypatch.undo()
    assert module.together(rows, processor) == go


def test_how_many_places_the_stream_wants() -> None:
    # 28.5 ms a chunk and layer, 0.71 ms a record: 40 records cross while one lane is computed
    assert [spare(288, n, 32) for n in (2, 4, 8)] == [368, 448, 576]
    assert spare(0, 8, 32) == spare(5, 2, 32) == 32


class NeverWaits(Wide):
    def landed(self, copies) -> None:
        pass


class WaitsForTheFirst(Wide):
    """Only for the first of the layer's calls to the stream."""

    def bring(self, copies, behind):
        first = self.card.now["side"] + 1
        super().bring(copies, behind)
        return first


class Hurried(Wide):
    """Places are free as soon as the host says so."""

    def mark(self):
        return Mark(0)


class OldTable(Wide):
    def table(self, layer, places) -> None:
        pass


@pytest.mark.parametrize("broken", [NeverWaits, WaitsForTheFirst, Hurried])
def test_a_broken_order_is_caught(broken) -> None:
    rng, card, keeper, sweep, _ = made(5, 3840)
    sweep.card = broken(card)
    with pytest.raises(Unordered):
        play(sweep, rng, [200, 200, 200], lanes_of(3, 1))


def test_a_table_that_is_not_written_is_caught() -> None:
    rng, card, keeper, sweep, _ = made(5, 3840)
    sweep.card = OldTable(card)
    with pytest.raises(AssertionError, match="without its expert"):
        play(sweep, rng, [200, 200], lanes_of(2, 1))


def test_calls_out_of_order_are_refused() -> None:
    rng, card, keeper, sweep, _ = made(6, 3840)
    ids, weights = step(rng, 40, 0.8)
    x = np.ones(40)
    with pytest.raises(ValueError), sweep.step(80, runs((40, 40), lanes_of(1, 1))):
        pass
    with pytest.raises(RuntimeError, match="rows of layer 0"):
        sweep.forward(0, x, ids, weights)
    sweep.lanes = ()
    context = sweep.step(80, runs((40, 40), lanes_of(2, 1)))
    context.__enter__()
    sweep.enter(0)
    with pytest.raises(RuntimeError, match="layer 1 begins"):
        sweep.enter(1)
    sweep.forward(0, x, ids, weights)
    with pytest.raises(RuntimeError, match="layer 0 ends"):  # one lane of two has come
        sweep.leave(0)
    assert isinstance(sweep.now, Idle)


def test_a_step_that_fails_gives_nothing_back() -> None:
    rng, card, keeper, sweep, _ = made(9, 3840)
    keeper.loan = replace(keeper.loan)
    with pytest.raises(ZeroDivisionError), sweep.step(600, runs((300, 300), lanes_of(2, 0))):
        raise ZeroDivisionError
    assert keeper.out


def test_a_pool_too_small_says_so() -> None:
    _, _, keeper, sweep, _ = made(2, 300)
    with pytest.raises(ValueError, match="free places wanted"), sweep.step(600, runs((300, 300), lanes_of(2, 0))):
        pass


def test_the_module_has_no_card_in_it() -> None:
    assert "torch" not in vars(module)
