# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP with VLLM_V41_RAM_TURNS: every lane of a layer says what it wants before anything is brought (experts/v41ram/sweep.py). No card.

Card, pool and clocks are those of test_v41_ram_sweep_order. Expected values: a lane's sum is the sum over its own routes, whoever computed
them; nothing crosses that no lane wants, but for what came ahead; every expert is computed once, by the cards or by the processor."""

import numpy as np
import pytest

from tests.models.test_v41_ram_prompt import ORDER, FakeCard, FakeProcessor, GetsNothing, Unordered, calls_of, step, value
from tests.models.test_v41_ram_sweep_order import Card, Wide, lanes_of, made, runs
from vllm.model_executor.layers.fused_moe.experts.v41ram.books import EXPERTS, LAYERS, Mark
from vllm.model_executor.layers.fused_moe.experts.v41ram.split import MOST_ROUTES, MOST_ROWS
from vllm.model_executor.layers.fused_moe.experts.v41ram.sweep import RECORDS_A_LANE, spare


class Processor(FakeProcessor):
    """One list for the rows of several chunks; for one chunk as ever."""

    def __init__(self, ahead: int = RECORDS_A_LANE) -> None:
        super().__init__(ahead)
        self.lists: list[tuple[int, tuple[int, ...]]] = []

    def begin(self, *chunks) -> None:
        self.x = chunks

    def ask(self, layer, experts, routes, *chunks):
        self.log.append(("ask", layer))
        assert len(chunks) == len(self.x) and all(a is b for a, b in zip(chunks, self.x, strict=True))
        if not experts:
            return None
        mine = np.isin(routes.experts, experts)
        rows = np.bincount(routes.experts[mine], minlength=EXPERTS)
        assert len(routes.experts) == sum(map(len, chunks)) and rows.max() <= MOST_ROWS and mine.sum() <= MOST_ROUTES
        self.experts += len(experts)
        self.answers += 1
        self.lists.append((layer, tuple(experts)))
        part = (mine * routes.weights * value(layer, routes.experts)).sum(1) * np.concatenate(chunks)
        return np.split(part, np.cumsum([len(x) for x in chunks])[:-1])

    def add(self, asked, *outs) -> None:
        assert self.fetched == self.answers, "nobody has fetched the sums"
        self.log.append(("add", 0))
        for part, out in zip(asked, outs, strict=True):
            out += part


class AskedCard(Wide):
    def __init__(self, card: Card) -> None:
        super().__init__(card)
        self.order: list[tuple[str, int]] = []

    def add(self, lane, layer, x, ids, weights):
        self.order.append(("add", lane))
        return FakeCard.compute(self.card, layer, None, x, ids, weights, None)

    def rounded(self, sums):
        self.order.append(("rounded", 0))
        return sums.copy()


def ready(seed, held=3840, wide=AskedCard, processor=None):
    cpu = processor or Processor()
    rng, card, keeper, sweep, ended = made(seed, held, processor=cpu)
    sweep.card = wide(card)
    return rng, card, keeper, sweep, cpu, ended


def play(sweep, card, rng, rows, lanes):
    """One step as sweep_run.Run makes it; what the lanes asked and what crossed, by layer."""
    said, crossed = {}, {}
    with sweep.step(sum(rows), runs(rows, lanes)):
        for layer in range(LAYERS):
            sweep.enter(layer)
            now = []
            for n in rows[len(rows) - lanes[layer] :]:
                ids, weights = step(rng, n, 0.8)
                now.append((rng.random(n), ids, weights))
            assert sweep.asks(layer) == (lanes[layer] > 1)
            if sweep.asks(layer):
                for told in now:
                    sweep.tell(layer, *told)
                sweep.decide(layer)
            for x, ids, weights in now:
                out = sweep.forward(layer, x, ids, weights)
                np.testing.assert_allclose(out, (weights * value(layer, ids)).sum(1) * x, rtol=1e-12)
            sweep.leave(layer)
            said[layer] = np.concatenate([ids for _, ids, _ in now]) if now else np.zeros((0, 6), np.int32)
    for layer, expert in card.crossed:
        crossed.setdefault(layer, []).append(expert)
    return said, crossed


@pytest.mark.parametrize(("held", "rows", "deep"), [
    (3840, [300, 300], 0), (3840, [300, 300], 1), (3840, [300, 90], 2), (3840, [200] * 8, 1), (3840, [200] * 3 + [40], 2), (5400, [200] * 4, 1), (1500, [120] * 3, 1),
])  # fmt: skip
def test_every_lane_gets_the_sum_of_its_own_routes(held, rows, deep) -> None:
    rng, card, keeper, sweep, cpu, ended = ready(11, held)
    lanes = lanes_of(len(rows), deep)
    for turn in range(2):
        before, card.crossed, cpu.lists = keeper.loan, [], []
        said, crossed = play(sweep, card, rng, rows, lanes)
        after, usable = keeper.loan, before.places
        named = after.place[after.place != after.absent]
        # Fewer come than places were made free for them, and what is over at the end the keeper fills.
        assert usable - spare(EXPERTS, len(rows), 2 * 16) <= len(named) == len(np.unique(named)) <= usable - 2 * 16 and named.max() < usable
        np.testing.assert_array_equal(card.rows, after.place)
        for layer in range(LAYERS):
            if lanes[layer] < 2:
                continue
            came, computed = crossed.get(layer, []), [e for at, experts in cpu.lists if at == layer for e in experts]
            assert len(came) == len(set(came)) and not set(came) & set(computed), "an expert crossed twice, or was computed twice"
            unasked = set(came) - set(said[layer].ravel().tolist())
            assert len(unasked) <= (RECORDS_A_LANE * lanes[layer - 1] if layer else 0), "something crossed that nobody wanted"
        assert len(ended) == turn + 1
        assert deep != 1 or any(at >= 20 for at, _ in cpu.lists), "a lane alone has the processor, too"
    assert cpu.experts > 0


def test_the_likeliest_come_ahead_and_most_of_them_are_wanted() -> None:
    rng, card, _, sweep, _, _ = ready(12)
    lanes = lanes_of(2, 1)
    play(sweep, card, rng, [300, 300], lanes)
    ahead = {}
    decide = sweep.decide

    def watched(layer):
        worth, missing = sweep._score()[layer + 1].copy(), sweep._books().missing(layer + 1).copy()
        decide(layer)
        if lanes[layer + 1] > 1:
            came = sweep.coming[layer + 1].places
            ahead[layer + 1] = len(came)
            left = missing.copy()
            left[list(came)] = False
            assert not came or worth[list(came)].min() >= worth[left].max(initial=0.0)

    sweep.decide = watched
    play(sweep, card, rng, [300, 300], lanes)
    assert len(ahead) == 19 and min(ahead.values()) > 0


class ProcessorGetsNothing(Processor):
    pace = GetsNothing.pace


@pytest.mark.parametrize(("processor", "order"), [(Processor, ORDER), (ProcessorGetsNothing, ["own", "ahead"])])
def test_the_order_of_a_wide_layer_s_calls(processor, order) -> None:
    rng, card, _, sweep, cpu, _ = ready(18, processor=processor())
    card.log = cpu.log
    play(sweep, card, rng, [300, 300], lanes_of(2, 1))
    calls = calls_of(cpu.log)
    assert {layer: calls[layer] for layer in range(19)} == {layer: order for layer in range(19)}


@pytest.mark.parametrize("ahead", [0, 7, 1000])
def test_what_comes_ahead_goes_behind_the_answer_and_is_what_the_time_between_two_layers_holds(ahead) -> None:
    rng, card, _, sweep, cpu, _ = ready(17, processor=Processor(ahead))
    came, behind = {}, sweep._ahead

    def watched(layer, most):
        assert card.held[-1] == cpu.answers  # the records of the next layer behind this layer's sums (test_v41_ram_prompt has what it costs else)
        behind(layer, most)
        came[layer] = len(sweep.coming[layer].places)

    sweep._ahead = watched
    play(sweep, card, rng, [300, 300], lanes_of(2, 1))
    assert len(came) == 19 and max(came.values()) == min(ahead, 2 * RECORDS_A_LANE)


def test_the_processor_is_added_once_and_before_anything_is_rounded() -> None:
    rng, card, _, sweep, _, _ = ready(13)
    play(sweep, card, rng, [100, 100, 100], lanes_of(3, 0))
    assert sweep.card.order[:6] == [("add", 0), ("add", 1), ("add", 2), ("rounded", 0), ("rounded", 0), ("rounded", 0)]


class NeverWaits(AskedCard):
    def landed(self, copies) -> None:
        pass


class Hurried(AskedCard):
    def mark(self):
        return Mark(0)


@pytest.mark.parametrize("broken", [NeverWaits, Hurried])
def test_a_broken_order_is_caught(broken) -> None:
    rng, card, _, sweep, _, _ = ready(14, wide=broken)
    with pytest.raises(Unordered):
        play(sweep, card, rng, [200, 200, 200], lanes_of(3, 1))


class OldTable(AskedCard):
    def table(self, layer, places) -> None:
        pass


class ForgetsTheLastLane(Processor):
    def add(self, asked, *outs) -> None:
        super().add(asked[:-1], *outs[:-1])


class SwapsLanes(Processor):
    def add(self, asked, *outs) -> None:
        super().add(asked[::-1], *outs)


@pytest.mark.parametrize(("wide", "processor"), [(OldTable, Processor), (AskedCard, ForgetsTheLastLane), (AskedCard, SwapsLanes)])
def test_a_wrong_sum_is_caught(wide, processor) -> None:
    rng, card, _, sweep, _, _ = ready(15, wide=wide, processor=processor())
    with pytest.raises(AssertionError, match="Not equal to tolerance"):
        play(sweep, card, rng, [200, 200], lanes_of(2, 1))


def test_calls_out_of_order_are_refused() -> None:
    rng, _, _, sweep, _, _ = ready(16)
    ids, weights = step(rng, 40, 0.8)
    x = np.ones(40)
    sweep.step(80, runs((40, 40), lanes_of(2, 1))).__enter__()
    sweep.enter(0)
    with pytest.raises(RuntimeError, match="rows of layer 0"):
        sweep.forward(0, x, ids, weights)  # before anybody has decided
    sweep.tell(0, x, ids, weights)
    with pytest.raises(RuntimeError, match="nothing to decide"):  # one lane of two has spoken
        sweep.decide(0)
    sweep.tell(0, x, ids, weights)
    with pytest.raises(RuntimeError, match="a lane says"):
        sweep.tell(0, x, ids, weights)
    sweep.decide(0)
    sweep.forward(0, x, ids, weights)
    with pytest.raises(RuntimeError, match="layer 0 ends"):
        sweep.leave(0)
