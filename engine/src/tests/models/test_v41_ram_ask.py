# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_MISS=ask without a card: rounds, prompts and moves on one pool.

The card is that of test_v41_ram_prompt.py: every place knows whose record lies in it and every sum is real arithmetic, so an expert that
is left out, computed twice or read from another's place changes the answer. The pool's memory is that of test_v41_ram_stock.py.
"""

import re
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.test_v41_ram_prompt import StepCard, step, value
from tests.models.test_v41_ram_stock import Board, NoDesk
from vllm.model_executor.layers.fused_moe.experts.v41ram import attach, config, mover
from vllm.model_executor.layers.fused_moe.experts.v41ram.ask import AskedLayer, Asking, Still, told
from vllm.model_executor.layers.fused_moe.experts.v41ram.asks import AsksAhead
from vllm.model_executor.layers.fused_moe.experts.v41ram.attach import MAGIC, VERSION
from vllm.model_executor.layers.fused_moe.experts.v41ram.layout import EXPERTS, HIDDEN, LAYERS, RECORD
from vllm.model_executor.layers.fused_moe.experts.v41ram.lease import Lease
from vllm.model_executor.layers.fused_moe.experts.v41ram.prompt import Loan, PromptLayer, Prompts
from vllm.model_executor.layers.fused_moe.experts.v41ram.round import PooledLayer, Router
from vllm.model_executor.layers.fused_moe.experts.v41ram.stock import COUNT, PIECE, Stock
from vllm.model_executor.layers.fused_moe.experts.v41ram.stock_arena import first_places
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.request import Request

PLACES = 1200
NOBODY = np.full((LAYERS, EXPERTS), COUNT, np.int32)
ROWS = (3, 300, 6, 1, 40, 6, 6, 7, 2)  # rounds and prompts by turns


class Rounds:
    """The launches of a round: what the table names comes from its place, the rest from the processor."""

    def __init__(self, card):
        self.card, self.asked, self.fault, self.begun = card, 0, None, []

    def layer(self, layer):
        return SimpleNamespace(begun=self.begun, begin=lambda *given: self.begun.append(layer), forward=lambda *given: self.sums(layer, *given))

    def sums(self, layer, x, ids, weights):
        assert len(ids) <= 6
        missing = self.card.rows[layer][ids] == COUNT
        self.asked += int(missing.sum())
        return self.card.compute(layer, None, x, ids, weights, None) + (missing * weights * value(layer, ids)).sum(1) * x

    def check(self):
        if self.fault is not None:
            raise RuntimeError(self.fault)


class PoolCard(StepCard):
    """The pool on the card too (lease.Table)."""

    def write(self, place):
        self.rows[:] = place

    def move(self, copies):
        for source, to in copies:
            self.holds[to] = self.holds[source]

    def quiet(self):
        pass


class Moves(Still):
    """Counts the steps, and moves one expert before each: the least one of a layer leaves its place to one that has none."""

    def __init__(self, card, place):
        super().__init__(Loan(place, COUNT, np.zeros((LAYERS, EXPERTS)), PLACES))
        self.card, self.steps, self.mine = card, 0, True

    def borrow(self):
        assert self.mine
        self.mine = False
        return super().borrow()

    def give_back(self, place, places, score):
        assert not self.mine
        self.mine = True
        super().give_back(place, places, score)

    def begin(self):
        layer = self.steps % LAYERS
        self.steps += 1
        row = self._loan.place[layer]
        held = np.flatnonzero(row != COUNT)
        if not self.mine or len(held) == EXPERTS or not len(held):
            return
        leaves, comes = int(held[0]), int(np.flatnonzero(row == COUNT)[0])
        row[comes], row[leaves] = row[leaves], COUNT
        self.card.holds[int(row[comes])] = (layer, comes)
        self.card.rows[layer] = row


def frame():
    stock = Stock(Board(6 << 30), NoDesk())
    stock.add(-(-PLACES * RECORD // PIECE) * PIECE)
    place = first_places(NOBODY, PLACES)
    card = PoolCard(place, COUNT)
    rounds, mover = Rounds(card), Moves(card, place)
    lease = Lease(stock, card, mover, lambda rows: StepCard.BUFFERS * RECORD)
    prompts = Prompts(card, lease, None, 16)
    layers = [AskedLayer(rounds.layer(i), PromptLayer(prompts, i)) for i in range(LAYERS)]
    return Asking(SimpleNamespace(), rounds, prompts, lease, lambda: None, lambda: None), layers


def output(rows, name="chat", new=0):
    """What the scheduler says of a step of one request; ``new``: tokens of its prompt that are still to be read."""
    came = [SimpleNamespace(req_id=name, prefill_token_ids=np.zeros(new, np.int32), num_computed_tokens=0)] if new else []
    return SimpleNamespace(finished_req_ids=set(), preempted_req_ids=None, scheduled_new_reqs=came, num_scheduled_tokens={name: rows})


def test_every_step_goes_to_the_part_that_computes_it():
    ram, layers = frame()
    rng = np.random.default_rng(12)
    for k, rows in enumerate(ROWS):
        ram.begins(output(rows, f"r{k}", rows if rows > 6 else 0))
        with ram.step(rows):
            assert ram.prompts.open == (rows > 6)
            for i in (0, 1, 7, 39):
                n = 1 if i == 39 else rows  # near a prompt's end a layer runs as few rows as a round
                ids, weights = step(rng, n, 0.8)
                x = 1.0 + rng.random(n)
                np.testing.assert_allclose(layers[i].forward(x, ids, weights), (weights * value(i, ids)).sum(1) * x, rtol=1e-12)
        ram.landed()
        assert not ram.prompts.open and ram.lease.leased == (rows > 6)
    assert ram.lease.mover.steps == len(ROWS)
    assert ram.rounds.asked > 0


def test_a_round_that_reads_a_table_from_before_the_prompt_is_caught():
    ram, layers = frame()
    old = ram.prompts.card.rows.copy()
    rng = np.random.default_rng(12)
    ram.begins(output(300, new=300))
    with ram.step(300):
        for layer in range(LAYERS):
            layers[layer].forward(np.ones(300), *step(rng, 300, 0.8))
    ram.begins(output(6))
    ram.prompts.card.rows[:] = old
    with pytest.raises(AssertionError), ram.step(6):
        for layer in range(LAYERS):
            layers[layer].forward(np.ones(6), *step(rng, 6, 0.8))


def test_a_failed_wait_stops_the_step():
    ram, _ = frame()
    with ram.step(6):
        ram.rounds.fault = "a card gave up"
    with pytest.raises(RuntimeError, match="gave up"):
        ram.landed()


@pytest.mark.parametrize("places", (40, 1200, 5003, COUNT))
def test_the_first_set_names_every_place_once(places):
    place = first_places(NOBODY, places)
    named = place[place != COUNT]
    assert np.array_equal(np.sort(named), np.arange(places))
    assert set((place != COUNT).sum(1).tolist()) <= {places // LAYERS, places // LAYERS + 1}
    more = first_places(place, min(places + 777, COUNT))  # the pool has grown: who is there stays where it is
    assert (more[place != COUNT] == place[place != COUNT]).all() and (more != COUNT).sum() == min(places + 777, COUNT)


@pytest.mark.parametrize("rows", ("0", "1"))
def test_what_the_scheduler_says_of_a_step(monkeypatch, rows):
    """With the scheduler's own classes: a prompt's tokens come as a list or as an array."""
    monkeypatch.setattr("vllm.v1.token_i32.envs", SimpleNamespace(VLLM_V41_TOKEN_I32=rows == "1"))
    long = Request("long", [7] * 10_000, SamplingParams(max_tokens=1), None)
    long.num_computed_tokens = 512  # they lay in the store
    out = SchedulerOutput.make_empty()
    out.scheduled_new_reqs = [NewRequestData.from_request(long, block_ids=([],), prefill_token_ids=long.prompt_token_ids)]
    assert isinstance(out.scheduled_new_reqs[0].prefill_token_ids, np.ndarray) == (rows == "1")
    out.num_scheduled_tokens, out.finished_req_ids, out.preempted_req_ids = {"long": 4_092}, {"a"}, {"b"}
    assert told(out) == ({"a", "b"}, {"long": 9_488}, {"long": 4_092})


def test_the_hook_asks_ahead():
    """six_rows.scores starts whoever stands at a layer's hook and can be started behind the router."""
    _, layers = frame()
    assert isinstance(layers[0], AsksAhead)
    layers[3].begin(None, None, None, None)
    assert layers[3].turns.begun == [3]


def test_a_guess_keeps_its_rows_until_the_layer_behind_has_waited_for_it(monkeypatch):
    """It runs beside the round: were a layer's rows freed with the layer, the next launches could write over them while the guess still reads."""
    did = []

    class Stream(SimpleNamespace):
        def wait_stream(self, other):
            did.append(f"{self.name} waits for {other.name}")

    stream, beside = Stream(name="round", cuda_stream=1), Stream(name="beside", cuda_stream=2)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: stream)
    lib = SimpleNamespace(guess=lambda *given: did.append("guess") or 0, begin=lambda *given: did.append("begin") or 0)
    work = SimpleNamespace(
        lib=lib, beside=beside, guessing=None, share=None, card=0, box=SimpleNamespace(ptr=0), desk=torch.zeros(16), arena=SimpleNamespace(device=torch.device("cpu"), pointers=None)
    )  # fmt: skip
    routes = torch.zeros((6, 6), dtype=torch.int32), torch.zeros((6, 6))
    router = Router(torch.zeros(1), torch.zeros(1))
    layers = [PooledLayer(work, layer, router if layer + 1 < LAYERS else None) for layer in range(LAYERS)]
    before = None
    for layer in layers:
        x = torch.zeros((6, HIDDEN), dtype=torch.float16)
        rows = weakref.ref(x)
        assert before is None or before() is not None  # the guess behind the last layer may still read them
        layer.begin(x, *routes, None)
        assert before is None or before() is None
        before = rows
        del x
    assert work.guessing is None and before() is None  # behind the last layer there is no guess
    first, behind = ["beside waits for round", "guess", "begin"], ["round waits for beside"]
    assert did == first + (behind + first) * (LAYERS - 2) + behind + ["begin"]


def test_the_worker_expects_the_box_that_the_program_makes():
    text = (Path(__file__).parents[2] / "csrc/v41ram/mailbox.h").read_text()
    (magic, version), = re.findall(r"kMagic = (\w+), kVersion = (\d+);", text)
    assert (int(magic, 16), int(version)) == (MAGIC, VERSION)


def test_the_switch_of_the_keepers_pause(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    keeper, pause = {"VLLM_V41_RAM_KEEPER": "1"}, "VLLM_V41_RAM_PAUSE"
    assert config.parse({**on, **keeper}).pause == 0 and config.parse({**on, **keeper, pause: "0"}) == config.parse({**on, **keeper})
    assert config.parse({**on, **keeper, pause: "256"}).pause == 256
    for wrong in ({pause: "256"}, {**keeper, pause: "254"}, {**keeper, pause: "8192"}, {**keeper, pause: "-4"}):  # no keeper; no pages; more than a record
        with pytest.raises(ValueError, match="PAUSE"):
            config.parse({**on, **wrong})


def test_the_switch_of_the_pieces_under_way(tmp_path, monkeypatch):
    """And they reach the mover: from the environment through attach.py to what its library is given."""
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path), "VLLM_V41_RAM_KEEPER": "1"}
    pause, pieces = {"VLLM_V41_RAM_PAUSE": "256"}, "VLLM_V41_RAM_PIECES"
    assert config.parse({**on, **pause}).pieces == (2, 0.0)
    for wrong in ({pieces: "3"}, *({**pause, pieces: text} for text in ("0", "17", "3,1001", "3,", ",60", "-3", "3,6.5", "3,60,1"))):  # whole records are not counted
        with pytest.raises(ValueError, match="PIECES"):
            config.parse({**on, **wrong})
    given = []
    monkeypatch.setattr(mover, "Mover", lambda *_, pause: given.append(pause))
    monkeypatch.setattr(attach, "get_tp_group", lambda: SimpleNamespace(broadcast_object=lambda token, src: token))
    arena, box = SimpleNamespace(usable=3840), object()
    for said, meant in (({}, None), (pause, (box, 256 << 10, 2, 0.0)), ({**pause, pieces: "3"}, (box, 256 << 10, 3, 0.0)), ({**pause, pieces: "4,60"}, (box, 256 << 10, 4, 60.0))):
        attach._following(tmp_path, arena, None, attach._pausing(config.parse({**on, **said}), box))
        assert given.pop() == meant


def test_the_switch_of_the_forgetting(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    keeper, forget = {"VLLM_V41_RAM_KEEPER": "1"}, "VLLM_V41_RAM_FORGET"
    assert config.parse({**on, **keeper}).forget is None and config.parse({**on, **keeper, forget: "0.996"}).forget == 0.996
    for wrong in ({forget: "0.996"}, *({**keeper, forget: text} for text in ("0.9", "1", "1.0", "0", ".996", "996", "0.99x", "nan"))):
        with pytest.raises(ValueError, match="FORGET"):
            config.parse({**on, **wrong})


@pytest.mark.parametrize(("said", "counts"), [({}, 0.997), ({"VLLM_V41_RAM_FORGET": "0.95"}, 0.95)])
def test_a_servers_prompts_forget_as_the_switch_says(tmp_path, monkeypatch, said, counts):
    """From the environment through attach.py to what a prompt gives back: without its line there prompts would forget at 0.997 and nobody would say so."""
    cfg = config.parse({"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path), "VLLM_V41_RAM_KEEPER": "1", **said})
    ram, _ = frame()
    log = []
    monkeypatch.setattr(attach.logger, "info", lambda text, *given: log.append(text % given))
    prompts = attach._prompts(cfg, ram.prompts.card, ram.lease, None, lambda: False, 2)
    ids, weights = step(np.random.default_rng(21), 300, 0.8)
    ram.lease.begin(unread=True)
    with prompts.step(300):
        PromptLayer(prompts, 7).forward(np.ones(300), ids, weights)
    ram.lease.begin(unread=False)
    worth = np.zeros(EXPERTS)
    for row in ids:
        worth *= counts
        worth[row] += 1
    np.testing.assert_allclose(ram.lease.mover.borrow().score[7], worth, rtol=1e-9)
    assert len(log) == 1 and f"card 2: in prompts an expert's use counts {counts} a row later" in log[0]


def test_the_switches_of_the_guess_and_of_the_cards_share(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    guess, share = {"VLLM_V41_RAM_GUESS": "1"}, "VLLM_V41_RAM_SHARE"
    off = config.parse(on)
    assert (off.guess, off.split) == (False, None) and config.parse({**on, share: "0"}) == off
    assert config.parse({**on, **guess, share: "4"}).split == (4, 0, 0.0)
    assert config.parse({**on, **guess, share: "6,2,-0.05"}).split == (6, 2, -0.05)
    said = (Path(__file__).parents[2] / "csrc/v41ram/share.h").read_text()
    learned, parts = (int(re.search(rf"constexpr int {name} = (\d+);", said)[1]) for name in ("kLearned", "kParts"))
    assert config.parse({**on, share: "learn"}).split == (learned, 0, 0.0) and config.parse({**on, share: str(parts)}).split == (parts, 0, 0.0)
    assert config.parse({**on, **guess, share: "learn,1,0.1"}).split == (learned, 1, 0.1)
    for wrong, said in (
        ({share: "19"}, "up to 18"),
        ({share: "learn,3,0"}, "up to 2"),
        ({share: "4,3,0"}, "up to 2"),
        ({share: "4,1,0.1"}, "needs VLLM_V41_RAM_GUESS"),  # whose names?
        ({"VLLM_V41_RAM_GUESS": "yes"}, "0 or 1"),
        ({**guess, "VLLM_V41_RAM_MISS": "fetch", "VLLM_V41_RAM_LIBS": str(tmp_path), "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1"}, "MISS=ask"),
    ):
        with pytest.raises(ValueError, match=said):
            config.parse({**on, **wrong})
