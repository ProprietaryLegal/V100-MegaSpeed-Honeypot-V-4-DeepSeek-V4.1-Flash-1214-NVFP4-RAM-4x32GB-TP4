# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_MIX_BESIDE and VLLM_V41_ENGRAM_BESIDE without a card: the model's own six-row forward, recorded and then replayed.

As in a captured graph nothing runs while the forward is recorded. A launch is a job of the stream it was made on and works on the
memory it was given; whose job comes next is drawn, with the side stream far behind, level, or far ahead. Memory goes round as
PyTorch's does: a tensor that Python lets go gives its block back to its stream at once, and the next one made there takes it. So a
read that nobody waits for, or a block written while it is still to be read, changes the answer, and every answer must be that of
today's one stream. The arithmetic is a stand-in that keeps every word.
"""

from __future__ import annotations

import contextlib
import random
import weakref
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterator
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from tests.models.test_deepseek_v41_skip_split import OWNER
from vllm.model_executor.kernels import v41_push_hc6
from vllm.models.deepseek_v41 import model, open6, round_beside

pytestmark = pytest.mark.cpu_test
ROWS, WORDS, ENGRAMS = 6, 32, (1, 14)
MIX, ENGRAM, TAP, DOOR, NEAR = round_beside.MIX, round_beside.ENGRAM, round_beside.TAP, round_beside.DOOR, round_beside.NEAR


class Event:
    there = False

    def set(self) -> None:
        self.there = True


class Stream:
    def __init__(self) -> None:
        self.jobs: deque[Callable[[], None] | Event] = deque()  # an Event is a wait for it

    def record_event(self) -> Event:
        event = Event()
        self.jobs.append(event.set)
        return event

    def wait_event(self, event: Event) -> None:
        self.jobs.append(event)

    def wait_stream(self, other: Stream) -> None:
        self.wait_event(other.record_event())

    def ready(self) -> bool:
        return bool(self.jobs) and (not isinstance(self.jobs[0], Event) or self.jobs[0].there)


class Held:
    """What Python holds of a block: when it lets go, the block is free for the next tensor of that stream."""

    shape = (ROWS, 4, WORDS)

    def __init__(self, block: torch.Tensor, pool: list[torch.Tensor], card: Card) -> None:
        self.block, self.card = block, card
        weakref.finalize(self, pool.append, block)

    def __len__(self) -> int:
        return ROWS

    def mean(self, dim: int) -> Held:
        """A tap; what follows it, the scaling in place and the half precision, are launches too."""
        assert dim == 1
        return self.card.make("tap", self)

    def mul_(self, factor: float) -> Held:
        self.card.launch("tap, scaled", [self], self)
        return self

    def half(self) -> Held:
        return self.card.make("tap, halved", self)


class Card:
    def __init__(self, seed: int) -> None:
        self.luck, self.side_goes, self.streams = random.Random(seed), (0.02, 0.5, 0.98)[seed % 3], []
        self.free: dict[Stream, list[torch.Tensor]] = defaultdict(list)
        self.launched: list[tuple[str, bool]] = []  # what, and whether on the round's own stream
        self.where: dict[Stream, set[str]] = defaultdict(set)
        self.now = self.own = self.stream()

    def stream(self) -> Stream:
        self.streams.append(made := Stream())
        return made

    @contextlib.contextmanager
    def on(self, stream: Stream) -> Iterator[None]:
        before, self.now = self.now, stream
        yield
        self.now = before

    def empty(self) -> Held:
        pool = self.free[self.now]
        return Held(pool.pop() if pool else torch.full((ROWS, WORDS), -1), pool, self)

    def launch(self, name: str, outs: list[Held], *ins: Held) -> None:
        to, of, salt = [t.block for t in outs], [t.block for t in ins], sum(name.encode())

        def job() -> None:
            total = torch.full((ROWS, WORDS), salt)
            for t in of:
                total = total * 1_000_003 + t + t.roll(1, 1)
            for k, t in enumerate(to):
                t.copy_(total * (2 * k + 3) + k)

        self.now.jobs.append(job)
        self.launched.append((name, self.now is self.own))
        self.where[self.now].add(name)

    def make(self, name: str, *ins: Held) -> Held:
        out = self.empty()
        self.launch(name, [out], *ins)
        return out

    def replay(self) -> None:
        while any(s.jobs for s in self.streams):
            ready = [s for s in self.streams if s.ready()]
            first = self.luck.random() < self.side_goes  # the round's own stream is the first of the list
            job = ready[-1 if first else 0].jobs.popleft()
            if not isinstance(job, Event):
                job()


class Few(open6.Open6):
    """The round's opening, its lookups and its gathers as jobs; what it asks for lies at one place in every round."""

    def __init__(self, card: Card) -> None:
        table = torch.zeros(16)
        super().__init__(None, 0, NS(codec="mxfp4", counters=torch.zeros(2)), table, [table.data_ptr(), 16, 32, 48], [16, 32, 48, 64])
        self.card, self.asked = card, card.empty()

    def start(self, state, ids, positions, valid, prefilling, pending):
        hidden, pre = self.card.empty(), self.card.empty()
        self.card.launch("opening", [self.asked, hidden, pre], ids)
        return hidden, pre

    def door(self, table):
        self.card.launch(f"door {table}", [])

    def take(self, table, tokens):
        return self.card.make(f"take {table}", self.asked)

    def gather(self, part):
        return self.card.make("gather", part)


def layer(card: Card, i: int, shared: NS) -> NS:
    def attn(x, positions, table, local_wo=False):
        return card.make(f"attention {i}, end", card.make(f"attention {i}", x))

    def ffn(x):
        return card.make(f"experts {i}, sum", *ffn.experts.forward_partials(x, ffn.gate(x)))

    metadata = NS(slot_mapping=torch.zeros(ROWS), is_prefilling=torch.zeros(1, dtype=torch.bool))
    attn.ratio, attn.shared, attn.window_cache = 1, shared, NS(metadata=lambda: metadata)
    ffn.gate = lambda x: card.make(f"router {i}", x)
    ffn.experts = NS(forward_partials=lambda x, scores: (card.make(f"experts {i}", x, scores), card.make(f"shared expert {i}", x)))
    engram = None
    if i in ENGRAMS:
        engram = object.__new__(model.V41Engram)
        nn.Module.__init__(engram)
        engram.channel, engram.q_weight, engram.k_weight = ENGRAMS.index(i), None, None
        engram.wkv = lambda rows: card.make(f"projection {i}", rows)
    weight = {f"hc_{half}_{name}": card.make(f"{half} {name} {i}") for half in ("attn", "ffn") for name in ("fn", "scale", "base")}
    return NS(attn=attn, ffn=ffn, engram=engram, attn_norm=NS(weight=card.make(f"norm {i}")), ffn_norm=NS(weight=card.make(f"norm {i}.")), **weight)


def stand_in(monkeypatch: pytest.MonkeyPatch, card: Card) -> None:
    def mixes(hidden, fn, scale, base):
        total = card.make("first mix, sums", hidden, fn)
        out = card.empty(), card.empty(), card.empty()
        card.launch("first mix, balance", [*out], total, scale, base)
        return out

    def collapse(hidden, pre, norm):
        return card.make("first input", hidden, pre, norm)

    def expand(y, hidden, post, comb, inplace=False):
        assert inplace
        card.launch("expand", [hidden], y, hidden, post, comb)
        return hidden

    def settle(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
        given = y if isinstance(y, tuple) else (y,)
        out, mix = card.empty(), None if fn is None else (card.empty(), card.empty(), card.empty())
        card.launch("settle", [hidden, out, *(mix or ())], hidden, *given, post, comb, pre, norm, *(() if fn is None else (fn, scale, base)))
        return out, mix

    def gate(x, projected, q, k, valid, inplace):
        card.launch("engram gate", [x], x, projected)
        return x

    for name, value in dict(
        _PUSH_HC6=True, _HC_FUSED=True, _HC_ROWS=False, _EDGE_ROWS=False, _PRED_STATS=False, _PREFETCH_HINTS=False,
        hc_mixes=mixes, collapse_hc=collapse, expand_hc=expand, hc_transition=settle, apply_engram_gate=gate,
        _join_expert_writebacks=lambda: None,
    ).items():  # fmt: skip
        monkeypatch.setattr(model, name, value)
    monkeypatch.setenv("VLLM_V41_OPEN6", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(v41_push_hc6, "owner", lambda: NS(transition=settle))
    cuda = NS(Stream=card.stream, current_stream=lambda: card.now, stream=card.on)
    monkeypatch.setattr(round_beside, "torch", NS(cuda=cuda))


def stage(card: Card, first: int, stop: int, taps: tuple[int, ...] = ()) -> object:
    shared, made = NS(), object.__new__(OWNER)
    made.__dict__.update(
        layers=[layer(card, i, shared) for i in range(stop)], start_layer=first, end_layer=stop, aux_hidden_state_layers=taps,
        config=NS(engram_layer_ids=ENGRAMS), stage=NS(tail_engram=None), norm=NS(weight=card.make("last norm")),
        window_rope=None, compressed_rope=None, step_rope=None, start_side=None, hash_state=None,
        engram_io=NS(few=Few(card)) if first == 0 else None,
        pending_length=None, pending_position=None, pending_prefill=None,
    )  # fmt: skip
    made.beside, made.mixes_beside = made._open_beside(), round_beside.Beside() if model.envs.VLLM_V41_MIX_BESIDE or model.envs.VLLM_V41_TAP_BESIDE else None
    return made


def rounds(
    monkeypatch: pytest.MonkeyPatch, seed: int, first: int = 0, taps: tuple[int, ...] = (), **on: str
) -> tuple[list[torch.Tensor], list[tuple[str, bool]]]:
    """Three rounds of one stage, each with other tokens on the memory of the one before: their answers and the last one's launches."""
    for name in (MIX, ENGRAM, TAP, DOOR, NEAR):
        monkeypatch.setenv(name, on.get(name, "0"))
    card = Card(seed)
    stand_in(monkeypatch, card)
    it, answers = stage(card, first, first + 16 if first == 0 else first + 3 + len(taps), taps), []
    for turn in range(3):
        ids = card.make(f"tokens {turn}")
        card.launched.clear()
        if first == 0:  # the way the server goes, from the tokens on
            out = it.forward(ids, torch.arange(ROWS))
        else:  # behind the hand-off
            tapped: list[Held] = []
            out = it._forward_fused(card.make("handed", ids), torch.arange(ROWS), card.make("handed weights", ids), NS(), None, tapped)
            assert len(tapped) == len(taps)
        card.replay()
        answers.append(out.block.clone() if not taps else torch.stack([t.block for t in (out, *tapped)]))
    return answers, card.launched


FORMS = [{MIX: "1"}, {ENGRAM: "1"}, {MIX: "1", ENGRAM: "1"}, {MIX: "1", ENGRAM: "1", NEAR: "1"}]


@pytest.mark.parametrize("on", FORMS, ids=["mix", "engram", "both", "near"])
def test_the_answers_are_todays(monkeypatch: pytest.MonkeyPatch, on: dict[str, str]) -> None:
    today, launches = rounds(monkeypatch, 0)
    assert all(own for _, own in launches) and not torch.equal(today[0], today[1])
    for seed in range(1, 7):
        answers, now = rounds(monkeypatch, seed, **on)
        assert all(torch.equal(a, b) for a, b in zip(today, answers, strict=True))
        # The same launches, some of them on the side; the round's own stream keeps today's order.
        assert Counter(name for name, _ in now) == Counter(name for name, _ in launches)
        beside = Counter(name for name, own in now if not own)
        assert [name for name, own in now if own] == [name for name, _ in launches if name not in beside]
        mixes = {"first mix, sums": 3, "first mix, balance": 3} if MIX in on else {}  # the opening, layer 1, layer 14
        engrams = {name: 1 for name in ("take 0", "projection 1", "take 1", "projection 14")} if ENGRAM in on else {}
        assert beside == Counter(mixes | engrams)


def test_no_mix_stands_behind_a_lookup(monkeypatch: pytest.MonkeyPatch) -> None:
    """A lookup waits for the node's reader; the settle in layer 0 waits for the layer's first mix."""
    monkeypatch.setenv(MIX, "1"), monkeypatch.setenv(ENGRAM, "1")
    stand_in(monkeypatch, card := Card(0))
    stage(card, 0, 16).forward(card.make("tokens"), torch.arange(ROWS))
    behind = [names for stream, names in card.where.items() if stream is not card.own and any("take" in name for name in names)]
    assert behind == [{"take 0", "projection 1", "take 1", "projection 14"}]


def test_a_door_stands_in_front_of_each_take(monkeypatch: pytest.MonkeyPatch) -> None:
    today, _ = rounds(monkeypatch, 0)
    for seed in range(1, 4):
        answers, launches = rounds(monkeypatch, seed, **{ENGRAM: "1", DOOR: "1"})
        assert all(torch.equal(a, b) for a, b in zip(today, answers, strict=True))
        assert [name for name, own in launches if not own] == ["door 0", "take 0", "projection 1", "door 1", "take 1", "projection 14"]


def test_the_second_table_is_taken_one_layer_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    today, _ = rounds(monkeypatch, 0)
    for seed in range(1, 7):
        answers, launches = rounds(monkeypatch, seed, **{ENGRAM: "1", DOOR: "1", NEAR: "1"})
        assert all(torch.equal(a, b) for a, b in zip(today, answers, strict=True))
        names = [name for name, _ in launches]
        second = names.index("door 1")
        assert names[second : second + 3] == ["door 1", "take 1", "projection 14"] and not any(own for _, own in launches[second : second + 3])
        # Behind everything of layer 12 and in front of everything of layer 13; the first table right behind the opening, as before.
        assert names.index("router 12") < second < names.index("attention 13") and "attention 13" not in names[:second]
        assert names[: names.index("take 0") + 2] == ["opening", "door 0", "take 0", "projection 1"]


@pytest.mark.parametrize("rule", ["the side waits", "the reader waits"])
def test_a_missing_rule_is_seen_one_layer_ahead_too(monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    today, _ = rounds(monkeypatch, 0)
    if rule == "the side waits":
        monkeypatch.setattr(Stream, "wait_stream", lambda self, other: None)
    else:
        monkeypatch.setattr(round_beside.Coming, "here", lambda self: self.value)
    late = [rounds(monkeypatch, seed, **{ENGRAM: "1", NEAR: "1"})[0] for seed in range(1, 9)]
    assert any(not torch.equal(a, b) for answers in late for a, b in zip(today, answers, strict=True))


def test_the_second_boards_first_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    today, _ = rounds(monkeypatch, 0, first=20)
    for seed in range(1, 5):
        answers, launches = rounds(monkeypatch, seed, first=20, **{MIX: "1"})
        assert all(torch.equal(a, b) for a, b in zip(today, answers, strict=True))
        assert [name for name, own in launches if not own] == ["first mix, sums", "first mix, balance"]


TAPS = (22, 23, 24)


@pytest.mark.parametrize("on", [{TAP: "1"}, {TAP: "1", MIX: "1"}], ids=["tap", "both"])
def test_the_drafters_taps(monkeypatch: pytest.MonkeyPatch, on: dict[str, str]) -> None:
    today, launches = rounds(monkeypatch, 0, first=20, taps=TAPS)
    assert all(own for _, own in launches) and not torch.equal(today[0], today[1])
    for seed in range(1, 7):
        answers, now = rounds(monkeypatch, seed, first=20, taps=TAPS, **on)
        assert all(torch.equal(a, b) for a, b in zip(today, answers, strict=True))
        beside = Counter(name for name, own in now if not own)
        assert {name: n for name, n in beside.items() if "tap" in name} == {"tap": 3, "tap, scaled": 3, "tap, halved": 3}
        assert [name for name, own in now if own] == [name for name, _ in launches if name not in beside]


@pytest.mark.parametrize("rule", ["the side waits", "the settle waits"])
def test_a_tap_that_nobody_waits_for_is_seen(monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    today, _ = rounds(monkeypatch, 0, first=20, taps=TAPS)
    if rule == "the side waits":
        monkeypatch.setattr(Stream, "wait_stream", lambda self, other: None)
    else:
        monkeypatch.setattr(round_beside.Coming, "here", lambda self: self.value)
    late = [rounds(monkeypatch, seed, first=20, taps=TAPS, **{TAP: "1"})[0] for seed in range(1, 9)]
    assert any(not torch.equal(a, b) for answers in late for a, b in zip(today, answers, strict=True))


@pytest.mark.parametrize("rule", ["the side waits", "the reader waits", "the event comes behind the work"])
@pytest.mark.parametrize("on", FORMS[:2], ids=["mix", "engram"])
def test_a_missing_rule_is_seen(monkeypatch: pytest.MonkeyPatch, on: dict[str, str], rule: str) -> None:
    today, _ = rounds(monkeypatch, 0)
    if rule == "the side waits":
        monkeypatch.setattr(Stream, "wait_stream", lambda self, other: None)
    elif rule == "the reader waits":
        monkeypatch.setattr(round_beside.Coming, "here", lambda self: self.value)
    else:

        def launch(self, *makes):
            self.stream.wait_stream(round_beside.torch.cuda.current_stream())
            with round_beside.torch.cuda.stream(self.stream):
                early = [self.stream.record_event() for _ in makes]
                return tuple(round_beside.Coming(make(), e) for make, e in zip(makes, early, strict=True))

        monkeypatch.setattr(round_beside.Beside, "launch", launch)
    assert any(not torch.equal(a, b) for seed in range(1, 9) for a, b in zip(today, rounds(monkeypatch, seed, **on)[0], strict=True))


def test_what_it_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    stand_in(monkeypatch, card := Card(0))
    monkeypatch.setenv(ENGRAM, "1")
    it = stage(card, 0, 16)
    it.engram_io.few.ahead = {1: None}  # as if a round had stopped before layer 14
    with pytest.raises(RuntimeError, match="has not read its tables"):
        it.forward(card.make("tokens"), torch.arange(ROWS))
    monkeypatch.setenv("VLLM_V41_OPEN6", "0")
    with pytest.raises(ValueError, match="needs VLLM_V41_OPEN6"):
        it._open_beside()
    monkeypatch.setenv(ENGRAM, "0")
    assert it._open_beside() is None
    monkeypatch.setenv(DOOR, "1")
    with pytest.raises(ValueError, match=f"{DOOR} needs {ENGRAM}"):
        it._open_beside()
    monkeypatch.setenv(DOOR, "0")
    monkeypatch.setenv(NEAR, "1")
    with pytest.raises(ValueError, match=f"{NEAR} needs {ENGRAM}"):
        it._open_beside()
    monkeypatch.setenv(ENGRAM, "1")
    monkeypatch.setenv("VLLM_V41_OPEN6", "1")
    it.stage = NS(tail_engram=14)
    with pytest.raises(ValueError, match="all layers on one stage"):
        it._open_beside()
    it.stage = NS(tail_engram=None)
    it.engram_io.few.ahead, it.engram_io.few.near = {}, {13: None}  # as if a round had stopped before layer 13
    with pytest.raises(RuntimeError, match="has not read its tables"):
        it.forward(card.make("tokens"), torch.arange(ROWS))
    monkeypatch.setenv(ENGRAM, "0")
    monkeypatch.setenv(NEAR, "0")
    monkeypatch.setenv(MIX, "1")
    monkeypatch.setattr(model, "_PUSH_HC6", False)
    with pytest.raises(ValueError, match="needs VLLM_V41_PUSH_HC6"):
        it._open_beside()
