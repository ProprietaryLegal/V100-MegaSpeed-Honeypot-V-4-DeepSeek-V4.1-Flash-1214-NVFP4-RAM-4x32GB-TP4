# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RINGS_BESIDE without a card: the slots' real methods on streams that are threads.

A stream does its work late and at its own pace while the host has long gone on. Forwards write the rings again and again, as
chats do; every copy the host reads must be the rings as they stood right after the forward that ended the prompt. Each rule of
rings_beside.py is then taken away, and the same run must see it.
"""

import contextlib
import random
import threading
from types import SimpleNamespace

import pytest
import torch

from tests.v1.worker.test_v41_bulk import Stream as Thread
from vllm.models.deepseek_v41 import rings_beside
from vllm.models.deepseek_v41.rings_beside import RingsBeside
from vllm.models.deepseek_v41.slots import V41Slots

pytestmark = pytest.mark.cpu_test
RINGS, ROWS, SLOTS = 5, 64, 3


class Event(threading.Event):
    query = threading.Event.is_set
    synchronize = threading.Event.wait


class Stream(Thread):
    def record_event(self) -> Event:
        event = Event()
        self.jobs.put(event.set)
        return event


class Pinned:
    """Host memory a card fills: a copy into it is a job of the stream it was launched on."""

    def __init__(self, shape: tuple[int, ...], now: SimpleNamespace) -> None:
        self.data, self.now = torch.full(shape, -1, dtype=torch.int64), now

    def __iter__(self):
        for row in self.data:
            yield SimpleNamespace(copy_=lambda ring, non_blocking, row=row: self.now.stream.jobs.put(lambda: row.copy_(ring)))


@pytest.fixture
def card(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    Thread.made = []
    Thread.pace.seconds = 0.0005
    now = SimpleNamespace(stream=Stream())

    @contextlib.contextmanager
    def on(stream: Stream):
        before, now.stream = now.stream, stream
        yield
        now.stream = before

    cuda = SimpleNamespace(Stream=Stream, current_stream=lambda: now.stream, stream=on, Event=Event)
    fake = SimpleNamespace(cuda=cuda, empty=lambda shape, dtype, pin_memory: Pinned(shape, now))
    monkeypatch.setattr(rings_beside, "torch", fake)
    return now


def slots_of(rings: list[list[torch.Tensor]]) -> V41Slots:
    slots = object.__new__(V41Slots)
    slots.before_rings, slots.current, slots.num_slots = (lambda: None), 0, SLOTS
    slots._entries = [({}, "window_ring", [rings[s][i] for s in range(SLOTS)]) for i in range(RINGS)]
    slots._ring_host = [None] * SLOTS
    slots.beside = RingsBeside((RINGS, ROWS), torch.int64, SLOTS)
    return slots


def chats(card: SimpleNamespace, seed: int, steps: int = 120) -> tuple[int, int]:
    """Forwards of three chats in turn; (copies read, copies that were not what they should be)."""
    luck = random.Random(seed)
    rings = [[torch.zeros(ROWS, dtype=torch.int64) for _ in range(RINGS)] for _ in range(SLOTS)]
    slots, want, read, wrong = slots_of(rings), {}, 0, 0
    if luck.random() < 0.5:  # the first stage: behind its hand-off
        slots.beside.follow(Stream())
    for step in range(1, steps):
        slots.bind(luck.randrange(SLOTS)) if luck.random() < 0.3 else None
        slot = slots.current
        slots.before_forward()
        for i, ring in enumerate(rings[slot]):
            card.stream.jobs.put(lambda ring=ring, i=i, step=step: ring.fill_(step * 100 + i))
        if luck.random() < 0.4:  # this forward ended a prompt
            slots.snapshot_rings(slot)
            want[slot] = step
            if luck.random() < 0.8:
                slots.beside.depart()
        if want and luck.random() < 0.3:
            asked = luck.choice(list(want))
            got = slots.ring_snapshot(asked).data.clone()
            read += 1
            wrong += not torch.equal(got, (torch.arange(RINGS) + want[asked] * 100)[:, None].expand(RINGS, ROWS))
    return read, wrong


def test_every_copy_is_the_forward_that_ended_the_prompt(card: SimpleNamespace) -> None:
    seen = [chats(card, seed) for seed in range(12)]
    assert sum(read for read, _ in seen) > 200 and not any(wrong for _, wrong in seen)


@pytest.mark.parametrize("rule", ["writers wait", "copies wait", "readers wait"])
def test_a_missing_rule_is_seen(card: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, rule: str) -> None:
    if rule == "writers wait":
        monkeypatch.setattr(RingsBeside, "settle", lambda self, slot: None)
    elif rule == "copies wait":
        monkeypatch.setattr(Stream, "wait_stream", lambda self, other: None)
    else:
        monkeypatch.setattr(Event, "synchronize", lambda self: None)
    assert sum(chats(card, seed)[1] for seed in range(12)) > 0


def test_the_stream_is_not_changed_under_a_copy(card: SimpleNamespace) -> None:
    beside = RingsBeside((RINGS, ROWS), torch.int64, SLOTS)
    beside.take(1, [torch.zeros(ROWS, dtype=torch.int64)] * RINGS)
    with pytest.raises(RuntimeError, match="another stream"):
        beside.follow(Stream())
    with pytest.raises(ValueError):  # a ring too many or too few
        beside.take(1, [torch.zeros(ROWS, dtype=torch.int64)])
        beside.depart()


def test_restoring_reads_a_complete_copy(card: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    rings = [[torch.zeros(ROWS, dtype=torch.int64) for _ in range(RINGS)] for _ in range(SLOTS)]
    slots = slots_of(rings)
    for ring in rings[0]:
        card.stream.jobs.put(lambda ring=ring: ring.fill_(7))
    slots.snapshot_rings(0)
    slots.before_forward()  # starts the copy itself where nobody said depart
    for ring in rings[0]:
        card.stream.jobs.put(lambda ring=ring: ring.fill_(9))
    monkeypatch.setattr("vllm.models.deepseek_v41.slots.copy_rings_from_host", lambda to, host: seen.append(host.data.clone()))
    seen: list[torch.Tensor] = []
    slots.restore_rings(0)
    assert (seen[0] == 7).all()
