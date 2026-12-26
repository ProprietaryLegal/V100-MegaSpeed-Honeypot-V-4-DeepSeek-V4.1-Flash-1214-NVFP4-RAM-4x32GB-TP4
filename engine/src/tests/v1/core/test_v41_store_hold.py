# SPDX-License-Identifier: Apache-2.0
"""A stored chat that is about to be read back stays where it is (1CatRT #2105's fault, asked of our store).

Between the step that finds a stored chat and the output of the step that reads it, other chats save and push old ones out of memory
and off the disk. No order to the workers in that time may name one of its pieces. Pure CPU: the real StoreIndex, tiny sizes."""

import random

import pytest

from vllm.v1.core.sched.v41_store import (
    Budgets,
    ByteCount,
    Candidate,
    DropOp,
    Geometry,
    PerCard,
    SaveOp,
    Stage,
    StoreIndex,
)

pytestmark = pytest.mark.cpu_test
GEOMETRY = Geometry(stages=(Stage(0, 2, ((1, 2),), (1,), (), ()),), tp=1, block_size=16, grain=16, window=134, per_card=PerCard.PER_RANK)
LARGE = 1 << 40
SLOTS = 4


def index(chats: float, disk_chats: float) -> StoreIndex:
    probe = StoreIndex(GEOMETRY, Budgets(*[ByteCount(LARGE)] * 4), SLOTS)
    probe.save(0, chat(0), 0, frozenset(), 0)
    ram, disk = probe.ram_used, probe.disk_used
    return StoreIndex(GEOMETRY, Budgets(ByteCount(LARGE), ByteCount(int(ram * chats)), ByteCount(LARGE), ByteCount(int(disk * disk_chats))), SLOTS)


def chat(n: int, tokens: int = 640) -> list[int]:
    return [n * 1000 + i % 997 for i in range(tokens)]


def life(store: StoreIndex, seed: int, steps: int = 400) -> dict[str, int]:
    """Random saves, finds and returns; `seen` counts what the test relies on having happened."""
    rng, held = random.Random(seed), {}
    seen = dict(found=0, dropped=0, pressed=0)
    for step in range(steps):
        what = rng.random()
        if what < 0.45 and len(held) < 2:
            found = store.lookup([*chat(rng.randrange(step // 8 + 1)), *range(64)], 16)
            if isinstance(found, Candidate):
                op = store.hit(found, f"r{step}")
                held[f"r{step}"] = {c.id: c.tier for c in (*op.chunks, op.head)}
                seen["found"] += 1
        elif what < 0.6 and held:
            store.release(held_out := rng.choice(list(held)))
            del held[held_out]
        else:
            store.save(rng.randrange(SLOTS), chat(step // 8 + 1), 0, frozenset(), 0)
            store.bases = [None] * SLOTS  # every chat is new to its slot
        for op in store.take_ops():
            if isinstance(op, DropOp):
                seen["dropped"] += len(op.chunks)
                for holder, pieces in held.items():
                    lost = set(op.chunks) & set(pieces)
                    assert not lost, (seed, step, holder, "dropped before it was read")
            if isinstance(op, SaveOp):
                seen["pressed"] += bool(held)
        for pieces in held.values():
            for c, tier in pieces.items():
                record = store.chunks.get(c) or store.orphans[c]
                assert record.chunk.tier is tier, (seed, step, "moved before it was read")
    return seen


@pytest.mark.parametrize("lru", ["0", "1"])
@pytest.mark.parametrize("chats, disk_chats", [(3.2, 6.5), (3.2, 3.5), (2.2, 50)])
def test_nothing_that_a_chat_is_about_to_read_is_dropped(monkeypatch, lru, chats, disk_chats):
    monkeypatch.setenv("VLLM_V41_STORE_LRU", lru)
    total = dict(found=0, dropped=0, pressed=0)
    for seed in range(30):
        for k, v in life(index(chats, disk_chats), seed).items():
            total[k] += v
    assert min(total.values()) > 200, total  # chats were found, others saved beside them, and pieces did go


@pytest.mark.parametrize("lru", ["0", "1"])
def test_a_store_without_the_hold_is_caught(monkeypatch, lru):
    monkeypatch.setenv("VLLM_V41_STORE_LRU", lru)
    real = StoreIndex.hit

    def hit(self, candidate, holder):
        op = real(self, candidate, holder)
        self._held.clear()
        self.leases.clear()
        return op

    monkeypatch.setattr(StoreIndex, "hit", hit)
    with pytest.raises((AssertionError, KeyError)):
        for seed in range(30):
            life(index(3.2, 6.5), seed)
