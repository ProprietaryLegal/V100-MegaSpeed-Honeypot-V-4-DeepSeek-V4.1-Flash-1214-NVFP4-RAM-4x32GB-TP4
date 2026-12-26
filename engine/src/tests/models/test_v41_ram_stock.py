# SPDX-License-Identifier: Apache-2.0
"""The memory that experts, chats and prompts share (experts/v41ram/stock.py, kv_pages.py), without a card.

``Board`` is a card's memory made of the processor's: a handle keeps its words wherever it is mapped, and touching an address with
nothing behind it ends the program, as it ends a launch on a card.
"""

import ctypes
import mmap
import os
import random
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import config
from vllm.model_executor.layers.fused_moe.experts.v41ram import stock as stock_module
from vllm.model_executor.layers.fused_moe.experts.v41ram import lease as lease_module
from vllm.model_executor.layers.fused_moe.experts.v41ram.lease import Lease, Loan, Unread
from vllm.model_executor.layers.fused_moe.experts.v41ram.stock import COUNT, PIECE, RECORD, Stock, Stretch, clear_end, fill
from vllm.models.deepseek_v41 import kv_pages
from vllm.models.deepseek_v41.kv_pages import SlotPages

SOURCES = {2: 2, 8: 2, 14: 2, 20: 1}  # the layers that keep a text's rows, and tokens a row
LONGEST = 32_768
LAYERS, EXPERTS = 40, 384

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
_libc.mmap.restype = ctypes.c_void_p
_libc.mprotect.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
_FIXED, _NONE, _NORESERVE = 0x10, 0, 0x4000


@dataclass(frozen=True)
class Handle:
    at: int
    size: int


class Board:
    def __init__(self, size: int) -> None:
        self.size, self.used = size, 0
        self.file = os.memfd_create("board")
        os.ftruncate(self.file, size)
        self.mapped: dict[int, Handle] = {}
        self.opened: set[int] = set()

    def _place(self, address, size, protection, flags, file, offset):
        got = _libc.mmap(address, size, protection, flags, file, offset)
        assert got not in (None, ctypes.c_void_p(-1).value), os.strerror(ctypes.get_errno())
        return got

    def reserve(self, size: int) -> int:
        got = self._place(None, size + PIECE, _NONE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _NORESERVE, -1, 0)
        return -(-got // PIECE) * PIECE

    def make(self, size: int) -> Handle:
        if self.used + size > self.size:
            raise RuntimeError("the card is full")
        self.used += size
        return Handle(self.used - size, size)

    def map(self, address: int, size: int, handle: Handle) -> None:
        assert handle.size == size and handle not in self.mapped.values(), "a piece at two addresses"
        assert all(a + h.size <= address or address + size <= a for a, h in self.mapped.items()), "two pieces at one address"
        self._place(address, size, _NONE, mmap.MAP_SHARED | _FIXED, self.file, handle.at)
        self.mapped[address] = handle

    def open(self, address: int, size: int) -> None:
        at = address
        while at < address + size:
            self.opened.add(at)
            at += self.mapped[at].size
        assert at == address + size
        assert _libc.mprotect(address, size, mmap.PROT_READ | mmap.PROT_WRITE) == 0

    def unmap(self, address: int, size: int) -> None:
        assert self.mapped.pop(address).size == size, "a part of a piece"
        self.opened.remove(address)
        self._place(address, size, _NONE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | _NORESERVE | _FIXED, -1, 0)


def memory(base: int, shape, _typestr="|u1"):
    return np.ctypeslib.as_array((ctypes.c_uint8 * int(np.prod(shape))).from_address(base)).reshape(shape)


class NoDesk:
    def begin(self, base, size):
        self.lent = (base, size)

    def end(self):
        del self.lent
        return 0


class Experts:
    """The table's owner. Between two loans every free place gets an expert; an expert's words are its number."""

    def __init__(self, stock: Stock, seed: int) -> None:
        self.stock, self.random = stock, random.Random(seed)
        self.place = np.full((LAYERS, EXPERTS), COUNT, np.int32)
        self.usable, self.lent = stock.usable, False
        self.loans = 0
        self.bring()

    def words(self, place: int) -> np.ndarray:
        """Eight bytes every 64 KiB of a place, and its last eight."""
        whole = memory(self.stock.pool.base + place * RECORD, (RECORD,)).view(np.uint64)
        return whole[np.append(np.arange(0, RECORD // 8, 8192), RECORD // 8 - 1)]

    def bring(self) -> None:
        flat = self.place.reshape(-1)
        free = sorted(set(range(self.usable)) - set(flat[flat != COUNT].tolist()))
        absent = np.flatnonzero(flat == COUNT).tolist()
        for p, e in zip(free, self.random.sample(absent, len(free)), strict=True):
            whole = memory(self.stock.pool.base + p * RECORD, (RECORD,)).view(np.uint64)
            whole[np.append(np.arange(0, RECORD // 8, 8192), RECORD // 8 - 1)] = e + 1
            flat[e] = p

    def hold(self, places):
        assert not self.lent
        self.lent = True
        self.loans += 1
        return stock_module.clear_end(self.place, self.usable, places).place

    def release(self, place):
        assert self.lent
        self.place, self.usable, self.lent = place.copy(), self.stock.usable, False
        self.check()
        self.bring()

    def check(self) -> None:
        flat = self.place.reshape(-1)
        held = np.flatnonzero(flat != COUNT)
        assert len(set(flat[held].tolist())) == len(held)
        assert self.usable * RECORD <= self.stock.pool.mapped and (flat[held] < self.usable).all(), "the table names a place without memory"
        for e in held.tolist():
            assert (self.words(int(flat[e])) == e + 1).all(), f"expert {e} lost its words"


@pytest.fixture
def make_card(monkeypatch):
    monkeypatch.setattr(kv_pages, "_DeviceView", memory)

    def make(chats: int = 3, own: int = 40, seed: int = 0):
        board = Board((own * RECORD // PIECE + 1 + chats * 40) * PIECE)
        stock = Stock(board, NoDesk())
        slots = [SlotPages(SOURCES, LONGEST, torch.device("cpu"), stock) for _ in range(chats)]
        stock.add(own * RECORD + PIECE)
        stock.table = Experts(stock, seed)
        assert stock.chats == slots
        stock.opened = True  # the start is over; here every chat still has its full length
        return board, stock, slots

    return make


def rows_of(slot: SlotPages):
    return [(t, t.needed(slot.end)) for t in slot.tables]


def write(slot: SlotPages, first: int, end: int, salt: int) -> None:
    for i, t in enumerate(slot.tables):
        a, b = first // t.ratio, end // t.ratio
        t.tensor[a:b] = (torch.arange(a, b) * 7 + salt + i).remainder(251).to(torch.uint8)[:, None]


def right(slot: SlotPages, end: int, salt: int) -> bool:
    return all(
        bool((t.tensor[: end // t.ratio] == (torch.arange(end // t.ratio) * 7 + salt + i).remainder(251).to(torch.uint8)[:, None]).all())
        for i, t in enumerate(slot.tables)
    )


def walk(board, stock, slots, steps: int, seed: int):
    """Chats begin, write and rest in any order; the experts fill what is left."""
    r = random.Random(seed)
    length = [0] * len(slots)
    seen = []
    for step in range(steps):
        k = r.randrange(len(slots))
        slot = slots[k]
        if length[k] == 0 or r.random() < 0.25:
            keep = r.randrange(length[k] + 1)  # the next turn goes on from here
            length[k] = min(LONGEST, max(keep, r.choice((1, 40, 900, 5_000, 20_000, LONGEST))))
            slot.start(length[k])
            write(slot, keep, length[k], k)
        else:
            new = min(LONGEST, length[k] + r.choice((1, 6, 500, 3_000)))
            before = {id(t): t.mapping.mapped for t in slot.tables}
            slot.ensure(new)
            for t in slot.tables:
                fresh = t.tensor.view(-1)[before[id(t)] : t.mapping.mapped]
                assert not fresh.any(), "new rows still hold an expert"
            write(slot, length[k], new, k)
            length[k] = new
        for j, s in enumerate(slots):
            if length[j]:
                assert s.end >= min(LONGEST, length[j] + 512)
                assert all(t.mapping.mapped >= need for t, need in rows_of(s))
                assert right(s, length[j], j), f"chat {j} lost rows at step {step}"
        stock.table.check()
        assert board.opened == set(board.mapped), "memory that may not be read"
        assert len(board.mapped) == len(stock.pool.pieces) + sum(len(t.mapping.stretch.pieces) for s in slots for t in s.tables)
        seen.append((stock.usable, hash(stock.table.place.tobytes())))
    return seen


def test_chats_and_experts_share_the_memory(make_card):
    board, stock, slots = make_card()
    full = stock.usable
    assert sum(stock.shares().values()) == board.used
    for s in slots:
        s.start(0)
    wide = stock.usable
    assert sum(stock.shares().values()) == board.used
    assert stock.shares()["the chats' pages"] == sum(t.mapping.mapped for s in slots for t in s.tables)
    assert wide > full + 10  # what three empty chats leave holds experts
    seen = walk(board, stock, slots, 40, seed=1)
    assert len({u for u, _ in seen}) > 5
    for s in slots:
        s.start(LONGEST)
    assert stock.usable == full  # three full chats have all that they were promised


def test_until_the_start_is_over_every_chat_keeps_its_length(make_card):
    _, stock, slots = make_card(own=12)
    stock.opened = False
    full, long = stock.usable, stock.shares()["the chats' pages"]
    for tokens in (0, 900, LONGEST):  # the first prompts of the start
        slots[1].start(tokens)
        slots[1].ensure(min(LONGEST, tokens + 6))
        assert stock.usable == full and stock.shares()["the chats' pages"] == long
    with pytest.raises(RuntimeError, match="start is not over"), stock.moving(0):
        pass
    stock.open()
    assert stock.usable > full + 10 and all(s.end < 5_000 for s in slots)
    with pytest.raises(RuntimeError, match="already"):
        stock.open()


def test_four_cards_do_the_same(make_card):
    walks = []
    for _ in range(2):
        board, stock, slots = make_card(own=12)
        walks.append(walk(board, stock, slots, 15, seed=7))
    assert walks[0] == walks[1]


def test_a_chat_that_writes_moves_the_end_rarely(make_card):
    _, stock, slots = make_card(own=12)
    slots[0].start(2_000)
    loans = stock.table.loans
    for tokens in range(2_000, 12_000, 6):
        slots[0].ensure(tokens)
    assert 1 <= stock.table.loans - loans <= 3


@pytest.mark.parametrize("wrong", ["keeps the table", "does not clear"])
def test_a_broken_build_is_noticed(make_card, monkeypatch, wrong):
    if wrong == "keeps the table":
        monkeypatch.setattr(stock_module, "clear_end", lambda place, *_: stock_module.Cleared(place, (), ()))
    else:
        monkeypatch.setattr(kv_pages._Table, "_clear", lambda self, start: None)
    board, stock, slots = make_card(own=12)
    with pytest.raises(AssertionError, match="without memory|still hold an expert"):
        walk(board, stock, slots, 25, seed=1)


@pytest.mark.parametrize("seed", range(20))
def test_the_least_useful_leave(seed):
    r = np.random.default_rng(seed)
    usable = int(r.integers(50, 700))
    floor = int(r.integers(1, usable + 1))
    empty = int(r.integers(0, floor // 2 + 1))
    place = np.full((LAYERS, EXPERTS), COUNT, np.int32)
    held = r.permutation(LAYERS * EXPERTS)[: int(r.integers(0, usable + 1))]
    place.reshape(-1)[held] = r.permutation(usable)[: len(held)]
    worth = np.round(r.random(place.shape), 2)  # many are equal
    got = clear_end(place, usable, floor, worth, empty)
    best = sorted(held.tolist(), key=lambda e: (-worth.reshape(-1)[e], e))[: floor - empty]
    now = got.place.reshape(-1)
    assert set(np.flatnonzero(now != COUNT).tolist()) == set(best)
    lies = {int(place.reshape(-1)[e]): e for e in held.tolist()}
    for a, b in r.permutation(np.array(got.copies, np.int64).reshape(-1, 2)).tolist():  # in any order
        assert a >= floor > b
        lies[b] = lies[a]
    assert all(now[e] < floor and lies[int(now[e])] == e for e in best)
    assert sorted(got.free) == list(got.free) and len(got.free) == floor - len(best) >= empty
    assert set(got.free).isdisjoint(now[best].tolist())
    assert (place.reshape(-1)[held] < usable).all()  # the table that was given is as it was


def test_without_a_worth_the_end_leaves():
    place = np.full((LAYERS, EXPERTS), COUNT, np.int32)
    place[3, :10] = np.arange(10)
    got = clear_end(place, 10, 7)
    assert got.copies == () and got.free == ()
    assert got.place[3, :7].tolist() == list(range(7)) and (got.place[3, 7:] == COUNT).all()
    with pytest.raises(ValueError, match="worth"):
        clear_end(place, 10, 7, None, 1)
    place[4, 0] = 3
    with pytest.raises(ValueError, match="twice"):
        clear_end(place, 10, 7)
    place[4, 0] = 10
    with pytest.raises(ValueError, match="behind"):
        clear_end(place, 10, 7)


def test_a_prompt_has_the_last_places(make_card):
    _, stock, slots = make_card()
    slots[0].start(0)
    end = stock.pool.base + stock.pool.mapped
    for buffers, tensors in ((0, 0), (1, 0), (RECORD + 1, 0), (0, 1), (0, PIECE), (12_345, 7 * PIECE + 5), (20 << 20, 100 << 20)):
        room = stock.plan(buffers, tensors)
        assert room.size >= tensors and room.size % PIECE == 0 and room.base + room.size == end
        left = room.base - stock.pool.base - room.floor * RECORD
        assert buffers <= left < buffers + RECORD  # no place more than it must be
    stock.lend(room)
    assert stock.desk.lent == (room.base, room.size)
    with pytest.raises(RuntimeError, match="between two of its steps"):
        slots[0].start(LONGEST)
    with pytest.raises(RuntimeError, match="already"):
        stock.lend(room)
    stock.settle()
    with pytest.raises(RuntimeError, match="no prompt"):
        stock.settle()
    slots[0].start(LONGEST)
    with pytest.raises(RuntimeError, match="moved"):
        stock.lend(room)
    with pytest.raises(ValueError, match="a prompt wants"):
        stock.plan(stock.pool.mapped, 0)


def test_the_pool_takes_what_the_card_has_left():
    board = Board(200 * PIECE)
    stock = Stock(board, NoDesk())
    others = 37 * PIECE + 12_345
    used = lambda: board.used + others
    added = fill(stock, 120 * PIECE, used, lambda mine: min(mine, 70 * PIECE + 99))  # another card has less
    assert added == 70 * PIECE and stock.pool.mapped == added and stock.usable == added // RECORD
    assert [p.size for p in stock.pool.pieces] == [64 * PIECE, 6 * PIECE]
    with pytest.raises(RuntimeError, match="no memory is left"):
        fill(stock, 107 * PIECE, used, lambda mine: mine)
    chat = Stretch(board, 4 * PIECE)
    chat.put(stock.make(4))
    stock.give(chat.take(2))
    with pytest.raises(RuntimeError, match="behind the pool's own"):
        stock.add(PIECE)
    with pytest.raises(RuntimeError, match="not its own"):
        stock.take(3)


# ---- who has the pool, step by step --------------------------------------------------------------------------------------------------------


BUFFERS = (9 << 20) + 17  # of a prompt step


def room_of(rows: int) -> int:
    """For its tensors."""
    return (64 << 20) + rows * 32_768


class Card:
    """The pool on the card: its table, and records that move from place to place."""

    def __init__(self, stock: Stock) -> None:
        self.stock, self.table = stock, np.full((LAYERS, EXPERTS), COUNT, np.int32)

    def words(self, place: int) -> np.ndarray:
        return memory(self.stock.pool.base + place * RECORD, (RECORD,))

    def write(self, place) -> None:
        assert ((place < self.stock.usable) | (place == COUNT)).all()
        self.table = place.copy()

    def move(self, copies) -> None:
        for a, b in copies:
            self.words(b)[:] = self.words(a)

    def quiet(self) -> None:
        return None

    def bring(self, expert: int, place: int) -> None:
        self.words(place).view(np.uint64)[:] = expert + 1

    def round(self) -> None:
        """A step computes: what the table names is there, whole."""
        flat = self.table.reshape(-1)
        for e in np.flatnonzero(flat != COUNT).tolist():
            assert (self.words(int(flat[e])).view(np.uint64) == e + 1).all(), f"expert {e} lost its words"


class Moves:
    """The mover: while the pool is its, every step hides a few experts and brings others into the free places but ``spare``."""

    spare = 5

    def __init__(self, card: Card, seed: int) -> None:
        self.card, self.random = card, random.Random(seed)
        self.place, self.places, self.score = card.table.copy(), card.stock.usable, np.zeros((LAYERS, EXPERTS))
        self.mine, self.loans = True, 0

    def begin(self) -> None:
        if not self.mine:
            return
        flat = self.place.reshape(-1)
        held = np.flatnonzero(flat != COUNT).tolist()
        for e in self.random.sample(held, min(3, len(held))):
            flat[e] = COUNT
        free = sorted(set(range(self.places)) - set(flat[flat != COUNT].tolist()))[self.spare :]
        for p, e in zip(free, self.random.sample(np.flatnonzero(flat == COUNT).tolist(), len(free)), strict=True):
            self.card.bring(e, p)
            flat[e] = p
            self.score.reshape(-1)[e] = self.random.random()
        self.card.write(self.place)

    def borrow(self) -> Loan:
        assert self.mine
        self.mine = False
        self.loans += 1
        return Loan(self.place.copy(), COUNT, self.score.copy(), self.places)

    def quiet(self) -> None:
        return None

    def give_back(self, place, places, score) -> None:
        assert not self.mine and places == self.card.stock.usable
        assert ((place < places) | (place == COUNT)).all() and np.count_nonzero(place != COUNT) <= places - self.spare
        assert (place == self.card.table).all()
        self.place, self.places, self.score, self.mine, self.given = place.copy(), places, score.copy(), True, place.copy()


def serve(stock, slots, lease, card, mover, steps: int, seed: int) -> list[int]:
    """What a worker does, in its order: chats write, prompts are read in one or more steps, rounds of other chats come in between."""
    r = random.Random(seed)
    unread = Unread(6)
    length, reading = [0] * len(slots), None  # reading: (chat, tokens left)
    seen = []
    for step in range(steps):
        chats = [k for k, n in enumerate(length) if n]
        new, scheduled, gone = {}, {}, []
        if reading is None and (not chats or r.random() < 0.3):
            k = r.randrange(len(slots))
            tokens = r.choice((40, 877, 9_000, LONGEST - 8))
            reading, new[f"r{step}"], name = (k, tokens, f"r{step}"), tokens, f"r{step}"
        prompt = reading is not None and (bool(new) or r.random() < 0.6 or not chats)
        if prompt:
            k, left, name = reading
            rows = min(left, 4_092)
            scheduled[name] = rows
        elif reading is not None and r.random() < 0.1:
            gone, reading = [reading[2]], None  # its caller has gone in the middle of the prompt
        lease.begin(unread.step(gone, new, scheduled))
        if new:
            slots[k].start(tokens)
            length[k] = tokens
        if prompt:
            loan = lease.borrow(rows)
            assert loan.places == stock.room.floor and stock.room.size >= room_of(rows)
            memory(stock.pool.base + loan.places * RECORD, (BUFFERS,))[:] = 0xFD  # the step's own
            place = loan.place.copy()
            flat = place.reshape(-1)
            assert ((flat < loan.places) | (flat == COUNT)).all()
            card.write(place)
            memory(stock.room.base, (stock.room.size,))[:] = 0xFF  # the prompt's tensors
            card.round()
            held = np.flatnonzero(flat != COUNT).tolist()
            for e, f in zip(r.sample(held, min(4, len(held))), r.sample(np.flatnonzero(flat == COUNT).tolist(), 4), strict=False):
                flat[f], flat[e] = flat[e], COUNT  # one leaves, another one comes into its place
                card.bring(f, int(flat[f]))
            card.write(place)
            card.round()
            lease.give_back(place, loan.score)
            memory(stock.room.base, (stock.room.size,))[:] = 0xFE  # the drafter's, behind the step
            reading = (k, left - rows, name) if left > rows else None
        else:
            k = r.choice(chats)
            length[k] = min(LONGEST, length[k] + r.choice((6, 300, 2_000)))
            slots[k].ensure(length[k])
            card.round()
        seen.append(lease.leased)
        assert lease.leased or mover.mine
    return seen


@pytest.fixture
def make_worker(make_card):
    def make(seed: int, kind: type[Lease] = Lease):
        board, stock, slots = make_card(chats=2, own=90, seed=seed)
        card = Card(stock)
        mover = Moves(card, seed)
        lease = kind(stock, card, mover, lambda rows: BUFFERS)
        lease.tensors_too(room_of)
        for s in slots:
            s.start(0)
        return stock, slots, lease, card, mover

    return make


@pytest.mark.parametrize("seed", range(2))
def test_nobody_reads_what_another_one_has_overwritten(make_worker, seed):
    stock, slots, lease, card, mover = make_worker(seed)
    seen = serve(stock, slots, lease, card, mover, 40, seed)
    assert True in seen and False in seen
    lease.begin(False)
    assert not lease.leased and stock.room is None and mover.mine and mover.places == stock.usable


def test_who_follows_the_chat_finds_empty_places_behind_a_prompt(make_worker):
    stock, _, lease, card, mover = make_worker(0)
    lease.tensors_too(lambda rows: 0)
    lease.begin(True)
    loan = lease.borrow(7)
    place, score = loan.place.copy(), np.random.default_rng(0).random((LAYERS, EXPERTS))
    flat = place.reshape(-1)
    free = sorted(set(range(loan.places)) - set(flat[flat != COUNT].tolist()))
    flat[np.flatnonzero(flat == COUNT)[: len(free)]] = free  # it leaves nothing empty but the places of its buffers
    empty = stock.usable - loan.places
    assert empty < mover.spare and np.count_nonzero(place != COUNT) == loan.places
    for e in np.flatnonzero(flat != COUNT):
        card.bring(int(e), int(flat[e]))
    card.write(place)
    lease.give_back(place, score)
    lease.begin(False)
    card.round()
    given = mover.given.reshape(-1)
    assert np.count_nonzero(given != COUNT) == stock.usable - mover.spare
    named = np.flatnonzero(flat != COUNT)
    least = named[np.argsort(score.reshape(-1)[named])[: mover.spare - empty]]
    assert set(np.flatnonzero((flat != COUNT) & (given == COUNT)).tolist()) == set(least.tolist())


class TooEarly(Lease):
    """Gives the pool back while tensors of the prompt still live in its last places."""

    def give_back(self, place, score):
        super().give_back(place, score)
        self._loan = None
        self.mover.give_back(place, self.stock.usable, score)
        self.mover.begin()


def test_two_broken_builds_are_noticed(make_worker, monkeypatch):
    stock, slots, lease, card, mover = make_worker(0, TooEarly)
    with pytest.raises(AssertionError, match="lost its words"):
        serve(stock, slots, lease, card, mover, 40, 0)
    stock, slots, lease, card, mover = make_worker(0)
    monkeypatch.setattr(lease_module, "clear_end", lambda place, *_: stock_module.Cleared(place, (), ()))
    with pytest.raises(AssertionError):
        serve(stock, slots, lease, card, mover, 40, 0)


def test_a_prompt_is_under_way_until_it_is_read():
    u = Unread(6)
    assert not u.step([], {}, {})
    assert u.step([], {"a": 9_000}, {"a": 4_092})
    assert u.step([], {}, {"b": 6})  # a round of another chat
    assert u.step([], {}, {"a": 4_092})
    assert u.step([], {}, {"a": 816})  # its last step still needs the pool
    assert not u.step([], {}, {"a": 6})
    assert not u.step([], {"c": 5}, {"c": 5})  # a round reads so few
    assert u.step([], {"d": 7_000}, {"d": 4_092})
    assert not u.step(["d"], {}, {})  # its caller has gone


def test_the_three_switches(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    limit, room, chats = {"VLLM_V41_CARD_LIMIT_MIB": "32330"}, {"VLLM_V41_RAM_PROMPT_ROOM": "1"}, {"VLLM_V41_RAM_CHAT_PAGES": "1"}
    off = config.parse(on)
    assert (off.spare_mib, off.chat_pages, off.prompt_room) == (None, False, False)
    all_on = config.parse({**on, **limit, **room, **chats, "VLLM_V41_RAM_SPARE_MIB": "256", "VLLM_V41_PROMPT_CACHE": "0"})
    assert (all_on.places, all_on.spare_mib, all_on.chat_pages, all_on.prompt_room) == (3840, 256, True, True)
    assert all_on.more_mib == 136 and config.parse({**on, **room, "VLLM_V41_RAM_MORE_MIB": "-300"}).more_mib == -300
    names = {"VLLM_V41_RAM_NAME_TENSORS": "1"}
    assert not all_on.name_tensors and config.parse({**on, **limit, **room, **names}).name_tensors
    for wrong, said in (
        ({"VLLM_V41_RAM_SPARE_MIB": "256"}, "CARD_LIMIT"),  # the rest of what?
        ({**limit, "VLLM_V41_RAM_SPARE_MIB": "a lot"}, "whole number"),
        ({**limit, "VLLM_V41_RAM_SPARE_MIB": "256"}, "CHAT_PAGES=1"),  # a chat that grows would find the card full
        ({**chats, "VLLM_V41_PROMPT_CACHE": "3"}, "PROMPT_CACHE off"),  # it lies in the chats' unused pages
        ({**room, "VLLM_V41_ALLOC_GROW": "1"}, "ALLOC_GROW off"),  # torch cannot have both
        ({"VLLM_V41_RAM_CHAT_PAGES": "2"}, "0 or 1"),
        (names, "PROMPT_ROOM=1"),  # the tensors of what?
        ({"VLLM_V41_RAM_MORE_MIB": "136"}, "PROMPT_ROOM=1"),  # beside what?
        ({**room, "VLLM_V41_RAM_MORE_MIB": "1.5"}, "whole number"),
        ({"VLLM_V41_RAM_HOLES": "1"}, "SPARE_MIB"),  # memory for whom?
        ({**limit, **chats, "VLLM_V41_RAM_SPARE_MIB": "256", "VLLM_V41_RAM_HOLES": "1", "VLLM_V41_LOAD_GROW": "1"}, "LOAD_GROW off"),
        ({"VLLM_V41_RAM_EMBED": "1"}, "OPEN6=1"),  # nobody would move it
        ({**room, "VLLM_V41_RAM_MISS": "fetch", "VLLM_V41_RAM_LIBS": str(tmp_path), "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1"}, "MISS=ask"),
    ):
        with pytest.raises(ValueError, match=said):
            config.parse({**on, **wrong})
