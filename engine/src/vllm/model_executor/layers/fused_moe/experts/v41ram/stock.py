# SPDX-License-Identifier: Apache-2.0
"""One card's memory that the experts, the chats and the prompts share.

The pool of places (arena.py) is a range of addresses, reserved once. Memory lies behind its beginning: its first ``usable`` places can hold
experts, an address behind them is none. The end of the pool is the stock:

  a chat that needs more rows takes pieces of 2 MiB from the end; what it needs no longer goes back there (kv_pages.py);
  a prompt has the last places as its working memory while it is read (``lend``). The pieces stay where they are; their places hold nobody.

So a card holds as many experts as it can at every moment, and no graph notices: addresses never change, only what the table says.

Until ``open``, at the end of the start, every chat has its full length: what the card holds then is what it holds at the most.
Every piece lies behind exactly one Stretch, and a stretch has memory behind its beginning only. The pool's end moves only while the
table is the caller's alone (a loan, csrc/v41ram/moves.h): then the four cards give up the same places at the same step, and the
experts of least worth leave, wherever they lie.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, NewType, Protocol

import numpy as np
from numpy.typing import NDArray

from .layout import RECORD

PIECE = 2 << 20
COUNT = 7_296  # places the addresses are for: 33.1 GB, more than a card can have for them. In the table it stands for "not on the cards"
_OWN = 64 * PIECE  # the pool's own memory comes in handles of this size

Bytes = NewType("Bytes", int)


class Memory(Protocol):
    """The driver, on one card (driver.py)."""

    def reserve(self, size: int) -> int: ...  # addresses with nothing behind them
    def make(self, size: int) -> Any: ...  # memory without an address
    def map(self, address: int, size: int, handle: Any) -> None: ...
    def open(self, address: int, size: int) -> None: ...  # what is mapped there may be read and written from here on
    def unmap(self, address: int, size: int) -> None: ...  # exactly what one ``map`` put there; the caller has waited for its users


@dataclass(frozen=True, slots=True)
class Piece:
    handle: Any
    size: int


class Stretch:
    """Addresses with memory behind their first ``mapped`` bytes."""

    def __init__(self, memory: Memory, size: int) -> None:
        if size <= 0 or size % PIECE:
            raise ValueError(f"a stretch of addresses is made of whole pieces of {PIECE} bytes, not {size}")
        self.memory, self.size = memory, size
        self.base = memory.reserve(size)
        self.pieces: list[Piece] = []
        self.mapped = 0

    def put(self, pieces: Sequence[Piece]) -> None:
        """At the end. What lies in them is whatever their last owner wrote."""
        first = self.mapped
        if first + sum(p.size for p in pieces) > self.size:
            raise ValueError(f"{len(pieces)} pieces do not fit behind {first} of {self.size} bytes")
        for p in pieces:
            self.memory.map(self.base + self.mapped, p.size, p.handle)
            self.pieces.append(p)
            self.mapped += p.size
        if pieces:
            self.memory.open(self.base + first, self.mapped - first)

    def take(self, n: int) -> list[Piece]:
        """The last ``n``. Every launch and copy that used them has ended."""
        if not 0 <= n <= len(self.pieces):
            raise ValueError(f"{n} pieces wanted, {len(self.pieces)} are there")
        taken = []
        for _ in range(n):
            p = self.pieces.pop()
            self.mapped -= p.size
            self.memory.unmap(self.base + self.mapped, p.size)
            taken.append(p)
        return taken


@dataclass(frozen=True, slots=True)
class Cleared:
    place: NDArray[np.int32]  # the table from now on, of the shape it had
    copies: tuple[tuple[int, int], ...]  # from place to place on the card; none reads what another one writes
    free: tuple[int, ...]  # places that hold nobody now, the lowest first


def clear_end(place: NDArray[np.int32], usable: int, floor: int, worth: NDArray[np.floating] | None = None, empty: int = 0) -> Cleared:
    """The places from ``floor`` on give up their experts, and ``empty`` places below it hold nobody afterwards.

    ``place``: every expert's place, COUNT for one that is not on the card. With ``worth`` those of least worth leave, wherever they lie,
    and the others of the end move into their places; without it the experts of the end leave. The four cards find the same."""
    if not 0 <= floor <= usable <= COUNT or not 0 <= empty <= floor:
        raise ValueError(f"{usable} places cannot be cut to {floor} with {empty} of them empty")
    if worth is None and empty:
        raise ValueError("who gives way for the empty places? Their worth is needed")
    new = place.ravel().copy()
    held = np.flatnonzero(new != COUNT)
    taken = np.bincount(new[held], minlength=usable)
    if len(taken) != usable or (taken > 1).any():
        raise ValueError(f"the table names a place twice, or one behind the {usable} there are")
    if worth is None:
        new[held[new[held] >= floor]] = COUNT
        stay = held[new[held] != COUNT]
    else:
        if worth.shape != place.shape:
            raise ValueError(f"a worth for every expert is needed: {worth.shape} for {place.shape}")
        order = held[np.argsort(-worth.ravel()[held], kind="stable")]  # of equal ones the smaller number stays
        stay = np.sort(order[: floor - empty])
        new[order[floor - empty :]] = COUNT
    above = stay[new[stay] >= floor]
    free = np.setdiff1d(np.arange(floor, dtype=np.int32), new[stay], assume_unique=True)
    copies = tuple(zip(new[above].tolist(), free[: len(above)].tolist(), strict=True))
    new[above] = free[: len(above)]
    return Cleared(new.reshape(place.shape), copies, tuple(free[len(above) :].tolist()))


class Table(Protocol):
    """Who may say where the experts lie (lease.py)."""

    def hold(self, places: int) -> NDArray[np.int32]:
        """The table [40, 384] with nobody in the places from ``places`` on, COUNT where an expert is not on the cards. From here to
        ``release`` nobody else changes it, no launch of this card runs any more and no copy into the pool."""
        ...

    def release(self, place: NDArray[np.int32]) -> None:
        """What the card's table says for every launch from here on. The pool has its new end."""
        ...


class Chat(Protocol):
    """A chat's tables (kv_pages.SlotPages)."""

    def start(self, prompt: int) -> None: ...  # room for a text of so many tokens, and what is more goes to the pool


class Desk(Protocol):
    """torch, which takes a prompt's tensors from the lent addresses (lent.py)."""

    def begin(self, base: int, size: int) -> None: ...
    def end(self) -> int: ...  # raises if a tensor still lies there; the most bytes of tensors that there were at one time


@dataclass(frozen=True, slots=True)
class Room:
    """What a prompt step has of the pool. Places from ``floor`` on hold nobody: the step's own buffers begin at place ``floor``, and behind
    them lie the ``size`` bytes from the address ``base`` on, whole pieces, for its tensors (none: they lie elsewhere)."""

    base: int
    size: int
    floor: int


class Stock:
    """One a card. Whole --lend--> lent --settle--> whole. Pieces come and go only while it is whole, and only once it is ``opened``."""

    def __init__(self, memory: Memory, desk: Desk) -> None:
        self.memory, self.desk = memory, desk
        self.pool = Stretch(memory, -(-COUNT * RECORD // PIECE) * PIECE)
        self.table: Table | None = None  # from the first step on
        self.room: Room | None = None
        self.chats: list[Chat] = []  # each comes by itself, with its full length
        self.opened = False
        self.returned = 0  # bytes that torch counts as its own and the card has again (holes.py)
        self._own = 0  # pieces at the pool's beginning that never leave it
        self._chats = 0  # pieces made for the chats, wherever they are

    @property
    def usable(self) -> int:
        """Places with memory behind all of their bytes."""
        return min(self.pool.mapped // RECORD, COUNT)

    # -- the start ----------------------------------------------------------------------------------------------------------------------
    def add(self, size: int) -> None:
        """The pool's own memory, before the first piece of a chat lies behind it."""
        if len(self.pool.pieces) != self._own:
            raise RuntimeError("pieces of the chats lie behind the pool's own already")
        size -= size % PIECE
        sizes = [_OWN] * (size // _OWN) + ([size % _OWN] if size % _OWN else [])
        self.pool.put([Piece(self.memory.make(n), n) for n in sizes])
        self._own = len(self.pool.pieces)

    def make(self, n: int) -> list[Piece]:
        """Pieces for a chat at the start, when every chat has its full length."""
        self._chats += n
        return [Piece(self.memory.make(PIECE), PIECE) for _ in range(n)]

    def open(self) -> None:
        """The end of the start, behind the last ``add``: what the chats do not need holds experts from here on."""
        if self.opened:
            raise RuntimeError("the chats and the pool share the memory already")
        self.opened = True
        for chat in self.chats:
            chat.start(0)

    def shares(self) -> dict[str, int]:
        """Bytes, for the account of the card."""
        chats = self._chats - (len(self.pool.pieces) - self._own)
        shares = {"the pool of experts": self.pool.mapped, "the chats' pages": chats * PIECE}
        return shares if not self.returned else {**shares, "taken back from between the weights, counted above as given out by PyTorch": -self.returned}

    # -- chats --------------------------------------------------------------------------------------------------------------------------
    @contextmanager
    def moving(self, leaving: int) -> Iterator[None]:
        """Around ``give`` and ``take``: the pool loses ``leaving`` pieces on balance (fewer than none: it gains). What gives comes first."""
        if self.table is None or not self.opened:
            raise RuntimeError("the pool has no table yet, or the start is not over")
        if self.room is not None:
            raise RuntimeError("a prompt works in the pool's last places: a chat's pieces change between two of its steps")
        after = min((self.pool.mapped - leaving * PIECE) // RECORD, COUNT)
        if leaving > len(self.pool.pieces) - self._own:
            raise RuntimeError(f"the chats ask for {leaving} pieces, {len(self.pool.pieces) - self._own} of theirs lie in the pool")
        place = self.table.hold(min(after, self.usable))
        yield
        if self.usable != after:
            raise RuntimeError(f"{after} places were announced, there are {self.usable}")
        self.table.release(place)

    def give(self, pieces: Sequence[Piece]) -> None:
        self.pool.put(pieces)

    def take(self, n: int) -> list[Piece]:
        if n > len(self.pool.pieces) - self._own:
            raise RuntimeError(f"{n} pieces wanted, the pool has {len(self.pool.pieces) - self._own} that are not its own")
        return self.pool.take(n)

    # -- prompts ------------------------------------------------------------------------------------------------------------------------
    def plan(self, buffers: int, tensors: int) -> Room:
        """The last places, for so many bytes of each. Whoever uses them has emptied them before (``clear_end``)."""
        size = -(-tensors // PIECE) * PIECE
        start = self.pool.mapped - size
        floor = min((start - buffers) // RECORD, COUNT)
        if min(buffers, tensors) < 0 or floor < 1:
            raise ValueError(f"a prompt wants {buffers} bytes and {tensors} for its tensors, the pool has {self.pool.mapped}")
        return Room(self.pool.base + start, size, floor)

    def lend(self, room: Room) -> None:
        """From here on this thread's tensors lie in ``room``. Its places name no expert, in the order of the card's work."""
        if self.room is not None:
            raise RuntimeError("the pool's last places are lent already")
        if room.size < PIECE or room.base + room.size != self.pool.base + self.pool.mapped:
            raise RuntimeError("the pool's end has moved since the room was planned")
        self.desk.begin(room.base, room.size)
        self.room = room

    def settle(self) -> int:
        """The prompt is through: none of its tensors is alive. The places are the pool's again. Returns the bytes that its tensors took at the most."""
        if self.room is None:
            raise RuntimeError("no prompt has a part of the pool")
        took = self.desk.end()
        self.room = None
        return took


def fill(stock: Stock, limit: int, in_use: Callable[[], int], smallest: Callable[[int], int]) -> int:
    """The end of warm-up: all that this card has left below ``limit`` bytes in use becomes places, as much as the card with the least has.
    Returns the bytes added."""
    size = smallest(limit - in_use())
    if size < PIECE:
        raise RuntimeError(f"no memory is left for experts: a card is {-size} bytes over the limit of {limit}")
    stock.add(size)
    if (now := in_use()) > limit:
        raise RuntimeError(f"the pool was filled up to {limit} bytes, the card says {now}")
    return size - size % PIECE
