# SPDX-License-Identifier: Apache-2.0
"""Who has the pool of places, step by step, on one card. The four workers of a server do all of it alike, at the same steps.

  kept    the mover has it: between the rounds it brings the experts that the chats want and hides those they want no longer.
  leased  a prompt has it, from its first step until the first step that begins behind its last one. The prompt's steps say what lies
          where; a round of another chat in between uses the table as the step before left it.

  kept   --a prompt step borrows--> leased --another one borrows--> leased --a step begins and no prompt is unread--> kept

A prompt step works in the pool's last places (stock.Room). Its own buffers are through with the step's last launch. Its tensors
(``tensors_too``) live on until the next step begins: sampling and the drafter still read them. In either state the pool's end may
move for a chat's pages (stock.Table), but only while no tensors lie there: at the beginning of a step, before anything of it is launched.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from .prompt import Loan
from .stock import COUNT, Stock, clear_end


class Mover(Protocol):
    """Who brings and hides experts while chats are written."""

    spare: int  # places that it wants empty, for the next experts to come to; 0: it brings nobody, so an empty place stays empty

    def begin(self) -> None: ...  # a step begins, on the four cards at the same step: from now on this step's table holds

    def borrow(self) -> Loan: ...  # it moves nothing any more; what this card launches from now on is behind the copies under way

    def quiet(self) -> None: ...  # the host waits until none of its copies is under way

    def give_back(self, place: NDArray[np.int32], places: int, score: NDArray[np.float64]) -> None: ...  # behind the last launch of the loan

    def close(self) -> None: ...  # it brings nobody any more, and none of its copies is under way


class Table(Protocol):
    """The pool on the card (stock_arena.py). Everything goes to the stream that computes, in the order of the calls."""

    def write(self, place: NDArray[np.int32]) -> None: ...  # the whole table

    def move(self, copies: Sequence[tuple[int, int]]) -> None: ...  # records from place to place

    def quiet(self) -> None: ...  # the host waits until every launch of the stream has ended


class Lease:
    """One a card. ``buffers``: the bytes of a prompt step's own buffers, by its rows."""

    def __init__(self, stock: Stock, table: Table, mover: Mover, buffers: Callable[[int], int]) -> None:
        self.stock, self.table, self.mover, self.buffers = stock, table, mover, buffers
        self._tensors: Callable[[int], int] = lambda rows: 0
        self._rows = 0  # of the step whose tensors lie in the pool
        self.took: dict[int, int] = {}  # by its rows: the most bytes that a step's tensors had there
        self._loan: Loan | None = None  # leased: what the prompt's last step has left
        self._held: Loan | None = None  # for the length of ``Stock.moving``, borrowed for it if the mover had it
        stock.table = self

    @property
    def leased(self) -> bool:
        return self._loan is not None

    def tensors_too(self, tensors: Callable[[int], int]) -> None:
        """From the next step on a prompt's tensors lie in the pool, so many bytes for a step of so many rows."""
        self._tensors = tensors

    def begin(self, unread: bool) -> None:
        """The first thing of every step. ``unread``: some prompt is not read to its end yet, by this step or a later one."""
        if self.stock.room is not None:
            self.took[self._rows] = max(self.stock.settle(), self.took.get(self._rows, 0))
        if self._loan is not None and not unread:
            loan, self._loan = self._loan, None
            place, usable = loan.place, self.stock.usable
            if usable - np.count_nonzero(place != COUNT) < self.mover.spare:
                place = clear_end(place, usable, usable, loan.score, self.mover.spare).place
                self.table.write(place)
            self.mover.give_back(place, usable, loan.score)
        self.mover.begin()

    # -- a prompt step (prompt.Lender) ---------------------------------------------------------------------------------------------------
    def borrow(self, rows: int) -> Loan:
        """Before the step's first launch."""
        loan = self._loan or self.mover.borrow()
        room = self.stock.plan(self.buffers(rows), self._tensors(rows))
        cleared = clear_end(loan.place, self.stock.usable, room.floor, loan.score)
        self.table.move(cleared.copies)
        if room.size:
            self.stock.lend(room)
            self._rows = rows
        self._loan = Loan(cleared.place, loan.absent, loan.score, room.floor)
        return self._loan

    def give_back(self, place: NDArray[np.int32], score: NDArray[np.float64]) -> None:
        """Behind the step's last launch of an expert: what the card's table says now."""
        if self._loan is None:
            raise RuntimeError("a prompt gives the pool back that nobody lent it")
        self._loan = replace(self._loan, place=place.copy(), score=score.copy())

    # -- a chat's pages (stock.Table) ----------------------------------------------------------------------------------------------------
    def hold(self, places: int) -> NDArray[np.int32]:
        self._held = loan = self._loan or self.mover.borrow()
        self.mover.quiet()
        cleared = clear_end(loan.place, self.stock.usable, places, loan.score, self.mover.spare)
        self.table.move(cleared.copies)
        self.table.quiet()
        return cleared.place

    def release(self, place: NDArray[np.int32]) -> None:
        held, self._held = self._held, None
        if held is None:
            raise RuntimeError("the table is not held")
        self.table.write(place)
        if self._loan is None:
            self.mover.give_back(place, self.stock.usable, held.score)
        else:
            self._loan = replace(held, place=place, places=self.stock.usable)


class Unread:
    """How much of every request's prompt is still to be read, from what the scheduler tells all workers alike."""

    def __init__(self, round_rows: int) -> None:
        self._round, self._left = round_rows, dict[str, int]()

    def step(self, gone: Iterable[str], new: Mapping[str, int], scheduled: Mapping[str, int]) -> bool:
        """A step begins. ``new``: tokens that a request's prompt still has when it comes; ``scheduled``: tokens of this step. True: a
        prompt is under way that this step or a later one reads. What a round can read is no prompt."""
        for name in gone:
            self._left.pop(name, None)
        self._left.update(new)
        under_way = any(left > self._round for left in self._left.values())
        for name, tokens in scheduled.items():
            if name in self._left and (left := self._left.pop(name) - tokens) > 0:
                self._left[name] = left
        return under_way
