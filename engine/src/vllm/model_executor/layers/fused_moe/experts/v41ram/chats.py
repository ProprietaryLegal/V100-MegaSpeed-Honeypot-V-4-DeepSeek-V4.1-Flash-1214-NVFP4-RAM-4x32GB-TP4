# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_CHATS=1: the keeper is told whose round every round is, and knows the uses of every chat's experts apart (csrc/v41ram/chats.h, rule.h).

A chat is what goes on over many requests: a request that begins with all of the last prompt of a chat at rest is that chat's next one, any other is a
new chat. All four workers see the same requests in the same order, so they give the same numbers. Without this the keeper takes all rounds for those of
one chat: when two are written in turns, half of what it counts speaks for experts that the other one wants.
"""

from __future__ import annotations

import ctypes
import mmap
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .layout import CARDS, LAYERS

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput

KNOWN = 8  # chats, as many as the keeper knows (rule.h, kChats)
_NOBODY = "_dummy_req_"  # model_runner._dummy_run names its request so: the start measures the card with a step that no request brought
_TAIL = 64  # tokens at a prompt's end that the next request may write otherwise: the opened answer, a chat's last mark
_RING = 256  # rounds, kSeenRounds
_SIZE = 64 * CARDS + 8 * _RING
_SEEN_AT, _LINE, _NUMBER_AT = 139_264, 128 * LAYERS, 128 * (LAYERS - 1) + 76  # in the box: the rings of Seen, a round's line, the number of its last layer


@dataclass(slots=True, eq=False)
class _Chat:
    number: int
    prompt: list[int]  # of its last request
    at_rest: bool = False


class Numbers:
    """The chat of every step, from 1."""

    def __init__(self) -> None:
        self._chats: list[_Chat] = []  # the one that came last at the end
        self._of: dict[str, _Chat] = {}
        self._made = 0

    def step(self, output: SchedulerOutput) -> int | None:
        """None: a step in which nothing of the model runs, or one that the start makes for itself."""
        for request in output.finished_req_ids | (output.preempted_req_ids or set()):
            if (chat := self._of.pop(request, None)) is not None:
                chat.at_rest = True
        for new in output.scheduled_new_reqs:
            assert new.prefill_token_ids is not None, "the second model runner's requests bring their tokens"
            self._of[new.req_id] = self._comes(list(new.prefill_token_ids))
        if not output.num_scheduled_tokens:
            return None
        (request,) = output.num_scheduled_tokens  # a step is one request's (v41_multi_seq.py)
        return None if request.startswith(_NOBODY) else self._of[request].number

    def _comes(self, prompt: list[int]) -> _Chat:
        chat = max((c for c in self._chats if c.at_rest and _goes_on(c.prompt, prompt)), key=lambda c: len(c.prompt), default=None)
        if chat is None:
            self._made += 1
            chat = _Chat(self._made, prompt)
            if len(self._chats) >= KNOWN:
                self._chats.remove(next((c for c in self._chats if c.at_rest), self._chats[0]))
        else:
            self._chats.remove(chat)
        chat.prompt, chat.at_rest = prompt, False
        self._chats.append(chat)
        return chat


def _goes_on(last: Sequence[int], prompt: Sequence[int]) -> bool:
    n = len(last) - min(_TAIL, len(last) // 8)
    return n <= len(prompt) and prompt[:n] == last[:n]


class Chats:
    """One worker's hand in the file `chats`."""

    def __init__(self, folder: Path, card: int, box: torch.Tensor) -> None:
        """``box``: the bytes of the box, on the host."""
        path = folder / "chats"
        with path.open("r+b") as f:
            if (found := os.fstat(f.fileno()).st_size) != _SIZE:
                raise ValueError(f"{path} has {found} bytes, not {_SIZE}: build the program v41ram from the same tree")
            self._map = mmap.mmap(f.fileno(), _SIZE)
        self.numbers = Numbers()
        self._now = ctypes.c_uint64.from_buffer(self._map, 64 * card)
        self._ring = (ctypes.c_uint64 * _RING).from_buffer(self._map, 64 * CARDS)
        self._box, self._scribe = box, card == 0
        self._steps, self._chat = 0, 0
        self._rounds: int | None = None  # that the cards have begun; None: before the end of the start nobody counts

    def step(self, output: SchedulerOutput) -> None:
        """Before anything of a step is launched and before the pool is asked for."""
        if (chat := self.numbers.step(output)) is not None:
            self._steps, self._chat = self._steps + 1, chat
            self._now.value = self._steps << 32 | chat

    def count(self) -> None:
        """At the end of the start: every round so far has ended, and the next one has the number behind the last."""
        if self._scribe:
            self._rounds = max(self._number(line) for line in range(_RING))

    def round(self) -> None:
        """Right before a round is launched: it is of the chat of the last ``step``."""
        if self._rounds is not None:
            self._rounds += 1
            self._ring[(self._rounds - 1) % _RING] = self._rounds << 32 | self._chat

    def check(self) -> None:
        """Behind a round: the cards count as we do. One more round may be under way."""
        if self._rounds is not None and self._number(self._rounds % _RING) == self._rounds + 1:
            raise RuntimeError(f"the cards have begun more rounds than the {self._rounds} that this worker knows of")
        if self._rounds is not None and self._rounds > 1 and self._number((self._rounds - 2) % _RING) != self._rounds - 1:
            raise RuntimeError(f"round {self._rounds - 1} never came to the cards")

    def _number(self, line: int) -> int:
        at = _SEEN_AT + line * _LINE + _NUMBER_AT
        return int(self._box[at : at + 4].view(torch.uint32)[0])
