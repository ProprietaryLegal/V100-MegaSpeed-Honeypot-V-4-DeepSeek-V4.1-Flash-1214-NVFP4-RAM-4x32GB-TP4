# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_CLOCK=<folder>: where the time of a prompt step goes, layer by layer. For measuring, not for serving.

The round clock (v1/v41_round_clock.py) knows when a step is launched and when its token is read; what a prompt's 40 layers do in between lies in one
stretch. Here a mark goes onto the card's stream behind every call that the experts of a prompt make (card_side, turn_side, sweep_card). Nobody waits for
one: a step is written when a later step opens and the card is through with it, so the last step of a server is missing.

One line for every step and kind of call in ``<folder>/prompt-clock-tpN.csv``: step, rows, call, how often, and three sums in ms over the step's layers:
``card``: on the card's stream, from the mark before to this one, so what the card waited for or computed there; ``begin`` holds everything between two
layers' experts: attention, norms, the router. ``inside``: the host in the call. ``before``: the host between the call before and this one.
tools/four/prompt_clock.py reads it.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import torch

HEAD = "step,rows,call,times,card_ms,inside_ms,before_ms"


class Event(Protocol):
    """Of the card's stream."""

    def record(self) -> None: ...

    def query(self) -> bool: ...

    def elapsed_time(self, end_event: Any) -> float: ...  # ms


@dataclass(frozen=True, slots=True)
class Mark:
    call: str
    begun: float  # the host's seconds
    ended: float
    event: Event


@dataclass(slots=True)
class Step:
    number: int
    rows: int
    marks: list[Mark] = field(default_factory=list)


@dataclass(slots=True)
class Sums:
    times: int = 0
    card: float = 0.0
    inside: float = 0.0
    before: float = 0.0


def summed(marks: Iterable[Mark]) -> dict[str, Sums]:
    """Of one step. Its first mark is where its time begins."""
    out: dict[str, Sums] = {}
    last: Mark | None = None
    for mark in marks:
        s = out.setdefault(mark.call, Sums())
        s.times += 1
        if last is not None:
            s.card += last.event.elapsed_time(mark.event)
            s.inside += (mark.ended - mark.begun) * 1e3
            s.before += (mark.begun - last.ended) * 1e3
        last = mark
    return out


def _event() -> Event:
    return torch.cuda.Event(enable_timing=True)


class PromptClock:
    """One a worker."""

    def __init__(self, path: Path, event: Callable[[], Event] = _event, now: Callable[[], float] = time.perf_counter) -> None:
        self.path, self.event, self.now = path, event, now
        self.steps: deque[Step] = deque()  # the last one is under way, or the card is not through with it
        self.number = 0
        path.write_text(HEAD + "\n")

    def around(self, part: object, calls: dict[str, str]) -> None:
        """From now on every one of ``calls`` of ``part``, a method's name and the word for it, leaves a mark behind it."""
        for name, word in calls.items():
            setattr(part, name, self._marked(getattr(part, name), word))

    def opens(self, part: object) -> None:
        """``part.open(rows, ...)`` begins a step."""
        call = part.open  # type: ignore[attr-defined]

        def open_(rows: int, *rest: Any) -> Any:
            self._write()
            self.number += 1
            self.steps.append(Step(self.number, rows))
            return call(rows, *rest)

        part.open = self._marked(open_, "open")  # type: ignore[attr-defined]

    def widens(self, part: object) -> None:
        """``part.open(rows, ...)`` opens a step of several chunks through the one that ``opens`` knows: the step's rows are these."""
        call = part.open  # type: ignore[attr-defined]

        def open_(rows: int, *rest: Any) -> Any:
            out = call(rows, *rest)
            self.steps[-1].rows = rows
            return out

        part.open = open_  # type: ignore[attr-defined]

    def _marked(self, call: Callable[..., Any], word: str) -> Callable[..., Any]:
        def marked(*args: Any, **kw: Any) -> Any:
            begun = self.now()
            out = call(*args, **kw)
            ended, event = self.now(), self.event()
            event.record()
            self.steps[-1].marks.append(Mark(word, begun, ended, event))
            return out

        return marked

    def _write(self) -> None:
        lines = []
        while self.steps and self.steps[0].marks[-1].event.query():
            step = self.steps.popleft()
            for call, s in summed(step.marks).items():
                lines.append(f"{step.number},{step.rows},{call},{s.times},{s.card:.3f},{s.inside:.3f},{s.before:.3f}\n")
        with self.path.open("a") as out:
            out.writelines(lines)


def clocked(folder: str, card: int, side: object, processor: object | None, wide: object | None) -> PromptClock | None:
    """``folder``: VLLM_V41_ROUND_CLOCK, empty: no clock and nothing changed. ``side``: card_side.CardSide, ``processor``: turn_side.TurnSide,
    ``wide``: sweep_card.WideSide, whose steps of one chunk go through ``side``."""
    if not folder:
        return None
    clock = PromptClock(Path(folder) / f"prompt-clock-tp{card}.csv")
    clock.around(side, {n: n for n in ("begin", "compute", "routes", "send", "land", "finish", "close")})
    clock.opens(side)
    if processor is not None:
        clock.around(processor, {"begin": "rows", "ask": "ask", "add": "add"})
    if wide is not None:
        clock.widens(wide)
        clock.around(wide, {"begin": "wide begin", "routes": "wide routes", "compute": "wide compute", "add": "wide add", "rounded": "wide rounded", "bring": "wide bring", "landed": "wide landed"})
    return clock
