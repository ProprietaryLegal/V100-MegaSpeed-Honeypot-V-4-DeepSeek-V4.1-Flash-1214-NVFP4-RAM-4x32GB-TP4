# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_CLOCK=<folder>: when each part of a decode round happens, in every process and on the cards, without a profiler.

A profiler makes every launch of the host slower, so a trace cannot say whether the first board waits for the last board's drafter or for the
host. This writes one line a mark, ``process,mark,nanoseconds``, all on the host's monotonic clock, which its processes share. A card's marks
are events of its stream; their times are read once in EVERY rounds, between two moments that the host and the card both know (``Match``): the
two clocks run apart by 1 ms in 20 to 70 s (measured). The line ``wrote`` stands where a process stopped to write: the readers
(tools/exl3_8card/round_clock.py, for one stage tools/four/clock.py) leave those rounds out. For measuring, not for serving.

VLLM_V41_ROUND_CLOCK_LAPS=<rounds>: every other lap of so many rounds nothing is prepared ahead on one stage (``rests``), so that one server gives
the old round and the new one in turns. Every worker counts the same rounds. It writes after every two laps, so a short server says something too.
"""

from __future__ import annotations

import time
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Final, NamedTuple

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)
SWITCH: Final = "VLLM_V41_ROUND_CLOCK"
LAPS: Final = "VLLM_V41_ROUND_CLOCK_LAPS"
EVERY: Final = 256  # rounds between two writes
TRIES: Final = 8  # a wait for the card can come back late, behind another thread: the shortest of so many counts


class Host(StrEnum):
    """Moments of a process."""

    ANSWER = "answer"  # the engine has a round's answer
    TOKENS = "tokens"  # the engine has submitted a step with tokens
    ENTER = "enter"  # a worker begins a round's step
    BEGUN = "begun"  # the experts' memory knows of it, a round ahead of another step is dropped
    UPDATED = "updated"  # the worker's tables have the step: requests, lengths, new blocks
    INPUTS = "inputs"  # the graph's tokens, positions and lengths are launched, or were launched ahead
    ATTENTION = "attention"  # and the block table, the slots and what the model's state makes ready
    LAUNCH = "launch"  # it is about to launch the round's graph
    LAUNCHED = "launched"
    PICKED = "picked"  # for a round ahead: the chat goes on, and its graph is chosen
    STORED = "stored"  # the experts' memory has begun it
    READY = "ready"  # the chat's pages, its rings and the rows that count are ready for it
    AHEAD = "ahead"  # it has launched the next round's graph before that round's step (VLLM_V41_ROUND_AHEAD)
    READ = "read"  # the last board's first worker has read the round's answer
    WROTE = "wrote"


class Card(StrEnum):
    """Moments of a card's stream."""

    PREPARED = "prepared"  # the next round's inputs are ready, its tokens among them
    GRAPH = "graph"  # the stream has come to the round's graph
    CHOSEN = "chosen"  # the round's tokens are chosen
    SENT = "sent"  # the drafts have left for the first board
    DRAFTED = "drafted"  # one stage: the drafts are made


class Match(NamedTuple):
    """A moment on both clocks."""

    host: int  # ns
    event: torch.cuda.Event


class RoundClock:
    def __init__(self, file: Path, who: str, lap: int = 0) -> None:
        if lap < 0:
            raise ValueError(f"{LAPS}: a lap of {lap} rounds")
        self.file, self.who, self.lap = file, who, lap
        self._host: list[tuple[Host, int]] = []
        self._card: list[tuple[Card, torch.cuda.Event]] = []
        self._rounds = 0
        self._since: Match | None = None  # the last one; None: this process has set no mark on a card
        self._beside: torch.cuda.Stream | None = None  # a stream with nothing else on it
        file.touch(exist_ok=False)
        logger.info("%s active: %s writes %s", SWITCH, who, file)

    def host(self, mark: Host) -> None:
        self._host.append((mark, time.monotonic_ns()))

    def card(self, mark: Card) -> None:
        if self._since is None:
            self._since = self._match()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self._card.append((mark, event))

    def round(self) -> None:
        """Once a round, at a moment that is a mark of no other."""
        self._rounds += 1
        if self._rounds % (2 * self.lap or EVERY) == 0:
            self._write()

    def rests(self) -> bool:
        """Is this a lap without anything ahead? The first is not."""
        return self.lap > 0 and self._rounds // self.lap % 2 == 1

    def _match(self) -> Match:
        if self._beside is None:
            self._beside = torch.cuda.Stream()
        tries = []
        for _ in range(TRIES):
            event = torch.cuda.Event(enable_timing=True)
            before = time.monotonic_ns()
            event.record(self._beside)
            event.synchronize()
            took = time.monotonic_ns() - before
            tries.append((took, Match(before + took // 2, event)))
        return min(tries, key=lambda t: t[0])[1]

    def _write(self) -> None:
        times = [(str(mark), when) for mark, when in self._host]
        if self._card:
            for _, event in self._card:
                event.synchronize()
            assert self._since is not None
            since, now = self._since, self._match()
            pace = (now.host - since.host) / since.event.elapsed_time(now.event)  # the host's ns in a card's ms
            times += [(str(mark), now.host - round(event.elapsed_time(now.event) * pace)) for mark, event in self._card]
            self._since = now
        times.append((str(Host.WROTE), time.monotonic_ns()))
        with self.file.open("a") as out:
            out.writelines(f"{self.who},{mark},{when}\n" for mark, when in times)
        self._host.clear()
        self._card.clear()


@cache
def round_clock(who: str) -> RoundClock | None:
    """This process's clock; ``who`` is one word for the engine, stage and rank for a worker."""
    folder = envs.VLLM_V41_ROUND_CLOCK
    if not folder:
        return None
    if not Path(folder).is_absolute() or not Path(folder).is_dir():
        raise ValueError(f"{SWITCH}: {folder} is not the full path of a folder")
    return RoundClock(Path(folder) / f"round-clock-{who}.csv", who, envs.VLLM_V41_ROUND_CLOCK_LAPS)
