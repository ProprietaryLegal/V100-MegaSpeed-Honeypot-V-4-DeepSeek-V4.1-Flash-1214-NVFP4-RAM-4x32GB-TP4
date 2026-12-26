# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_TRACE=<folder>: for a search only. How the first card's memory came to be what it is at the end of the start.

From the first weight on PyTorch notes every block it gives out and takes back, with the Python lines that asked; a thread looks every few
milliseconds at what the card holds beyond PyTorch and notes whose lines ran when it grew. At the end of the start both go into <folder>/trace.pkl,
beside the names of the tensors that are still there (account.py). Nothing here changes what the server computes.

Beside it, until the server ends, <folder>/links.txt: every call that a step makes of NCCL, or of what stands in its place (VLLM_V41_BOARD), and of the
rows exchange, a line each: when, whose, which, how many bytes this card gives, and whether a graph was being recorded (such a call then runs in every
replay). NCCL holds some 310 MiB of every card; the list says for what.
"""

from __future__ import annotations

import functools
import gzip
import inspect
import os
import pickle
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch

from . import account

KNOB = "VLLM_V41_RAM_TRACE"
STEP = 0.004  # seconds between two looks
LEAST = 1 << 18  # bytes: less is not noted
_running: Trace | None = None


def _lines(frame: Any, most: int = 14) -> tuple[str, ...]:
    said = []
    while frame is not None and len(said) < most:
        said.append(f"{frame.f_code.co_filename.rsplit('/site-packages/', 1)[-1]}:{frame.f_lineno} {frame.f_code.co_name}")
        frame = frame.f_back
    return tuple(said)


class Calls:
    """What the cards of a board send each other by these classes. The calls' own lines end in memory; a thread writes them down every two seconds."""

    EVERY = 2.0  # seconds between two writings
    # The place of what this card gives among the arguments, behind self.
    ASKED = {"all_gather": 2, "reduce_scatter": 2, "all_gatherv": 2, "reduce_scatterv": 2, "all_reduce": 1, "send": 1, "recv": 1, "broadcast": 1, "scatter": 1, "gather": 1}

    def __init__(self, file: Path, links: Iterable[type]) -> None:
        self.file, self.lines = file, deque[str]()
        for link in links:
            for name in self.ASKED:
                if hasattr(link, name):
                    setattr(link, name, self._heard(f"{link.__name__}.{name}", getattr(link, name), self.ASKED[name]))
        threading.Thread(target=self._write, name="v41-ram-links", daemon=True).start()

    def _heard(self, name: str, call: Any, place: int) -> Any:
        words_of = inspect.signature(call)
        given = tuple(words_of.parameters)[place]

        @functools.wraps(call)
        def heard(me: Any, *args: Any, **words: Any) -> Any:
            mine = words_of.bind(me, *args, **words).arguments[given]
            self.lines.append(f"{time.time():.6f} {name} {mine.numel() * mine.element_size()} {int(torch.cuda.is_current_stream_capturing())}\n")
            return call(me, *args, **words)

        return heard

    def _write(self) -> None:
        while True:
            time.sleep(self.EVERY)
            if self.lines:
                with self.file.open("a") as out:
                    while self.lines:
                        out.write(self.lines.popleft())


class Trace:
    def __init__(self, folder: Path, device: torch.device) -> None:
        self.folder, self.device = folder, device
        self.main = threading.main_thread().ident
        self.outside: list[tuple[float, int, tuple[str, ...]]] = []  # when, bytes beyond PyTorch from then on, who ran
        self.over = threading.Event()
        self.eyes = threading.Thread(target=self._look, name="v41-ram-trace", daemon=True)
        torch.cuda.memory._record_memory_history("all", context="all", stacks="python")
        self.eyes.start()

    def _beyond(self) -> int:
        """Read twice the same: PyTorch did not ask the driver for anything in between."""
        while True:
            before = torch.cuda.memory_reserved(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            if torch.cuda.memory_reserved(self.device) == before:
                return total - free - before

    def _look(self) -> None:
        torch.cuda.set_device(self.device)
        last = -LEAST
        while not self.over.wait(STEP):
            now = self._beyond()
            if abs(now - last) >= LEAST:
                self.outside.append((time.time(), now, _lines(sys._current_frames().get(self.main))))
                last = now

    def end(self, runner: Any) -> None:
        self.over.set()
        self.eyes.join()
        torch.cuda.synchronize(self.device)
        snapshot = torch.cuda.memory._snapshot(self.device)
        torch.cuda.memory._record_memory_history(None)
        free, total = torch.cuda.mem_get_info(self.device)
        said = {
            "segments": snapshot["segments"], "events": snapshot["device_traces"][self.device.index], "outside": self.outside,
            "named": account.placed(account.roots_of(runner), self.device), "used": total - free,
            "reserved": torch.cuda.memory_reserved(self.device), "allocated": torch.cuda.memory_allocated(self.device),
        }  # fmt: skip
        with gzip.open(self.folder / "trace.pkl", "wb", compresslevel=3) as out:
            pickle.dump(said, out)


def begin(rank: int) -> None:
    """The first thing of loading."""
    global _running
    if not (text := os.environ.get(KNOB, "")) or rank:
        return
    folder = Path(text)
    if not folder.is_absolute() or not folder.is_dir() or _running is not None:
        raise ValueError(f"{KNOB} needs an absolute folder that exists, once a start; got {text!r}")
    from vllm.distributed.parallel_state import get_tp_group

    cards = get_tp_group().device_communicator
    Calls(folder / "links.txt", [type(link) for link in (cards.pynccl_comm, cards.rows_exchange) if link is not None])
    _running = Trace(folder, torch.device("cuda", torch.cuda.current_device()))


def end(runner: Any) -> None:
    """The last thing of the start."""
    global _running
    if _running is not None:
        _running.end(runner)
        _running = None
