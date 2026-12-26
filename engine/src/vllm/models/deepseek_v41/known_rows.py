# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_KNOWN=<N>: the last N rows of a prompt, or fewer, are read six at a time, by the graph that is recorded for a round.

A prompt step launches forty layers call by call, 5 to 6 ms of the host a layer however few its rows: MEASURED on the quiet host
0.40 s for 19 rows and 0.48 s for 70. A round's graph is one launch. A slot has one for every number of rows from one to six, a prompt's step
of so few takes it as a round does, and its rows are never dropped as doubtful guesses are (live_rows.py). The graph reads from the card
whether its rows are a prompt's (cache.py), and the commit counts them by that.

With VLLM_V41_RAM_ROUND_GRAPHS=1 only six rows have a graph, and few prompts are a multiple of six. So of one chunk only the first rows count,
as in a round whose last guesses were refused: 19 rows are read as 6 (one counts), 6, 6, 6. The five others are read again by the next chunk, at
the same places, and that one starts where the commit says the text ends. It costs no step: 19 rows are four steps either way. The scheduler
decides (``counts``) and says so in the step (SchedulerOutput.v41_counts); the worker commits by it.

For whoever keeps the chat these steps are one read. The window's pages behind its first row stay with the request until the last step has
been scheduled, and the store's entry names that first row (RingTrack.begins), so a kept place is as good as one that a single step has read.
"""

from __future__ import annotations

from typing import Final

from vllm import envs

from .last_rows import REACH, RING

KNOB: Final = "VLLM_V41_RAM_KNOWN"
ROWS: Final = 6
MOST: Final = RING - REACH  # so far before the prompt's end every window row that a chunk looks for is good, whatever VLLM_V41_LAST_ROWS says


def parse(text: str) -> int:
    """0: off."""
    if not (text.isascii() and text.isdigit()) or not (int(text) == 0 or ROWS < int(text) <= MOST):
        raise ValueError(f"{KNOB} takes 0 or a number of rows from {ROWS + 1} to {MOST}, got {text!r}")
    return int(text)


def most() -> int:
    return parse(envs.VLLM_V41_RAM_KNOWN)


def chunk(left: int, offered: int, most: int) -> int:
    """The rows of this step for a request with ``left`` tokens to run, of the ``offered`` ones. One is left to a request that writes."""
    return min(offered, ROWS) if 1 < left <= most else offered


def goes_on(start: int, rows: int, left: int, most: int) -> bool:
    """Whether a step of ``rows`` rows from ``start`` on is one of a known read that another step follows."""
    return start > 0 and rows == ROWS < left <= most


def counts(start: int, rows: int, left: int, most: int) -> int:
    """How many of a step's ``rows`` rows from ``start`` on count, ``left`` being the request's rows from there to its end: so many that a multiple
    of six is left. A text's first step (it has no graph) and a step that is not six known rows with more behind them count whole."""
    return (left % ROWS or ROWS) if goes_on(start, rows, left, most) else rows
