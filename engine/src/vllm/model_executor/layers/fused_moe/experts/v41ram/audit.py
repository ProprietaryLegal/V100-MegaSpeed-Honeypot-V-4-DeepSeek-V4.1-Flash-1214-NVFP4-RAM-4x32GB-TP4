# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_AUDIT=<file>: for tests. Every expert that the card's own table names is compared with its record in RAM, byte for byte.

The pool's places change hands all the time: the keeper's copies come beside the rounds, a prompt borrows the last places, chats take pages from the
end and give them back. If a place held another expert than the table says, nothing would report it: the answers would be a little worse. So a test
asks. Whoever writes a new word into the file has every worker do this at the beginning of its next step that no round ran ahead of, once for each
word. A worker's answer is the file <file>.<card>: the word, how many experts were compared, how many places hold something else, the first of them.
"""

from __future__ import annotations

import logging
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Found:
    compared: int
    wrong: tuple[tuple[int, int, int], ...]  # layer, expert, place: what lies there is not this expert's record


def compare(table: NDArray[np.int32], absent: int, places: Tensor, records: NDArray[np.uint8]) -> Found:
    """``table``: [40, 384], as the kernels read it. ``places``: uint8 [n, RECORD], the pool. ``records``: uint8 [40, 384, RECORD], in RAM."""
    held = np.argwhere(table != absent)
    if len(np.unique(table[table != absent])) != len(held):
        raise RuntimeError("the card's table names one place for two experts")
    beside = torch.empty(records.shape[2] // 8, dtype=torch.int64, device=places.device)
    wrong = []
    for layer, expert in held.tolist():
        place = int(table[layer, expert])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # torch knows no tensor that cannot be written; nobody writes this one
            beside.copy_(torch.from_numpy(records[layer, expert].view(np.int64)))
        if not torch.equal(places[place].view(torch.int64), beside):
            wrong.append((layer, expert, place))
    return Found(len(held), tuple(wrong))


class Audit:
    """One worker's. ``look``: compares the card as it is now; nothing may be under way that its table names."""

    def __init__(self, file: Path, card: int, look: Callable[[], Found]) -> None:
        self.file, self.card, self.look = file, card, look
        self._answered = self._asked()  # what an earlier server was asked is not asked of this one

    def _asked(self) -> str:
        try:
            return self.file.read_text().strip()
        except FileNotFoundError:
            return ""

    def begin(self) -> None:
        """A step begins, and no prompt has the pool."""
        word = self._asked()
        if not word or word == self._answered:
            return
        found = self.look()
        answer = self.file.with_name(f"{self.file.name}.{self.card}")
        new = answer.with_name(answer.name + ".new")
        new.write_text(f"{word} {found.compared} {len(found.wrong)} {list(found.wrong[:8])}\n")
        os.replace(new, answer)
        self._answered = word
        logger.warning("VLLM_V41_RAM_AUDIT, card %d: %d experts compared with their records, %d places hold something else %s", self.card, found.compared, len(found.wrong), list(found.wrong[:8]))
