# SPDX-License-Identifier: Apache-2.0
"""What the model runner tells whoever computes the experts that lie in host memory: the moments of its life at which they have something to do."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_tp_group

from . import account, trace

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from .store import Store

logger = logging.getLogger(__name__)


class Ram(ABC):
    """One a worker, as attribute ``v41_ram`` of the model."""

    def captured(self, runner: GPUModelRunner) -> None:
        """The graphs are captured, and the runner can take a step; what the card still has is not yet measured against its limit. The last
        memory is taken here."""
        return None

    def warmed(self, runner: GPUModelRunner) -> None:
        """The card's memory is settled; the first request may come."""
        if get_tp_group().rank_in_group == 0:
            said = account.tell(account.roots_of(runner), runner.device, self.mapped())
            logger.info("the first card's memory at the end of the start:\n%s", "\n".join(said))
            logger.info("PyTorch's segments with room in them:\n%s", "\n".join(account.holes(torch.cuda.memory_snapshot(), account.MIB)))
        trace.end(runner)

    def mapped(self) -> dict[str, int]:
        """Bytes of the card that it holds outside PyTorch, by name."""
        return {}

    def begins(self, output: SchedulerOutput, ran: bool = False) -> None:
        """The first thing of every step of the model, those of the start included: nothing of it is launched yet, and no chat has its memory.
        ``ran``: the step is a round that ran ahead (VLLM_V41_ROUND_AHEAD), so ``begins_ahead`` was called for it already."""
        return None

    def begins_ahead(self) -> None:
        """The only writing chat's next round is launched before its step; no prompt is under way. Then the step begins with ``ran``, or another
        step comes and begins as ever."""
        return None

    @abstractmethod
    def step(self, rows: int) -> AbstractContextManager[None]:
        """Around the target's forward of ``rows`` rows, a graph's replay or an eager one. Leaving it, the launches are out and nothing more."""

    @abstractmethod
    def landed(self) -> None:
        """The step's tokens are on the host and have not left the worker: the last moment at which a failed wait may still stop them."""

    def ends(self) -> None:
        """The worker's end: the card is through with everything, and nothing of the model is launched any more."""
        return None


class Fetching(Ram):
    """VLLM_V41_RAM_MISS=fetch: every layer brings what it misses itself (fetch.py)."""

    def __init__(self, store: Store | None) -> None:
        self.store = store  # None: the records come from the pack

    def captured(self, runner: GPUModelRunner) -> None:
        if self.store is not None:
            self.store.registered.result()  # until then copies are right, but slow; its page tables count as the card's memory

    def step(self, rows: int) -> AbstractContextManager[None]:
        return nullcontext()

    def landed(self) -> None:
        return None

    def ends(self) -> None:
        if self.store is not None:
            self.store.give_back()
