# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_MISS=ask: the processor computes a round's missing experts where they lie; those of a prompt come over PCIe too.

One pool of places for the experts of all layers. Three parts work on it: the rounds of one to six rows (round.py), the steps of a
prompt or a turn (prompt.py), and whoever moves experts between the steps. Who has it when says lease.py. Here they are put together,
and every step goes to the part that computes it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .layout import EXPERTS, LAYERS
from .lease import Lease, Unread
from .prompt import Loan, PromptLayer, Prompts
from .ram import Ram
from .round import ROWS, PooledLayer, Round
from .store import Store

if TYPE_CHECKING:
    from vllm.model_executor.kernels.v41choose6_bind import Live
    from vllm.models.deepseek_v41.sweep_run import Run
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from .audit import Audit
    from .chats import Chats
    from .sweep import Sweep


class Still:
    """Nobody moves experts between the steps: what a prompt left on the cards stays there until the next one."""

    spare = 0

    def __init__(self, loan: Loan) -> None:
        self._loan = loan

    def begin(self) -> None:
        return None

    def borrow(self) -> Loan:
        return self._loan

    def quiet(self) -> None:
        return None

    def give_back(self, place: NDArray[np.int32], places: int, score: NDArray[np.float64]) -> None:
        self._loan = Loan(place.copy(), self._loan.absent, score.copy(), places)

    def close(self) -> None:
        return None


class AskedLayer:
    """The object at a layer's hook (gguf_moe.exl3_moe). ``sweep``: VLLM_V41_RAM_SWEEP."""

    def __init__(self, turns: PooledLayer, prompt: PromptLayer, sweep: Sweep | None = None) -> None:
        self.turns, self.prompt, self.sweep = turns, prompt, sweep

    def begin(self, x: Tensor, ids: Tensor, weights: Tensor, live: Live | None) -> None:
        """In a round, as soon as the routes are known: the processor starts, and the card has something else to compute before ``forward``."""
        self.turns.begin(x, ids, weights, live)

    def forward(self, x: Tensor, ids: Tensor, weights: Tensor) -> Tensor:
        if self.sweep is not None and self.sweep.open:
            return self.sweep.forward(self.prompt.layer, x, ids, weights)
        # By the step and not by the rows: near a prompt's end a layer runs as few as a round.
        return (self.prompt if self.prompt.prompts.open else self.turns).forward(x, ids, weights)


def told(output: SchedulerOutput) -> tuple[set[str], dict[str, int], Mapping[str, int]]:
    """What the scheduler says of a step, for lease.Unread: requests that are gone, tokens that a new one's prompt still has, tokens of this step."""
    gone = output.finished_req_ids | (output.preempted_req_ids or set())
    new = {}
    for r in output.scheduled_new_reqs:
        assert r.prefill_token_ids is not None, "the second model runner's requests bring their tokens"
        new[r.req_id] = len(r.prefill_token_ids) - r.num_computed_tokens  # a list or an array
    return gone, new, output.num_scheduled_tokens


class Asking(Ram):
    """``fill``: the end of the start, when the first prompts are read and the pool takes what the card has left (shared.grow). ``let_go``: the model
    forgets the tensors of its last forward that it would keep until the next; they may lie in memory that a prompt was lent. ``wide``: whoever
    runs the steps of several chunks."""

    def __init__(
        self,
        records: Store,
        rounds: Round,
        prompts: Prompts,
        lease: Lease,
        fill: Callable[[GPUModelRunner], None],
        let_go: Callable[[], None],
        chats: Chats | None = None,
        wide: Run | None = None,
        audit: Audit | None = None,
    ) -> None:
        self.records, self.rounds, self.prompts, self.lease, self.fill, self.let_go, self.chats = records, rounds, prompts, lease, fill, let_go, chats
        self.wide, self.audit = wide, audit
        self.unread = Unread(ROWS)
        self._launched = False  # this step's round, before the step began

    def captured(self, runner: GPUModelRunner) -> None:
        self.records.registered.result()  # until then copies are right, but slow; its page tables count as the card's memory
        if self.wide is not None:
            self.wide.open()
        self.fill(runner)
        if self.chats is not None:
            torch.cuda.synchronize()
            self.chats.count()

    def mapped(self) -> dict[str, int]:
        return self.lease.stock.shares()

    def begins(self, output: SchedulerOutput, ran: bool = False) -> None:
        unread = self.unread.step(*told(output))
        self._launched = ran
        if self.chats is not None:
            self.chats.step(output)
        if not ran:
            self.let_go()
            self.lease.begin(unread)
            if self.audit is not None and not self.lease.leased:
                self.audit.begin()

    def begins_ahead(self) -> None:
        if self.lease.leased:
            raise RuntimeError("a round ahead of its step, while a prompt has the pool")
        self._launched = False
        self.lease.begin(False)

    @contextmanager
    def step(self, rows: int) -> Iterator[None]:
        if rows <= ROWS:
            if self.chats is not None and not self._launched:
                self.chats.round()
            yield
            return
        with self.prompts.step(rows) if self.wide is None or self.wide.bound is None else self.wide.step(rows):
            yield

    def landed(self) -> None:
        self.rounds.check()
        if self.chats is not None:
            self.chats.check()

    def ends(self) -> None:
        self.lease.mover.close()  # its last copies have landed when this returns
        self.records.give_back()
