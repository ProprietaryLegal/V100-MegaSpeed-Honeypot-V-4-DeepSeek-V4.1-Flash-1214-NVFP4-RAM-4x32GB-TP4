# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROUND_AHEAD=1: a lone chat's next round runs as soon as its inputs are ready, without waiting for its step: on the first of two
boards, or on the only one.

With VLLM_V41_INPUTS_AHEAD the next round's inputs lie on the first board's card behind the last board's guesses. The step that launches the
round's graph has a longer way: the last board's worker reads the round's tokens, the engine takes them in and schedules, the first board's
workers unpack the step. The card waited 640 us of a 16.7 ms round for it (measured, 900 rounds). But a chat that writes alone gives that
step again and again, and its graph takes nothing from the step that the card does not have. So the empty step launches the graph too.

The step finds one of these:

- no round ahead: it runs its own, as without the switch;
- the round ahead is this step's: nothing is launched for its forward. All that surrounds a forward is done now, with this step's numbers: the
  announcement to the last board, the hand-off of what the graph gives, the notes about commit and rings;
- another step came (the chat ended, a grammar or another chat began, a prompt): the round is not used. Its tokens were the chat's own and
  its state was committed before it ran, so it leaves what refused guesses leave, rows that every later round writes before it reads them, and
  a forward that waits for its commit: ``step`` takes that note back.

One board has no empty step. There the worker launches the round between reading the tokens of the round before and handing them out
(``behind``): they are on the host a few hundred microseconds after the choice, while the drafter keeps the card busy for longer. So it knows
how long the chat is, which graph that takes, and whether the chat ends with a stop token or at its length: then nothing runs ahead. With the
experts in host memory (``v41_ram``) the round takes the table of places as late as an ordinary step does, and its step begins none.

VLLM_V41_RAM_ROUND_READY=1, one board: between those tokens and the launch the host had 540 us of work of its own, the launch takes 400 more, and the
drafter hides 1,050 (measured, 8,237 rounds). None of that work asks what the tokens are, so it is done while the card still chooses them
(``before``), and behind the tokens only the launch is left. Not sooner than that: the round's table of places is fixed there, and what the keeper
brings later waits for the round after. All four workers ready the same rounds, for that rests on the chat's length and the steps alone.

  nothing   --the round's layers are through, whatever its tokens will be-->  ready  (``before``)
  ready     --the tokens are there, the chat goes on-->  running;  --it has ended-->  nothing: the next step begins as ever  (``behind``)
  nothing   --a lone chat's round has given its tokens, the chat goes on-->  running  (``behind``; on two boards ``launch``)
  running   --the step is this round's-->  nothing: its output and its pool are the step's (``take``)
  running   --any other step: an end, a prompt, another chat, a grammar, a step without rows-->  nothing: its note is taken back (``step``)

``RoundAhead`` alone holds a running round. A stop string, a cancelled request and a new prompt are the engine's to know: they come as another step.

Its rows in the window's rings lie where the chat's oldest rows lay. Whether a round ran ahead is that board's own affair, so the scheduler
and every board count it behind every round (``v41_multi_seq.RingTrack``, ``rounds_ahead``).
"""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import torch

from vllm import envs
from vllm.logger import init_logger
from vllm.v1.core.sched.v41_multi_seq import snapshot_hit_requested
from vllm.v1.v41_round_clock import Card, Host
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState
from vllm.v1.worker.gpu.v41_inputs_ahead import ROWS, SAY_EVERY, InputsAhead, is_round

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.v41_early6 import Rounds

logger = init_logger(__name__)
SWITCH: Final = "VLLM_V41_ROUND_AHEAD"
READY: Final = "VLLM_V41_RAM_ROUND_READY"
LAP: Final = 64  # rounds, with READY=laps: so many are readied before their tokens, then as many behind them


@dataclass(frozen=True)
class Begun:
    """A round whose graph is launched before its step."""

    request: str
    desc: BatchExecutionDescriptor  # the graph, as chosen for the chat's length
    output: Any  # what it gives
    pending: list[torch.Tensor]  # the notes its forward leaves until its commit
    numbers: Rounds | None  # VLLM_V41_PP_EARLY6: it has counted itself as one of the board's rounds


def require(runner: GPUModelRunner, stages: int) -> None:
    config = runner.vllm_config
    wrong = {
        f"one board or two, not {stages}": stages not in (1, 2),
        "VLLM_V41_INPUTS_AHEAD": envs.VLLM_V41_INPUTS_AHEAD == "0",
        "VLLM_V41_MULTI_SEQ=1": runner.v41_multi_seq is None,
        "VLLM_V41_SNAPSHOT_HIT=1 (its rows lie where a chat's oldest window rows lay)": not snapshot_hit_requested(),
        "VLLM_V41_PP_LEAN_HANDOFF=1": stages == 2 and os.environ.get("VLLM_V41_PP_LEAN_HANDOFF") != "1",
        "VLLM_V41_GRAPH_OUTPUT=1 (a round's output is the graph's own)": stages == 2 and not envs.VLLM_V41_GRAPH_OUTPUT,
        f"blocks for {ROWS} rows ahead, not {config.num_lookahead_tokens}": config.num_lookahead_tokens < ROWS,
        "no VLLM_V41_TWICE": bool(envs.VLLM_V41_TWICE),
        f"one board for {READY}": envs.VLLM_V41_RAM_ROUND_READY != "0" and stages != 1,
    }
    if missing := [what for what, is_wrong in wrong.items() if is_wrong]:
        raise ValueError(f"{SWITCH}=1 needs {'; '.join(missing)}")


@dataclass(frozen=True)
class End:
    """Where a chat ends, as far as its worker can see it (v1/core/sched/utils.py, check_stop). To be wrong costs a round, never a word."""

    stops: frozenset[int]
    fewest: int  # tokens of the answer before which no stop token counts
    most: int  # tokens of the whole chat

    @classmethod
    def of(cls, params: SamplingParams, prompt: int, longest: int) -> End:
        stops = {*(params.stop_token_ids or ()), *(() if params.eos_token_id is None else (params.eos_token_id,))}
        return cls(frozenset(stops), prompt + params.min_tokens, longest if params.max_tokens is None else min(longest, prompt + params.max_tokens))

    def reached(self, tokens: list[int], length: int) -> bool:
        """A round has given ``tokens``, with which the chat has ``length``."""
        first = length - len(tokens) + 1
        return length >= self.most or any(token in self.stops and at >= self.fewest for at, token in enumerate(tokens, first))


class RoundAhead:
    """One a worker of the first or only board."""

    def __init__(self, runner: GPUModelRunner, inputs: InputsAhead) -> None:
        self.runner, self.inputs = runner, inputs
        self.begun: Begun | None = None
        self.ends: dict[str, End] = {}  # of the chats the worker has
        self.launched = self.taken = self.dropped = 0
        self.ready: BatchExecutionDescriptor | None = None  # the next round's graph, when all but its launch is done
        self.through = None if envs.VLLM_V41_RAM_ROUND_READY == "0" else torch.cuda.Event()  # the card is through with the running round's layers
        logger.info("%s=1 active: a lone chat's next round is launched behind its inputs; %s=%s", SWITCH, READY, envs.VLLM_V41_RAM_ROUND_READY)

    def ran(self) -> None:
        """A round's graph is launched, by its step or before it, and nothing behind it."""
        if self.through is not None:
            self.through.record()

    def before(self) -> None:
        """One board: the step has launched everything, and the host is about to wait for its tokens."""
        if self.through is None or self.inputs.ahead is None or (envs.VLLM_V41_RAM_ROUND_READY == "laps" and self.taken // LAP % 2):
            return
        self.through.synchronize()
        self.ready = self._prepare(None)

    def behind(self, output: ModelRunnerOutput) -> None:
        """One board: the step's tokens are on the host and have not left the worker, and its guesses and the next round's inputs are launched."""
        ahead = self.inputs.ahead
        if ahead is None:
            return
        (request,), (tokens,) = output.req_ids, output.sampled_token_ids
        if request != ahead.round.request or not tokens:
            raise RuntimeError(f"{SWITCH}: {len(tokens)} tokens of {request} behind a round of {ahead.round.request}")
        length = int(ahead.inputs.batch.num_computed_tokens_np[0]) + len(tokens) + 1
        ready, self.ready = self.ready, None
        if self.ends[request].reached(tokens, length):
            return
        if ready is None:
            self.launch(len(tokens))
        else:
            self._go(ready)

    def launch(self, kept: int | None = None) -> None:
        """Behind ``InputsAhead.launch``: the slot is the round's, and what the round before left is committed. ``kept``: the tokens that round has
        given; None: nobody on this host knows yet."""
        desc = self._prepare(kept)
        if desc is not None:
            self._go(desc)

    def _prepare(self, kept: int | None) -> BatchExecutionDescriptor | None:
        """All that the next round needs but its launch. Returns its graph; None: it does not run ahead, or only its tokens say which graph it is."""
        ahead = self.inputs.ahead
        if self.begun is not None:
            raise RuntimeError(f"{SWITCH}: a round is launched already")
        if ahead is None or ahead.round.schedule.v41_concurrent:
            return None
        runner, graphs = self.runner, self.runner.cudagraph_manager
        assert graphs is not None
        # The host's count is still that of the round before, which gives the chat one to six tokens.
        before = int(ahead.inputs.batch.num_computed_tokens_np[0])
        fewest, most = (before + 1 + ROWS, before + 2 * ROWS) if kept is None else (before + kept + ROWS,) * 2
        if most > runner.max_model_len:
            return None
        desc, longer = (
            graphs.select_attention_graph(ahead.round.desc, torch.tensor([end], dtype=torch.int32)) for end in (fewest, most)
        )
        if desc != longer:
            return None  # the chat's length decides which graph it is, and only the step knows it
        clock = runner.round_clock
        if clock is not None:
            clock.host(Host.PICKED)
        state = runner.model_state
        assert isinstance(state, DeepseekV41ModelState)
        ram = runner.v41_ram
        if ram is not None:
            ram.begins_ahead()
        if clock is not None:
            clock.host(Host.STORED)
        state.before_round_ahead(most)
        if runner._live_rows is not None:
            runner._live_rows.expect(True)
        if clock is not None:
            clock.host(Host.READY)
        return desc

    def _go(self, desc: BatchExecutionDescriptor) -> None:
        ahead, runner = self.inputs.ahead, self.runner
        graphs, clock, ram, model = runner.cudagraph_manager, runner.round_clock, runner.v41_ram, runner.get_model().model
        assert ahead is not None and graphs is not None
        numbers = None if model.leaves6 is None else model.leaves6.rounds
        if numbers is not None:
            numbers.ahead()
        if clock is not None:
            clock.card(Card.GRAPH)
        with nullcontext() if ram is None else ram.step(ROWS):
            output = graphs.run_fullgraph(desc)
        if clock is not None:
            clock.host(Host.AHEAD)
        self.launched += 1
        self.begun = Begun(ahead.round.request, desc, output, model.uncommitted(), numbers)

    def step(self, schedule: SchedulerOutput) -> None:
        """The worker has a step, and nothing of it is announced or on the card yet: the round ahead is its own, or is dropped."""
        if self.runner.pp_handler is None:
            self._ends(schedule)
        begun = self.begun
        if begun is None or (is_round(schedule) == begun.request and not schedule.scheduled_new_reqs):
            return
        self.begun = None
        torch._foreach_zero_(begun.pending)
        if begun.numbers is not None:
            begun.numbers.dropped()
        self.dropped += 1

    def _ends(self, schedule: SchedulerOutput) -> None:
        """One board: where each chat ends that the worker has from now on."""
        for request in schedule.finished_req_ids | (schedule.preempted_req_ids or set()):
            self.ends.pop(request, None)
        for new in schedule.scheduled_new_reqs:
            if new.sampling_params is not None and new.prompt_token_ids is not None:
                self.ends[new.req_id] = End.of(new.sampling_params, len(new.prompt_token_ids), self.runner.max_model_len)

    def take(self, desc: BatchExecutionDescriptor, inputs_taken: bool) -> Begun | None:
        """In place of the graph's replay. ``desc``: the graph the step has chosen."""
        begun, self.begun = self.begun, None
        if begun is None:
            return None
        if desc != begun.desc or not inputs_taken:
            raise RuntimeError(f"{SWITCH}: the step asks for {desc} (its inputs taken: {inputs_taken}), {begun.desc} ran ahead")
        self.taken += 1
        if self.taken == 1 or self.taken % SAY_EVERY == 0:
            logger.info("%s: %d rounds ran ahead of their step, %d were dropped", SWITCH, self.taken, self.dropped)
        return begun
