# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INPUTS_AHEAD: the next decode round is prepared while the last board still drafts, by a stage that is not the last or by the only one.

A chat that writes alone gives the first board the same step again and again: six rows of one request. What the graph of that step reads
(token ids, positions, lengths, block table, slot mapping) comes from the round's result on the card and from host numbers that are the same
in every round. The launches for it took the host longer than the last board's drafter runs, so both boards stood still between two rounds.

After the round's empty step the first board has nothing to do. It then takes the round's result out of the handler's ring, as the next step
would do first, and launches the whole preparation behind it. The next step finds one of these:

- nothing prepared: it does everything itself, as without the switch;
- prepared, and it is the round expected: it takes the inputs and replays its graph. New blocks for the request came with it: their two
  launches are made again, behind the write of the blocks;
- prepared, and it is another step (the chat ended, another chat's turn, a prompt): only the ring has been turned. Its own preparation
  writes the same buffers, behind the one that is not used.

One stage has no ring and no empty step. What the next round reads is in the card's tables as soon as the round's own guesses are launched, so the
preparation goes out behind them, before the host waits for the round's tokens (``GPUModelRunner.sample_tokens``). Nothing has run since the round
itself, so only what moves on is launched: positions, length, token ids and slots, one launch instead of eight and more (``following``).

The preparation changes nothing but those buffers, so a round takes the same bytes either way. ``check`` prepares every round a second time in
the ordinary way, compares all of it and uses the ordinary one.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import torch

from vllm import envs
from vllm.triton_utils import tl, triton
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.v41_round_clock import Card
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import PAD_SLOT_ID

if TYPE_CHECKING:
    from collections.abc import Callable

    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)

SWITCH: Final = "VLLM_V41_INPUTS_AHEAD"
ROWS: Final = 6
SAY_EVERY: Final = 1024  # rounds


@dataclass(frozen=True)
class Inputs:
    """What a step reads, all of it launched. The host's counts in ``batch`` are those of the step that takes it."""

    batch: InputBatch
    block_tables: tuple[torch.Tensor, ...]
    slot_mappings: torch.Tensor
    slot_mappings_by_layer: dict[str, torch.Tensor]
    attn_metadata: dict[str, Any]

    def on_card(self) -> dict[str, torch.Tensor]:
        batch = self.batch
        return {
            "idx_mapping": batch.idx_mapping,
            "expanded_idx_mapping": batch.expanded_idx_mapping,
            "expanded_local_pos": batch.expanded_local_pos,
            "query_start_loc": batch.query_start_loc,
            "seq_lens": batch.seq_lens,
            "input_ids": batch.input_ids,
            "positions": batch.positions,
            "logits_indices": batch.logits_indices,
            "cu_num_logits": batch.cu_num_logits,
            **{f"block_table_{i}": table for i, table in enumerate(self.block_tables)},
            "slot_mappings": self.slot_mappings,
        }

    def on_host(self) -> dict[str, Any]:
        """Every other field of the batch: names, counts and lengths the host uses."""
        card = self.on_card()
        return {field.name: getattr(self.batch, field.name) for field in fields(self.batch) if field.name not in card}


@dataclass(frozen=True)
class Round:
    """The decode round last executed: the next one is expected to be the same step."""

    request: str
    schedule: SchedulerOutput
    desc: BatchExecutionDescriptor
    inputs: Inputs  # what it read


@dataclass(frozen=True)
class Ahead:
    """The ring is turned for the next step, and the inputs of ``round`` are launched once more for it."""

    round: Round
    inputs: Inputs


def prepared(
    runner: GPUModelRunner, schedule: SchedulerOutput, desc: BatchExecutionDescriptor, later: list[Callable[[], None]] | None = None
) -> Inputs:
    """Launch what a step's graph reads; into ``later`` goes what reads the round's drafts. Also VLLM_V41_SHADOW's, on both boards."""
    return with_attention(runner, runner.prepare_inputs(schedule, desc, later), desc)


@triton.jit
def _following_kernel(
    slot_ptr,
    computed_ptr,
    sampled_ptr,
    guesses_ptr,
    guesses_stride,
    ids_ptr,
    positions_ptr,
    length_ptr,
    block_table_ptrs,
    block_table_strides,
    block_sizes,
    mapping_enabled,
    slot_mappings_ptr,
    slot_mappings_stride,
    ROWS: tl.constexpr,
    PAD: tl.constexpr,
):
    """What prepare_pos_seq_lens, combine_sampled_and_draft_tokens and compute_slot_mappings give one request's round. A block a cache group; the
    first also writes what the groups share."""
    group = tl.program_id(0)
    row = tl.arange(0, 8)
    slot = tl.load(slot_ptr)
    computed = tl.load(computed_ptr + slot)
    position = computed + row
    if group == 0:
        sampled = tl.load(sampled_ptr + slot)
        guess = tl.load(guesses_ptr + slot * guesses_stride + row - 1, mask=(row > 0) & (row < ROWS), other=0)
        tl.store(ids_ptr + row, tl.where(row == 0, sampled, guess), mask=row < ROWS)
        tl.store(positions_ptr + row, position, mask=row < ROWS)
        tl.store(length_ptr, computed + ROWS)
    size, enabled = tl.load(block_sizes + group), tl.load(mapping_enabled + group)
    table = tl.cast(tl.load(block_table_ptrs + group), tl.pointer_type(tl.int32))
    wide = tl.load(block_table_strides + group)
    of_slot = slot * wide
    at = tl.where(enabled, position // size, 0)
    # This goes out before anybody knows whether the chat goes on. Near the longest chat the rows can lie behind the slot's blocks: nothing is
    # read there, and no step takes such a round (v41_round_ahead.launch, the scheduler's cut).
    block = tl.load(table + of_slot + at, mask=(row < ROWS) & (at < wide), other=0)
    place = tl.where(enabled, block * size + position % size, PAD)
    tl.store(slot_mappings_ptr + group * slot_mappings_stride + row, place, mask=row < ROWS)


def following(runner: GPUModelRunner, before: Inputs) -> Inputs:
    """One stage: launch the inputs of the round behind the one that read ``before``, with nothing between the two. The names, places, block table and
    everything behind the six rows lie as that round found them."""
    states, buffers, tables = runner.req_states, runner.input_buffers, runner.block_tables
    if tables.cp_size != 1 or before.batch.num_tokens != ROWS or before.batch.num_reqs != 1:
        raise RuntimeError(f"{SWITCH}: {before.batch.num_tokens} rows of {before.batch.num_reqs} requests, context split {tables.cp_size} ways")
    _following_kernel[(tables.num_kv_cache_groups,)](
        before.batch.idx_mapping,
        states.num_computed_tokens.gpu,
        states.last_sampled_tokens,
        states.draft_tokens,
        states.draft_tokens.stride(0),
        buffers.input_ids,
        buffers.positions,
        buffers.seq_lens,
        tables.block_table_ptrs,
        tables.block_table_strides,
        tables.block_sizes_tensor,
        tables.slot_mapping_enabled,
        tables.slot_mappings,
        tables.slot_mappings.stride(0),
        ROWS=ROWS,
        PAD=PAD_SLOT_ID,
    )
    return before


def with_attention(runner: GPUModelRunner, batch: InputBatch, desc: BatchExecutionDescriptor) -> Inputs:
    block_tables, slot_mappings = runner.prepare_attn(batch)
    return Inputs(
        batch,
        block_tables,
        slot_mappings,
        build_slot_mappings_by_layer(slot_mappings, runner.kv_cache_config),
        runner.model_state.prepare_attn(
            batch, desc.cg_mode, block_tables, slot_mappings, runner.attn_groups, runner.kv_cache_config
        ),
    )


def is_round(schedule: SchedulerOutput) -> str | None:
    """The one request of a step of six decode rows, else None."""
    if schedule.total_num_scheduled_tokens != ROWS or len(schedule.num_scheduled_tokens) != 1:
        return None
    request = next(iter(schedule.num_scheduled_tokens))
    drafts = schedule.scheduled_spec_decode_tokens.get(request)
    if drafts is None or len(drafts) != ROWS - 1 or schedule.has_structured_output_requests:
        return None
    return request


class InputsAhead:
    """Owns the round expected next and what was launched for it."""

    def __init__(self, runner: GPUModelRunner, check: bool) -> None:
        self.runner, self.check = runner, check
        self.round: Round | None = None
        self.last: str | None = None  # whose round the last step with tokens was
        self.ahead: Ahead | None = None
        self.launched = self.taken = self.moved = self.unused = 0
        logger.info("%s=%s active: the next round's inputs are launched behind the round's result", SWITCH, "check" if check else "1")

    def note(self, schedule: SchedulerOutput, desc: BatchExecutionDescriptor, inputs: Inputs) -> None:
        """A step with tokens has its inputs. Only a round replayed as a graph is prepared again."""
        request = is_round(schedule) if desc.cg_mode == CUDAGraphMode.FULL else None
        before, self.last = self.last, request
        if self.runner.pp_handler is None and schedule.v41_concurrent and request != before:
            request = None  # one stage: chats that write side by side take turns, so the next step is another chat's
        self.round = None if request is None else Round(request, schedule, desc, inputs)

    def passed(self, ahead: Ahead | None, schedule: SchedulerOutput, desc: BatchExecutionDescriptor, inputs: Inputs) -> None:
        """VLLM_V41_SHADOW: the step's round had inputs of its own and ran before the step came."""
        self.unused += ahead is not None
        self.note(schedule, desc, inputs)

    def launch(self) -> None:
        self._launch()
        if self.ahead is not None and self.runner.round_clock is not None:
            self.runner.round_clock.card(Card.PREPARED)

    def _launch(self) -> None:
        """Prepare the next round. On two boards an empty step is done, and the round's result has to be the next in the ring; on one stage the
        round's guesses are launched, and its tokens, counts and guesses are in the card's tables for whatever comes behind them."""
        runner, expected = self.runner, self.round
        if self.ahead is not None:
            raise RuntimeError(f"{SWITCH}: prepared twice without a step in between")
        if expected is None:
            return
        handler = runner.pp_handler
        if handler is None:
            if runner.round_clock is not None and runner.round_clock.rests():
                return
            self.launched += 1
            self.ahead = Ahead(expected, following(runner, expected.inputs))
            return
        result = handler.queue[0]
        if result is None or result.idx_mapping_np.shape != (1,):
            return
        index = runner.req_states.req_id_to_index.get(expected.request)
        if (
            index != int(result.idx_mapping_np[0])
            or handler.req_idx_gen_np[index] != result.gen_at_receive_np[0]
            or not result.need_sampled_mask[0]
        ):
            return
        # VLLM_V41_KEPT_FIRST: what the round kept is here before its drafts. The launches that read the drafts come last.
        later: list[Callable[[], None]] | None = [] if envs.VLLM_V41_KEPT_FIRST else None
        runner.turn_ring(later)
        self.launched += 1
        self.ahead = Ahead(expected, prepared(runner, expected.schedule, expected.desc, later))
        for launch in later or ():
            launch()

    def _attention(self, batch: InputBatch, desc: BatchExecutionDescriptor) -> Inputs:
        return with_attention(self.runner, batch, desc)

    def turned(self) -> Ahead | None:
        """At a step's start: what was launched for it. The ring is turned then already."""
        ahead, self.ahead = self.ahead, None
        return ahead

    def take(self, ahead: Ahead, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> Inputs | None:
        """The step's inputs if it is the round that was prepared. Called after the step's new blocks are written."""
        if is_round(schedule) != ahead.round.request or desc != ahead.round.desc or schedule.scheduled_new_reqs:
            self.unused += 1
            return None
        inputs = replace(ahead.inputs, batch=self._counted(ahead.inputs.batch))
        moved = any(blocks is not None for blocks in schedule.scheduled_cached_reqs.new_block_ids)
        if moved:
            inputs = self._attention(inputs.batch, desc)
            self.moved += 1
        self.taken += 1
        if self.taken == 1 or self.taken % SAY_EVERY == 0:
            logger.info(
                "%s: %d rounds found their inputs launched, %d of them with new blocks; %d times another step came, %d of those with tokens",
                SWITCH, self.taken, self.moved, self.launched - self.taken, self.unused,
            )
        return self._checked(inputs, schedule, desc) if self.check else inputs

    def _counted(self, batch: InputBatch) -> InputBatch:
        """The host's own numbers, as ``GPUModelRunner.prepare_inputs`` reads them, of this step."""
        states, index = self.runner.req_states, batch.idx_mapping_np
        computed = states.num_computed_tokens_np[index]
        prefill = states.num_computed_prefill_tokens[index]
        lengths = np.zeros(batch.num_reqs_after_padding, dtype=np.int32)
        np.add(computed, batch.num_scheduled_tokens, out=lengths[: batch.num_reqs])
        prefilling = prefill < batch.prefill_len_np
        if prefilling.any():
            raise RuntimeError(f"{SWITCH}: a request in its prompt was taken for a decode round")
        return replace(
            batch,
            num_computed_tokens_np=computed,
            num_computed_prefill_tokens_np=prefill,
            seq_lens_cpu_upper_bound=torch.from_numpy(lengths),
        )

    def _checked(self, given: Inputs, schedule: SchedulerOutput, desc: BatchExecutionDescriptor) -> Inputs:
        """``check``: everything prepared the ordinary way, compared with what was launched ahead."""
        card = {name: value.clone() for name, value in given.on_card().items()}  # both ways write the same buffers
        ordinary = prepared(self.runner, schedule, desc)
        wrong = [name for name, value in ordinary.on_card().items() if not torch.equal(value, card[name])]
        host = given.on_host()
        wrong += [name for name, value in ordinary.on_host().items() if not np.array_equal(value, host[name])]
        if wrong:
            raise RuntimeError(f"{SWITCH}=check: round {self.taken} was given other inputs: {', '.join(wrong)}")
        return ordinary
