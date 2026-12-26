# SPDX-License-Identifier: Apache-2.0
"""Prompts of every kind, read to their end before the pool takes what the card has left (shared.grow).

The first launches of a prompt make things that stay for good: a work space for every stream (TurboMind's 32 MiB, cuBLAS's 8, an unpacked
matrix of 20), programs, larger stacks. Made while the pool's last places are lent they would lie where experts come next, and lent.py ends
the server. Made after the pool has taken the rest they would come on top of what the card may hold. So at the start
every kind of prompt is read twice:

  first with memory of torch's own: whatever stays is made now, outside the pool;
  then from the pool's last places, as every prompt from then on: a tensor that stays now ends the start and not a chat, and the pages for
  small tensors are made.

A step here is what the scheduler would make of it (v1/worker/gpu/warmup.py does the same for its eight tokens).
"""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)
SLOT = 0


def kinds(most: int) -> tuple[int, ...]:
    """Prompts by their tokens. ``most``: tokens of one step. A few rows; a hundred, whose tensors of 10 KiB a row are the largest that torch still lays
    in pages for small ones; more than the 128 behind which a prompt's end goes in two parts (VLLM_V41_DRAFT_WINDOW_FIRST); more than the 512 of a
    short turn (VLLM_V41_TURN_ROWS); a whole step with a second one behind it."""
    return 18, 100, 297, 877, most + 1_300


def tokens_of(n: int) -> list[int]:
    """A begin-of-text and few different words: every program runs, and few experts have to come over PCIe."""
    return [0, *(1_000 + i % 61 for i in range(n - 1))]


def read(runner: Any, name: str, tokens: int, most: int, behind: Callable[[int], None] = lambda rows: None) -> None:
    """One request from its first token to its first round of writing. It is gone afterwards. ``behind``: called after every step, with its rows."""
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.output import CachedRequestData, NewRequestData, SchedulerOutput
    from vllm.v1.request import Request
    from vllm.v1.worker.gpu.warmup import _warmup_block_counter

    count = _warmup_block_counter(runner)
    specs = [group.kv_cache_spec for group in runner.kv_cache_config.kv_cache_groups]
    fresh, held = itertools.count(1), [0] * len(specs)  # block 0 is nobody's
    slotted = runner.v41_multi_seq is not None

    def blocks(upto: int) -> tuple[list[int], ...]:
        """Those that the request needs beyond what it has."""
        got = []
        for i, spec in enumerate(specs):
            n = max(held[i], count(upto, spec))
            got.append([next(fresh) for _ in range(n - held[i])])
            held[i] = n
        return tuple(got)

    def step(out: Any, rows: int) -> None:
        out.num_scheduled_tokens, out.total_num_scheduled_tokens = {name: rows}, rows
        out.num_common_prefix_blocks = [0] * len(specs)
        if slotted:
            out.v41_slots = {name: SLOT}
        runner.execute_model(out)
        runner.sample_tokens(None)
        behind(rows)

    def going_on(at: int, rows: int, written: int) -> Any:
        """A later step of the request, from its token ``at`` on."""
        out, cached, more = SchedulerOutput.make_empty(), CachedRequestData.make_empty(), blocks(at + rows)
        cached.req_ids, cached.num_computed_tokens, cached.num_output_tokens = [name], [at], [written]
        cached.new_block_ids = [more if any(more) else None]
        out.scheduled_cached_reqs = cached
        return out

    text = tokens_of(tokens)
    rows = min(tokens, most)
    out = SchedulerOutput.make_empty()
    request = Request(name, text, SamplingParams(max_tokens=64), None)
    out.scheduled_new_reqs = [NewRequestData.from_request(request, block_ids=blocks(rows), prefill_token_ids=text)]
    step(out, rows)
    at = rows
    while at < tokens:
        rows = min(tokens - at, most)
        step(going_on(at, rows, 0), rows)
        at += rows
    drafts = runner.num_speculative_steps
    out = going_on(tokens, 1 + drafts, 1)
    if drafts:
        out.scheduled_spec_decode_tokens = {name: [0] * drafts}
    step(out, 1 + drafts)
    out = SchedulerOutput.make_empty()
    out.finished_req_ids = {name}
    if slotted:
        out.v41_slots = {}
    runner.execute_model(out)


def read_all(runner: Any, memory: str, used: Callable[[], int], left: Callable[[], str] | None = None, wide: int = 0) -> None:
    """``memory``: whose the prompts' tensors lie in, for the names and the log. ``used``: bytes that the card holds. ``left``: what a step took
    and left behind, in words (lent.Steps). ``wide``: the most rows of a step that takes several chunks of a lone read (VLLM_V41_RAM_SWEEP); 0: none
    does. It is one more kind of prompt, read to its end in one step."""
    from vllm.v1.core.sched.v41_multi_seq import WARMUP_REQUEST_PREFIX
    from vllm.v1.worker.gpu.warmup import warmup_kernels

    warmup_kernels(runner, runner.execute_model, runner.sample_tokens)  # with every way to choose a token
    config = runner.scheduler_config
    most = config.max_num_scheduled_tokens or config.max_num_batched_tokens
    runner.kv_connector.set_disabled(True)

    def behind(rows: int) -> None:
        if left is not None:
            logger.info("a step of %d rows: %s", rows, left())

    try:
        for tokens, rows in [*((n, most) for n in kinds(most)), *([(wide, wide)] if wide else [])]:
            before, began = used(), time.monotonic()
            read(runner, f"{WARMUP_REQUEST_PREFIX}{memory}_{tokens}_", tokens, rows, behind)
            logger.info("a first prompt of %d tokens, %s memory: %.1f s, %+d KiB on the card", tokens, memory, time.monotonic() - began, (used() - before) // 1024)
    finally:
        runner.kv_connector.set_disabled(False)
