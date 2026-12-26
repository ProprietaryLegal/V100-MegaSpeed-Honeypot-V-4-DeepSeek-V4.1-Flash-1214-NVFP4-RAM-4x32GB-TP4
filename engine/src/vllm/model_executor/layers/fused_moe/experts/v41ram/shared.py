# SPDX-License-Identifier: Apache-2.0
"""The one stock of this worker's card, and the end of the start, when the first prompts are read and the pool takes what the card has left (stock.py)."""

from __future__ import annotations

import functools
import gc
import logging
import os
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from vllm.distributed import get_tp_group

from .config import RamConfig, parse
from .driver import Driver
from .first_prompts import read_all
from .holes import LoadPool
from .lease import Lease
from .lent import SIDE, Lent, Steps, load
from .stock import COUNT, PIECE, Stock, fill
from .stock_arena import first_places
from .stream import Copy, Stream

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = logging.getLogger(__name__)
MIB = 1 << 20


@functools.cache
def stock_of(device: torch.device) -> Stock:
    """Whoever comes first makes it: the chats' tables are there before the weights, the pool behind them."""
    cfg = parse(os.environ)
    line = int(os.environ.get("VLLM_V41_CARD_LIMIT_MIB") or 0) * MIB
    return Stock(Driver(device), Lent(device, names=cfg is not None and cfg.name_tensors, line=line))


def for_chats(device: torch.device) -> Stock | None:
    """VLLM_V41_RAM_CHAT_PAGES: where the chats' pages come from; None: from the driver, for the chats alone."""
    cfg = parse(os.environ)
    return stock_of(device) if cfg is not None and cfg.chat_pages else None


@functools.cache
def for_weights(device: torch.device) -> LoadPool:
    """VLLM_V41_RAM_HOLES: where torch puts what is loaded."""
    return LoadPool(device, load())


def tensors_of(rows: int) -> int:
    """Bytes for all tensors of a prompt step of so many rows, its sampling and its drafts included. More than enough: for the first prompts."""
    return (320 << 20) + rows * (320 << 10)


def as_measured(took: Mapping[int, int], more: int) -> Callable[[int], int]:
    """The same from what the first prompts took, by their steps' rows: in a line between two of them, in proportion behind the last. Every place
    that is lent holds nobody while the prompt is read and has to be filled again behind it, so no more is lent than that and ``more``."""
    if not took:
        raise RuntimeError("no first prompt was read from the pool's last places")
    rows = sorted(took)
    most = np.maximum.accumulate([took[n] for n in rows])

    def tensors(n: int) -> int:
        return max(2 * SIDE, int(np.interp(n, rows, most) if n <= rows[-1] else most[-1] * n / rows[-1]) + more)

    return tensors


def bring(stream: Stream, before: NDArray[np.int32], after: NDArray[np.int32]) -> None:
    """The experts that ``after`` names and ``before`` does not, from their records into their places; the host waits for them."""
    for layer, expert in np.argwhere((after != before) & (after != COUNT)).tolist():
        stream.bring([Copy(layer, expert, int(after[layer, expert]))], None)
    stream.side.synchronize()


class Used(Protocol):
    """A worker's card at the end of the start."""

    def bytes(self) -> int: ...  # that the card holds, whoever has them

    def let_go(self) -> None: ...  # torch gives back what it keeps for later

    def steps(self) -> Callable[[], str]: ...  # what each step from now on takes of torch's memory and leaves there

    def smallest(self, mine: int) -> int: ...  # of the four cards


class UsedOf:
    def __init__(self, device: torch.device) -> None:
        self.device = device

    def bytes(self) -> int:
        free, total = torch.cuda.mem_get_info(self.device)
        return total - free

    def let_go(self) -> None:
        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()

    def steps(self) -> Callable[[], str]:
        return Steps(self.device).behind

    def smallest(self, mine: int) -> int:
        least = torch.tensor([mine])
        torch.distributed.all_reduce(least, torch.distributed.ReduceOp.MIN, group=get_tp_group().cpu_group)
        return int(least)


def grow(
    cfg: RamConfig, stock: Stock, lease: Lease, stream: Stream, card: Used, holes: Callable[[], int] | None, runner: GPUModelRunner, wide: int = 0
) -> None:
    """The end of the start: every graph and buffer is there, no request has come. First whatever a prompt makes and keeps (first_prompts.py), then
    the pages between the weights go back to the card (``holes``: LoadPool.settle), then the pool takes the rest, then the chats give it what they
    do not need. ``wide``: the most rows of one step, if a step may take several chunks (read_all)."""
    if cfg.prompt_room or cfg.spare_mib is not None:
        read_all(runner, "own", card.bytes, card.steps(), wide=wide)
    if holes is not None:
        stock.returned = holes()  # every prompt is read once more behind this: a launch that still uses one of those pages ends the start, not a chat
        if not cfg.prompt_room:
            read_all(runner, "own", card.bytes, wide=wide)
    if cfg.prompt_room:  # from here on what torch keeps for prompts is a waste
        lease.begin(False)
        lease.tensors_too(tensors_of)
        card.let_go()
        read_all(runner, "lent", card.bytes, wide=wide)
    lease.begin(False)
    if cfg.prompt_room:
        took = {n: -card.smallest(-lease.took[n]) for n in sorted(lease.took)}  # of the card that takes most
        lease.tensors_too(room := as_measured(took, cfg.more_mib * MIB))
        logger.info("a prompt's room in the pool from here on: %s", ", ".join(f"{n} rows {room(n) >> 20} MiB" for n in sorted(lease.took)))
    if cfg.spare_mib is not None:
        limit = (int(os.environ["VLLM_V41_CARD_LIMIT_MIB"]) - cfg.spare_mib) * MIB
        place = lease.hold(stock.usable)
        added = fill(stock, limit // PIECE * PIECE, card.bytes, card.smallest)
        lease.release(place)
        logger.info("experts in RAM: %d places at the end of the start, %d MiB more; %d MiB of the card stay free below its limit", stock.usable, added // MIB, cfg.spare_mib)
    stock.open()
    if not lease.mover.spare:  # who follows the chats fills the new places himself
        before = lease.hold(stock.usable)
        after = first_places(before, stock.usable)
        bring(stream, before, after)
        lease.release(after)
    logger.info("experts in RAM: %d places while no chat is there", stock.usable)
