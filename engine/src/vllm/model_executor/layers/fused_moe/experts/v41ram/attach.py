# SPDX-License-Identifier: Apache-2.0
"""Every expert layer of the one stage gets the object that computes it, for the four cards alike."""

from __future__ import annotations

import functools
import logging
import secrets
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from vllm import envs
from vllm.distributed import get_pp_group, get_tp_group
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.attach import bound_methods

from .audit import Audit, Found, compare
from .config import Miss, Packs, RamConfig, Store
from .layout import CARDS, EXPERTS, LAYERS, RECORD
from .ram import Ram

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.gguf_moe import GGUFNativeMoEMethod
    from vllm.models.deepseek_v41.sweep_run import Run

    from .lease import Mover
    from .prompt import Card, Lender, Processor, Prompts
    from .round import Box, Router
    from .stock_arena import StockArena
    from .store import Store as Quarter
    from .stream import Stream
    from .sweep import Sweep
    from .sweep_card import WideSide

    Methods = dict[int, GGUFNativeMoEMethod]

logger = logging.getLogger(__name__)
CHUNK_ROWS = 1024  # exl3_sm70.so's own unit; its scratch then holds the native rows of a chunk of 4,096
BATCH = 16  # experts of a prompt step that land on the card before their rows are computed
MAGIC, VERSION = 0x34584D56, 2  # mailbox.h, of the box


def _fetching(methods: Methods, cfg: RamConfig, rank: int, device: torch.device) -> Ram:
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r.mixed import NativeWorkspace, library
    from vllm.model_executor.layers.fused_moe.experts.exl3_8r.runtime import Workspace

    from .fetch import FetchedLayer, PackRecords, Records, StoreRecords
    from .ram import Fetching
    from .store import Store as Quarter

    if cfg.libraries is None or cfg.places % LAYERS:
        raise ValueError(f"fetching needs its libraries, and the same number of places for every layer: {cfg.places} is not {LAYERS} times a whole number")
    reference = cfg.libraries / "exl3-sm70.so"
    work = NativeWorkspace(reference.with_name(library()), Workspace(reference, device, CHUNK_ROWS))
    store = Quarter(cfg.records.folder, rank) if isinstance(cfg.records, Store) else None
    records: Records = PackRecords(cfg.records.folder, rank, device) if store is None else StoreRecords.of(store)
    for layer, method in methods.items():
        method.exl3_moe = FetchedLayer(work, records, layer, cfg.places // LAYERS)
    return Fetching(store)


def _routers(model: nn.Module) -> list[Router]:
    """Of the forty layers in their order, for the rounds' guess. The gates have their type for good (VLLM_V41_GATE_BF16) before this is called."""
    from vllm.model_executor.layers.fused_moe.layer import FusedMoE
    from vllm.models.deepseek_v41.model import V41MoE

    from .round import Router

    found = {m.experts.layer_id: m.gate for m in model.modules() if isinstance(m, V41MoE) and isinstance(m.experts, FusedMoE)}
    if sorted(found) != list(range(LAYERS)) or any(gate.temperature != 1.0 for gate in found.values()):
        raise ValueError(f"the guess needs the routers of {LAYERS} layers, without a temperature; found those of {sorted(found)}")
    return [Router(found[layer].weight.data, found[layer].bias.data) for layer in range(LAYERS)]


def _last_forward(model: nn.Module) -> Callable[[], None]:
    """Makes the model forget what its last forward has left: the positions that the last index chose, 2 KB a row, which one layer hands to the
    next and which would stay until another forward chooses its own."""
    from vllm.models.deepseek_v41.model import DeepseekV41Model

    (shared,) = (m._v41_shared for m in model.modules() if isinstance(m, DeepseekV41Model))

    def let_go() -> None:
        shared.topk = None

    return let_go


def _asking(
    model: nn.Module, methods: Methods, cfg: RamConfig, rank: int, device: torch.device, routers: list[Router] | None, let_go: Callable[[], None]
) -> Ram:
    from vllm.models.deepseek_v41.sweep import STEP

    from .ask import AskedLayer, Asking
    from .bind import CardLibrary
    from .card_side import CardSide
    from .chats import Chats
    from .lease import Lease
    from .prompt import PromptLayer
    from .prompt_clock import clocked
    from .prompt_rows import PromptRows
    from .round import Box, Round, Share
    from .shared import UsedOf, for_weights, grow, stock_of
    from .stock import PIECE
    from .stock_arena import StockArena
    from .store import Store as Quarter
    from .stream import Stream
    from .sweep import Sweep
    from .sweep_card import WideSide
    from .turn_side import TurnBox, TurnSide

    assert isinstance(cfg.records, Store)
    folder, library = cfg.records.folder, CardLibrary()
    box = Box(folder / "box", library.box_bytes())
    if (box.head.magic, box.head.ready) != (MAGIC, 1):
        raise RuntimeError(f"no program v41ram serves {folder}: start it first")
    if box.head.version != VERSION:
        raise RuntimeError(f"the program v41ram of {folder} speaks version {box.head.version} of the box, this server version {VERSION}: build it from the same tree")
    records = Quarter(folder, rank)
    stock = stock_of(device)
    stock.add(-(-cfg.places * RECORD // PIECE) * PIECE)
    arena = StockArena(stock, device)
    arena.load_factors(records.factors)
    stream = Stream(records, arena, device)
    share = None if cfg.split is None else Share(cfg.split.blocks, lambda layer: records.address(layer, 0), cfg.split.alone, cfg.split.sure)
    rounds = Round(arena, box, rank, library, routers=routers, share=share)
    side = CardSide(PromptRows(arena), stream, rounds.check)
    processor = TurnSide(TurnBox(folder / "turnbox"), rank, device, stream.pace, rounds.check) if cfg.turns else None
    mover = _following(folder, arena, records, _pausing(cfg, box)) if cfg.keeper else _still(arena, stream)
    wide = WideSide(side, cfg.sweep, rank, sums=cfg.turns, kept=_kept()) if cfg.sweep else None
    clocked(envs.VLLM_V41_ROUND_CLOCK, rank, side, processor, wide)
    lease = Lease(stock, arena, mover, side.bytes if wide is None else wide.bytes)
    bare = _never if cfg.bare is None else cfg.bare.exists
    prompts = _prompts(cfg, side, lease, processor, bare, rank)
    experts = None if wide is None else Sweep(wide, lease, prompts.chunk, _nothing if processor is None else processor.close, bare)
    for layer, method in methods.items():
        method.exl3_moe = AskedLayer(rounds.layer(layer), PromptLayer(prompts, layer), experts)
    if share is not None:
        records.registered.result()  # before any round: its launches read the store themselves, and nothing else is there for them yet
    run = None if wide is None or experts is None else _sweeping(model, experts, wide, cfg.sweep)
    fill = functools.partial(grow, cfg, stock, lease, stream, UsedOf(device), for_weights(device).settle if cfg.holes else None, wide=STEP)
    chats = Chats(folder, rank, box.bytes) if cfg.chats else None
    audit = None if cfg.audit is None else Audit(cfg.audit, rank, functools.partial(_look, arena, records))
    return Asking(records, rounds, prompts, lease, fill, let_go, chats, run, audit)


def _prompts(cfg: RamConfig, side: Card, lease: Lender, processor: Processor | None, bare: Callable[[], bool], rank: int) -> Prompts:
    """What a prompt's steps go by, and with its chunk the read layer by layer (sweep.py)."""
    from .prompt import DECAY, Prompts
    from .turn_side import MOST_AHEAD

    prompts = Prompts(side, lease, processor, BATCH, bare, MOST_AHEAD if cfg.turns_ahead else 0, DECAY if cfg.forget is None else cfg.forget)
    logger.info("experts in RAM, card %d: in prompts an expert's use counts %g a row later; what the keeper goes by stands in the program's own words", rank, prompts.chunk.decay)
    return prompts


def _nothing() -> None:
    return None


def _never() -> bool:
    return False


def _look(arena: StockArena, records: Quarter) -> Found:
    """What the card's table names, against the store. Every launch and copy so far has ended; the keeper's new copies go to places that no table names."""
    torch.cuda.synchronize(arena.device)
    return compare(arena.table[:, :EXPERTS].cpu().numpy(), arena.count, arena.places, records.records)


def _kept() -> int:
    """VLLM_V41_LAST_ROWS: the most rows of the residual that a card is sent of a prompt chunk which goes on with its last ones."""
    from vllm.models.deepseek_v41 import hc_quarter, last_rows
    from vllm.models.deepseek_v41.sweep import CHUNK

    rule = last_rows.rule()
    return 0 if rule is None else last_rows.most_landing(rule, CHUNK, hc_quarter.FEWEST)


def _sweeping(model: nn.Module, experts: Sweep, wide: WideSide, lanes: int) -> Run:
    """VLLM_V41_RAM_SWEEP: whoever runs several prompt chunks layer by layer, at its place in the model."""
    from vllm.models.deepseek_v41.model import DeepseekV41Model
    from vllm.models.deepseek_v41.sweep_run import Run

    (inner,) = (m for m in model.modules() if isinstance(m, DeepseekV41Model))
    inner.sweep = Run(inner, experts, wide, lanes)
    return inner.sweep


def _still(arena: StockArena, stream: Stream) -> Mover:
    """The first experts of every layer are on the cards, and only prompts change that."""
    from .ask import Still
    from .prompt import Loan
    from .shared import bring
    from .stock_arena import first_places

    nobody = np.full((LAYERS, EXPERTS), arena.count, np.int32)
    start = first_places(nobody, arena.usable)
    bring(stream, nobody, start)
    arena.write(start)
    return Still(Loan(start, arena.count, np.zeros((LAYERS, EXPERTS)), arena.usable))


def _pausing(cfg: RamConfig, box: Box) -> tuple[Box, int, int, float] | None:
    return (box, cfg.pause << 10, *cfg.pieces) if cfg.pause else None


def _following(folder: Path, arena: StockArena, records: Quarter, pause: tuple[Box, int, int, float] | None) -> Mover:
    """The keeper fills the places and changes them behind the rounds. The four workers of this server meet at a number nobody used before."""
    from .mover import Mover as Following
    from .mover import Pause

    token = get_tp_group().broadcast_object(secrets.randbits(63) | 1, src=0)
    return Following(folder, arena, arena.usable, records, token, pause=None if pause is None else Pause(*pause))


def attach(model: nn.Module, target: torch.device, cfg: RamConfig, layers: range) -> Ram:
    tp, pp = get_tp_group(), get_pp_group()
    if target.type != "cuda" or tp.world_size != CARDS or pp.world_size != 1 or layers != range(LAYERS):
        raise ValueError(f"the experts in RAM need one stage of {CARDS} cards with all {LAYERS} layers")
    device = torch.device("cuda", torch.cuda.current_device()) if target.index is None else target
    if torch.cuda.get_device_capability(device) != (7, 0):
        raise ValueError("the native experts' kernels need SM70")
    rank = tp.rank_in_group
    methods = bound_methods(model, cfg, rank, layers)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated(device)
    ram = (
        _fetching(methods, cfg, rank, device)
        if cfg.miss is Miss.FETCH
        else _asking(model, methods, cfg, rank, device, _routers(model) if cfg.guess else None, _last_forward(model))
    )
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    logger.info(
        "experts in RAM, TP=%d: %s, %d places, records from %s, %d bytes on the card, free %d bytes",
        rank, type(ram).__name__, cfg.places, cfg.records, torch.cuda.memory_allocated(device) - before, torch.cuda.mem_get_info(device)[0],
    )  # fmt: skip
    return ram
