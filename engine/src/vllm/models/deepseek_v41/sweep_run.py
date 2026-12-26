# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP at work: the chunks of a step, layer by layer, on one card of one stage (the why and the plan: sweep.py).

Every lane is the served layer loop (model._fused_parts) over its own chunk, stopped behind each layer. What that loop keeps in Python
attributes, and not in its own variables, is a lane's own as well: it is there while the lane runs and put by while it waits (``Lane.turn``).
"""

from __future__ import annotations

from collections.abc import Generator, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger

from . import draft_context, hc_quarter, prompt_cache, read_half, run_ahead
from . import model as layers
from .draft_context import LastRows
from .non_bos_guard import Chosen
from .step_rope import StepRope
from .sweep import CHUNK, CUT, KNOB, LAYERS, SKIPPED, Step

if TYPE_CHECKING:
    from .model import DeepseekV41Model

logger = init_logger(__name__)
Place = tuple[object, str]


class Experts(Protocol):
    """The experts of such a step (experts/v41ram/sweep.Sweep)."""

    def step(self, rows: int, lanes: Sequence[Sequence[int]]) -> AbstractContextManager[None]: ...

    def enter(self, layer: int) -> None: ...

    def asks(self, layer: int) -> bool: ...  # whether the lanes stop behind the layer's router, too

    def tell(self, layer: int, x: Tensor, ids: Tensor, weights: Tensor) -> None: ...

    def decide(self, layer: int) -> None: ...

    def leave(self, layer: int) -> None: ...


class Room(Protocol):
    """A step's memory for its lanes (experts/v41ram/sweep_card.WideSide)."""

    def residual(self, lane: int, rows: int, divided: bool) -> Tensor: ...

    def angles(self, lane: int) -> Tensor: ...

    def kept(self, lane: int, landing: int, rows: int, divided: bool) -> tuple[Tensor, Tensor]: ...  # where ``landing`` of a lane's last rows land,
    # and where the rows that go on lie then


class Lane:
    """One chunk of a step."""

    def __init__(self, run: Run, step: Step, index: int, positions: Tensor, valid: Tensor, opens: bool) -> None:
        chunk = step.chunks[index]
        self.run, self.index, self.rows = run, index, chunk.stop - chunk.start
        self.chunk, self.last = chunk, index + 1 == len(step.chunks)
        self.positions, self.valid = positions[chunk], valid[chunk]
        self.clock = run_ahead.Lane(self.rows, step.end(index))
        self.taps: list[Tensor | LastRows] = []
        self.hidden: Tensor | None = None  # what the last layer gave, once it has run
        model, shared, exchange, cut = run.model, run.model._v41_shared, layers._rows_exchange(), step.cut(index)
        self.own: list[tuple[Place, Any]] = [
            ((shared, "valid"), self.valid),
            *(((shared, name), None) for name in ("angles", "topk", "export", "pools")),
            ((shared, "between"), None if self.last else run.count),
            ((model, "_v41_skip_layer"), CUT if step.skips(index) else None),
            ((model, "_v41_last_rows"), cut),
            ((model, "_v41_lane_keeps"), partial(run.room.kept, index)),
            ((shared, "floor"), 0 if cut is None else cut.floor),
            ((model, "_v41_opens_text"), opens and index == 0),
            ((model, "engram_io"), run.readers[index]),
            *([] if exchange is None else [((exchange, name), 0) for name in ("rows", "sums")]),
        ]

    @contextmanager
    def turn(self) -> Iterator[None]:
        """Around each piece of the lane."""
        places = [place for place, _ in self.own]
        before = [getattr(owner, name) for owner, name in places]
        for (owner, name), value in self.own:
            setattr(owner, name, value)
        with self.clock.turn():
            yield
        self.own = [((owner, name), getattr(owner, name)) for owner, name in places]
        for (owner, name), value in zip(places, before, strict=True):
            setattr(owner, name, value)

    def parts(self, input_ids: Tensor, metadata: Any) -> Generator[Any, None, None]:
        """What model.parts does for a chunk, up to its first layer; then the layers, a stop in front of the first and behind each."""
        model, room, ids = self.run.model, self.run.room, input_ids[self.chunk]
        rope = StepRope(ids.device, into=room.angles(self.index))
        model._v41_shared.angles = rope.fill(self.positions, model.window_rope, model.compressed_rope)
        model.engram_io.runtime.prefetch(model.hash_state(ids, self.positions, self.valid))
        if not self.last:
            model.hash_state.commit(self.run.count)
        embedded, edges = model.embed_tokens(ids), model._edge_rows(self.rows)
        hidden = room.residual(self.index, self.rows, edges is not None)
        part = slice(None) if edges is None else edges.part
        hidden[part].copy_(embedded[part][:, None])
        del embedded
        pre = torch.zeros(self.rows, hc_quarter.STREAMS, device=hidden.device, dtype=torch.float32)
        pre[:, 0] = 1
        self.hidden = yield from model._fused_parts(hidden, self.positions, pre, metadata, self.valid, self.taps, False)


def joined(taps: Sequence[Tensor | LastRows], keep: int, rows: int) -> LastRows:
    """A step's last ``keep`` rows of a tap, from what each lane has of it."""
    parts: list[Tensor] = []
    left = keep
    for tap in reversed(taps):
        own = tap.kept if isinstance(tap, LastRows) else tap
        parts.append(own[-left:])
        left -= len(parts[-1])
        if not left:
            return LastRows(torch.cat(parts[::-1]) if len(parts) > 1 else parts[0], rows)
    raise RuntimeError(f"{KNOB}: {keep - left} of the last {keep} rows of a tap")


class Run:
    """The switch in one worker."""

    def __init__(self, model: DeepseekV41Model, experts: Experts, room: Room, lanes: int) -> None:
        self.model, self.experts, self.room, self.lanes = model, experts, room, lanes
        self.bound: Step | None = None
        self.readers: list[Any] = []  # of the Engram's tables: each answers for one chunk at a time
        self.count = torch.full((1,), CHUNK, dtype=torch.int64, device=model.pending_length.device)  # of every lane that another follows
        _check(model)

    def open(self) -> None:
        """The end of the start; the four workers together."""
        before = torch.cuda.memory_allocated()
        self.readers = [self.model.engram_io, *(self.model.chunk_engram_io() for _ in range(self.lanes - 1))]
        logger.info(
            "%s=%d active: a prompt goes layer by layer, %d chunks a step at most; %d bytes of this card for their readers",
            KNOB, self.lanes, self.lanes, torch.cuda.memory_allocated() - before,
        )  # fmt: skip

    def bind(self, step: Step | None) -> None:
        """The runner's word before every forward: several chunks of a read, or something else."""
        self.bound = step

    def step(self, rows: int) -> AbstractContextManager[None]:
        """Around the forward of the bound step: its experts."""
        if self.bound is None or self.bound.rows != rows:
            raise RuntimeError(f"{KNOB}: a forward of {rows} rows for {self.bound}")
        return self.experts.step(rows, [self.bound.experts(layer) for layer in range(LAYERS)])

    def forward(self, input_ids: Tensor, positions: Tensor) -> tuple[Tensor, list[LastRows]]:
        """The last row of the hidden output, as every row of the step, and the taps' last rows."""
        step, model = self.bound, self.model
        if step is None or not positions.shape == input_ids.shape == (step.rows,) or len(step.chunks) > len(self.readers):
            raise RuntimeError(f"{KNOB}: {tuple(positions.shape)} positions for {step}, {len(self.readers)} readers")
        shared = model._v41_shared
        metadata = shared.metadata = model.layers[0].attn.window_cache.metadata()
        if metadata is None:
            raise RuntimeError(f"{KNOB}: a step of a read without KV pages")
        model._v41_has_metadata = True
        if prompt_cache.ENABLED and prompt_cache.wants(CHUNK):
            model.borrow_matrices()
        valid, opens = metadata.slot_mapping[: step.rows] >= 0, model._v41_opens_text
        lanes = [Lane(self, step, k, positions, valid, opens) for k in range(len(step.chunks))]
        going = self._pieces([(lane, lane.parts(input_ids, metadata)) for lane in lanes])
        for layer in range(LAYERS):
            self.experts.enter(layer)
            if self.experts.asks(layer):
                model._v41_asks = self._told
                going = self._pieces(going)
                self.experts.decide(layer)
                model._v41_asks = None
            going = self._pieces(going)
            self.experts.leave(layer)
        if going:
            raise RuntimeError(f"{KNOB}: {len(going)} lanes go on behind the last layer")
        layers._join_expert_writebacks()
        last = lanes[-1]
        model.pending_length.fill_(last.rows)
        model.pending_position.copy_(last.positions[:1])
        model.pending_prefill.copy_(metadata.is_prefilling[:1])
        keep = draft_context.kept_taps(step.rows)
        if keep is None or last.hidden is None:
            raise RuntimeError(f"{KNOB}: the drafter keeps {keep} rows of a step, the last lane ended with {last.hidden}")
        return last.hidden[-1:].expand(step.rows, -1), [joined(taps, keep, step.rows) for taps in zip(*(lane.taps for lane in lanes[-2:]), strict=True)]

    def _told(self, layer: int, x: Tensor, chosen: Chosen) -> None:
        self.experts.tell(layer, x, chosen.experts.to(torch.int32).contiguous(), chosen.weights.contiguous())

    @staticmethod
    def _pieces(going: list[tuple[Lane, Generator[Any, None, None]]]) -> list[tuple[Lane, Generator[Any, None, None]]]:
        """One piece of every lane, in the order of the text; those that go on."""
        left = []
        for lane, parts in going:
            with lane.turn():
                if next(parts, _ENDED) is not _ENDED:
                    left.append((lane, parts))
                elif not lane.last:
                    lane.hidden = None  # nobody samples from it
        return left


_ENDED = object()


def _check(model: DeepseekV41Model) -> None:
    """The layout and the switches that the lanes are made for."""
    needs: dict[str, bool] = {
        "one stage of all layers": (model.start_layer, model.end_layer) == (0, LAYERS),
        f"VLLM_V41_PREFILL_SKIP_ROWS={SKIPPED}": model._v41_skip_rows == SKIPPED and model._v41_skip_eligible and model._v41_skip_after == CUT,
        "VLLM_V41_HC_FUSED, _HC_ROWS, _EDGE_ROWS, _SKIP_SPLIT and _STEP_ROPE": layers._HC_FUSED
        and layers._HC_ROWS
        and layers._EDGE_ROWS
        and layers._SKIP_SPLIT
        and model.step_rope is not None,
        "VLLM_V41_PACKED_KV and _WINDOW_RING": layers._PACKED_KV and layers._WINDOW_RINGS,
        "VLLM_V41_DRAFT_CONTEXT_ROWS, _TAP_ROWS and _DRAFT_FEW_ROWS": envs.VLLM_V41_DRAFT_CONTEXT_ROWS and envs.VLLM_V41_TAP_ROWS and envs.VLLM_V41_DRAFT_FEW_ROWS,
        "VLLM_V41_MULTI_SEQ": envs.VLLM_V41_MULTI_SEQ == "1",
        f"no {hc_quarter.KNOB}, no {read_half.KNOB} and no VLLM_V41_WIRES": not hc_quarter.ON and not read_half.ON and not layers._WIRES,
        "no second thoughts and no prompt tail": model.twice is None and model.tail_side is None,
    }
    if missing := [name for name, there in needs.items() if not there]:
        raise ValueError(f"{KNOB} needs {'; '.join(missing)}")
