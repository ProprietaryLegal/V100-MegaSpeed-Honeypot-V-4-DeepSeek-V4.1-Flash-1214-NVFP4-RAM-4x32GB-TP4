# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_QUARTERS: of wq_a and wkv every card holds the quarter that a round reads, not the whole.

The four cards hold the same 281 + 113 MiB. A round's six rows read a quarter of them on each card (VLLM_V41_SPLIT_QKV6); a prompt, and a step of
fewer rows, multiply by the whole matrices. So a card keeps its 14 of the 56 tiles of every layer, 98.4 MiB in all, in memory that the other
three can read, and one layer's whole planes, 9.8 MiB, that are put together over NVLink right before somebody multiplies by them. Every
launch behind that is today's, on the same bytes at another address.

There is one such place for the forty layers: what fills it and what reads it stand on one stream, one layer behind the other.
"""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Final

import torch
from torch import Tensor

from vllm.logger import init_logger
from vllm.model_executor.kernels.v41quarter_bind import BYTES, Which, as_whole, cut, fetch, library
from vllm.model_executor.kernels.v41split_bind import Launch

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_RAM_QUARTERS"
NEEDS: Final = ("VLLM_V41_SPLIT_QKV6", "VLLM_V41_QKV6")
CARDS: Final = 4


def on(environ: Any = os.environ) -> bool:
    if (text := environ.get(KNOB, "") or "0") not in ("0", "1"):
        raise ValueError(f"{KNOB} is 0 or 1, not {text!r}")
    if text == "0":
        return False
    if missing := [n for n in NEEDS if environ.get(n, "0") != "1"]:
        raise ValueError(f"{KNOB} needs {', '.join(missing)}")
    if environ.get("VLLM_V41_PROMPT_CACHE", "") not in ("", "0"):
        raise ValueError(f"{KNOB}: VLLM_V41_PROMPT_CACHE knows a matrix by its address, and forty layers share one here")
    return True


@dataclass(frozen=True)
class Quarters:
    """One layer: its quarter on every card, and the place where it is put together."""

    lib: ct.CDLL
    card: int
    boxes: tuple[int, ...]
    planes: tuple[Tensor, ...]
    stream: Callable[[], int | None]

    def whole(self, which: Which = Which.BOTH) -> None:
        """What this stream launches next finds the layer's matrices in the shared place."""
        fetch(self.lib, self.boxes, [p.data_ptr() for p in self.planes], which, self.stream())

    def project(self, boxes: Sequence[int], rank: int, x: Tensor, norm: Tensor, out: Sequence[Tensor], launch: Launch | None = None) -> None:
        """v41split_bind.qkv6 on this card's quarter where it lies."""
        from vllm.model_executor.kernels import v41split_bind as split

        if rank != self.card:
            raise ValueError(f"{KNOB}: the quarter of card {self.card} asked for as card {rank}")
        half = torch.float16
        for t, shape, dtype in ((x, (split.ROWS, split.WIDTH), half), (norm, (split.QUERY,), torch.float32), (out[0], (split.ROWS, split.QUERY), half), (out[1], (split.ROWS, split.KEY), half)):
            if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16:
                raise ValueError(f"{KNOB} requires aligned contiguous {shape} {dtype} on {x.device}, got {tuple(t.shape)} {t.dtype}")
        at = (ct.c_void_p * 8)(x.data_ptr(), *as_whole(self.boxes[rank], rank), norm.data_ptr(), *(t.data_ptr() for t in out))
        if code := (launch or split._library().slim_split6)(rank, (ct.c_void_p * 4)(*boxes), at, self.stream()):
            raise RuntimeError(f"{KNOB}: v41split failed with CUDA {code}")
        if x.is_cuda and torch.cuda.is_current_stream_capturing():
            split._witness()


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def install(attentions: Sequence[Any], card: int, boxes: Sequence[int], own: Tensor, lib: ct.CDLL, meet: Callable[[], None], stream: Callable[[], int | None] = _stream) -> int:
    """``own``: this card's memory for all layers, which ``boxes`` name on the four cards. Every layer is put together once and compared with what
    the loader made before that goes. Returns the bytes that the card no longer holds."""
    layers = [[t.data for m in (a.wq_a, a.wkv) for p in m.gguf_tm_projections for t in (p.codes, p.stats)] for a in attentions]
    if own.numel() != len(layers) * BYTES:
        raise ValueError(f"{KNOB}: {own.numel()} bytes for {len(layers)} layers")
    for n, planes in enumerate(layers):
        own[n * BYTES : (n + 1) * BYTES].copy_(cut(planes, card))
    if own.is_cuda:
        torch.cuda.synchronize(own.device)
    meet()  # the other cards read it from here on
    place = tuple(torch.empty_like(t) for t in layers[0])
    freed = 0
    for n, (a, planes) in enumerate(zip(attentions, layers, strict=True)):
        quarters = Quarters(lib, card, tuple(b + n * BYTES for b in boxes), place, stream)
        quarters.whole()
        if not all(torch.equal(now, was) for now, was in zip(place, planes, strict=True)):
            raise RuntimeError(f"{KNOB}: the four cards' quarters of attention {n} are not the matrices that card {card} loaded")
        freed += sum(t.numel() for t in planes)
        _use(a, quarters)
    return freed - own.numel() - sum(t.numel() for t in place)


def _use(attention: Any, quarters: Quarters) -> None:
    """The layer's own planes go; whoever multiplies by the whole matrices finds them in the shared place, filled right before."""
    codes_a, scales_a, codes_w, scales_w = quarters.planes
    runner = attention.wq_a.v41_small_m
    if runner.role != "qkv" or len(runner.codes) != 2:
        raise RuntimeError(f"{KNOB} runs behind dense_tm.prepare, on wq_a and wkv in one launch")
    for module, codes, scales, which in ((attention.wq_a, codes_a, scales_a, Which.QUERY), (attention.wkv, codes_w, scales_w, Which.WINDOW)):
        (projection,) = module.gguf_tm_projections
        projection.codes.data, projection.stats.data = codes, scales
        module.register_forward_pre_hook(lambda _module, _args, which=which: quarters.whole(which))
    runner.codes, runner.scale = [codes_a, codes_w], [scales_a, scales_w]
    runner.quarters = attention.wq_a.v41_quarters = quarters


def attach(model: Any) -> None:
    """Collective: the four cards of the stage, behind six_rows.prepare and before any graph."""
    from vllm.distributed import get_tp_group
    from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
    from vllm.model_executor.layers.quantization.gguf_shared_prefill import _DeviceView

    if not on():
        return
    group = get_tp_group()
    if group.world_size != CARDS:
        raise ValueError(f"{KNOB} needs {CARDS} cards in one stage")
    attentions = [model.layers[i].attn for i in range(model.start_layer, model.end_layer)]
    lib, size = library(), len(attentions) * BYTES
    boxes = [int(b) for b in CustomAllreduce.create_shared_buffer(size, group.cpu_group)]
    device = attentions[0].wq_a.gguf_tm_projections[0].codes.device
    own = torch.as_tensor(_DeviceView(boxes[group.rank_in_group], (size,), "|u1"), device=device)
    before = torch.cuda.memory_allocated(device)
    freed = install(attentions, group.rank_in_group, boxes, own, lib, group.barrier) + size  # ``size`` lies outside PyTorch
    if (gone := before - torch.cuda.memory_allocated(device)) < freed:
        raise RuntimeError(f"{KNOB}: somebody still holds {freed - gone} bytes of the whole matrices")
    torch.cuda.empty_cache()
    logger.info("%s=1 active (rank %d): a quarter of wq_a and wkv in %d layers, %.1f MiB of the card less", KNOB, group.rank_in_group, len(attentions), (gone - size) / 2**20)
