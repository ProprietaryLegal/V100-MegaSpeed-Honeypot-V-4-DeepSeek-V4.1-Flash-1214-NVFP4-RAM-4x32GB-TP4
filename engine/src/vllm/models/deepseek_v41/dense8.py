# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DENSE8=FILE: DeepSeek's own 8-bit dense matrices in place of our Q5_K ones.

wq_b, wo_a, wo_b and the shared expert's three matrices of every layer come from FILE (tools/four/dense8_file.py: DeepSeek's bytes, E4M3 with a
power of two for each 32 x 32 block), not from the GGUF file. A card holds its part once, in one piece of memory for all layers, in the order in
which the six-row kernels read it. Up to six rows are multiplied straight from it: wq_b, wo_a, wo_b and gate + up by csrc/v41dense8/lean8.cu,
the shared expert's second matrix by v41dk23's dense8, the drafter's kernel. For more rows a matrix is written out in FP16, which has every one of these weights, into the room that a prompt's other
matrices use too, and multiplied by a program chosen below; its sums do not depend on the number of rows.

With it the switches of the Q5_K forms of these matrices (LEAN6, DOWN_Q5, DOWN_WIDE, the *_BLAS ones and their like) have nothing left to do
here; what they say about other matrices stays.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

import torch
from torch import Tensor

from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.kernels import v41_few_rows, v41dense8_bind
from vllm.model_executor.kernels.v41dense8_bind import ROWS, Packed, pack, unpack
from vllm.model_executor.layers.linear import LinearMethodBase

if TYPE_CHECKING:
    from torch import nn

    from vllm.models.deepseek_v41.model import V41Block, V41SharedMLP

logger = init_logger(__name__)
KNOB: Final = "VLLM_V41_DENSE8"
FILE: Final[str] = envs.VLLM_V41_DENSE8
# SHA-256 of the head of the file that tools/four/dense8_file.py makes of DeepSeek-V4.1-Flash-1214. The head holds the names, the shapes and the
# SHA-256 of each of the 480 tensors, so another version of the model, or another file, has another one.
HEAD: Final = "f61fe89a203a632051d4fc02ca0c8f89a54140e4f1408d6f8f42c8a57d63cb11"
ON: Final[bool] = bool(FILE)
CARDS: Final = 4
MOST: Final = 4096  # rows of a prompt step; every count up to it was compared
HIDDEN, INNER = 5120, 576


class Matrix(NamedTuple):
    """One of the six, whole."""

    name: str  # DeepSeek's, in a layer
    outputs: int
    inputs: int
    side: int  # the one the cards share out: 0 the outputs, 1 the inputs

    @property
    def part(self) -> tuple[int, int]:
        """A card's outputs and inputs."""
        return (self.outputs // CARDS, self.inputs) if self.side == 0 else (self.outputs, self.inputs // CARDS)

    @property
    def sizes(self) -> tuple[int, int]:
        """Bytes of a card's codes and of its scales."""
        n, k = self.part
        return n * k, n * k // 1024


MATRICES: Final = {  # by the module's name in a layer
    "attn.wq_b": Matrix("attn.wq_b", 32768, 1280, 0),
    "attn.wo_a": Matrix("attn.wo_a", 8192, 4096, 0),
    "attn.wo_b": Matrix("attn.wo_b", 5120, 8192, 1),
    "ffn.shared_experts.gate_proj": Matrix("ffn.shared_experts.w1", 2304, 5120, 0),
    "ffn.shared_experts.up_proj": Matrix("ffn.shared_experts.w3", 2304, 5120, 0),
    "ffn.shared_experts.down_proj": Matrix("ffn.shared_experts.w2", 5120, 2304, 1),
}
LAYER_BYTES: Final = sum(sum(m.sizes) for m in MATRICES.values())
_TAKEN = re.compile(rf"(?:.*\.)?layers\.\d+\.({'|'.join(re.escape(n) for n in MATRICES)})(?:\.weight)?")


def takes(name: str) -> bool:
    """Whether a module or its weight, by its name in the model, is one of the 240."""
    return ON and _TAKEN.fullmatch(name) is not None


def head(path: Path) -> bytes:
    """What a safetensors file says of itself, with the eight bytes of its length."""
    with path.open("rb") as file:
        size = file.read(8)
        return size + file.read(struct.unpack("<Q", size)[0])


@cache
def _noted(path: Path) -> dict[str, str]:
    """The SHA-256 of every tensor, from the head of DeepSeek-1214's file. Refuses any other file."""
    if (found := hashlib.sha256(text := head(path)).hexdigest()) != HEAD:
        raise ValueError(f"{KNOB}: {path} is not the file of DeepSeek-V4.1-Flash-1214 (its head is {found}); tools/four/dense8_file.py makes it")
    return {name.removeprefix("sha256."): value for name, value in json.loads(text[8:])["__metadata__"].items() if name.startswith("sha256.")}


def _looks(card: int) -> dict[str, str]:
    """The tensors whose bytes this card compares with their hashes at the start: every fourth layer's, 1.5 GB."""
    return {name: value for name, value in _noted(Path(FILE)).items() if int(name.split(".")[1]) % CARDS == card}


class Dense8Method(LinearMethodBase):
    """A linear layer whose matrix ``prepare`` brings."""

    packed: Packed

    def create_weights(self, layer: nn.Module, input_size_per_partition: int, output_partition_sizes: list[int], *_: object, **__: object) -> None:
        """No parameter: nothing of it is loaded by name. The part it will have is checked in ``prepare``. The file is looked at here, before
        the other weights are loaded."""
        _noted(Path(FILE))
        self.part = sum(output_partition_sizes), input_size_per_partition
        # SharedExperts gives the shared expert a stream of its own only if something of it lies on a card while the layer is built.
        layer.register_buffer("dense8_here", torch.empty(0), persistent=False)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        pass

    def apply(self, layer: nn.Module, x: Tensor, bias: Tensor | None = None) -> Tensor:
        if bias is not None:
            raise ValueError(f"{KNOB}: these matrices have no bias")
        if len(x) <= ROWS:
            out = x.new_empty((len(x), self.packed.outputs))
            _rows([out], x.contiguous(), [self.packed])
            return out
        return product(x, [self.packed])

    def apply_grouped(self, layer: nn.Module, x: Tensor) -> Tensor:
        """wo_a: ``x`` [rows, 2, 4096], each group with the 1,024 outputs that are its own."""
        rows, groups, inputs = x.shape
        flat = x.reshape(rows, groups * inputs)
        if rows > ROWS:
            return product(flat, [self.packed], groups)
        out = x.new_empty((rows, self.packed.outputs))
        parts = [Packed(*pair) for pair in zip(*(t.chunk(groups) for t in self.packed))]
        _rows(out.chunk(groups, 1), flat.contiguous(), parts, apart=True)
        return out


class SharedExpert(NamedTuple):
    """The shared expert of one layer, all of it."""

    gate: Packed
    up: Packed
    down: Packed

    def __call__(self, x: Tensor) -> Tensor:
        from vllm.model_executor.layers.fused_moe.experts.exl3_8r import in_place
        from vllm.models.deepseek_v41 import draft_chain, window_lane
        from vllm.models.deepseek_v41.activations import swiglu

        rows = len(x)
        if rows <= ROWS:
            gate, up = x.new_empty((rows, INNER)), x.new_empty((rows, INNER))
            _rows([gate, up], x.contiguous(), [self.gate, self.up])
            out = x.new_empty((rows, HIDDEN))
            draft_chain.ops().dense8([out], [swiglu(gate, up)], [self.down.codes], [self.down.scales])
            return out
        both = product(x, [self.gate, self.up])
        activated = window_lane.swiglu(both) if window_lane.JOINED_ON else swiglu(*(t.contiguous() for t in both.chunk(2, 1)))
        return product(activated, [self.down], out=in_place.place((rows, HIDDEN)))


def _rows(outs: Sequence[Tensor], x: Tensor, matrices: Sequence[Packed], *, apart: bool = False) -> None:
    v41dense8_bind.rows(outs, x, matrices, apart=apart)
    if torch.cuda.is_current_stream_capturing():
        logger.info_once("%s captured on SM70: %d inputs", KNOB, matrices[0].inputs)


def _written_out(matrices: Sequence[Packed]) -> Tensor:
    """FP16 [inputs, outputs] in this stream's room, good until the stream's next matrix."""
    from vllm.models.deepseek_v41 import prompt_cache

    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(f"{KNOB}: a graph takes at most {ROWS} rows, the room of a prompt's matrices is no graph's")
    room = prompt_cache._scratch(matrices[0].codes.device, matrices[0].inputs, sum(m.outputs for m in matrices))
    unpack(room, matrices)
    return room


# (inputs, outputs of a group, groups): (the last row count, the program that multiplies), in line. 0 to 2: a form of v41_few_rows; from 100 on:
# cuBLAS's program of that number. All of them add a sum's products in one order, from 7 rows to 4,096, so a row's words do not depend on the
# rows beside it. measured (one V100 at 1,080 MHz, DeepSeek's layer 5, real rows): the fastest or near it at 16 row counts.
PROGRAMS: Final[dict[tuple[int, int, int], tuple[tuple[int, int], ...]]] = {
    (1280, 8192, 1): ((64, 0), (160, 102), (MOST, 106)),
    (4096, 1024, 2): ((128, 0), (192, 1), (256, 2), (384, 1), (640, 2), (1150, 102), (MOST, 103)),
    (2048, 5120, 1): ((64, 0), (128, 2), (300, 102), (MOST, 103)),
    (5120, 1152, 1): ((256, 0), (384, 1), (512, 0), (1150, 102), (MOST, 106)),
    (576, 5120, 1): ((64, 0), (160, 2), (300, 102), (MOST, 103)),
}


def product(x: Tensor, matrices: Sequence[Packed], groups: int = 1, out: Tensor | None = None) -> Tensor:
    """More than six rows of x by the matrices, side by side, into ``out`` or a tensor of its own."""
    if out is None:  # before the room of the matrices: prompt_cache.call_room
        out = x.new_empty((len(x), sum(m.outputs for m in matrices)))
    x = x.contiguous()
    multiply(x, _written_out(matrices), out, groups)
    return out


def multiply(x: Tensor, weights: Tensor, out: Tensor, groups: int = 1) -> None:
    """x [rows, groups k] by weights [k, groups n], each group its own columns of both."""
    rows, k, n = len(x), len(weights), weights.shape[1] // groups
    program = next((number for last, number in PROGRAMS[k, n, groups] if rows <= last), None)
    if program is None:
        raise ValueError(f"{KNOB}: a step of {rows} rows, at most {MOST} were compared")
    if program < len(v41_few_rows.BLOCK):
        v41_few_rows.multiply(x, weights, out, program, groups)
        return
    from vllm.models.deepseek_v41 import fixed_blas

    for a, w, y in zip(x.chunk(groups, 1), weights.chunk(groups, 1), out.chunk(groups, 1), strict=True):
        fixed_blas.multiply(a, w, y, program, apart=groups > 1)


def _refuse() -> None:
    from vllm.distributed import get_tensor_model_parallel_world_size
    from vllm.models.deepseek_v41 import prompt_cache

    if get_tensor_model_parallel_world_size() != CARDS:
        raise ValueError(f"{KNOB} needs {CARDS} cards a stage")
    others = {
        "VLLM_V41_PROMPT_CACHE": prompt_cache.ENABLED, "VLLM_V41_READ_HALF": envs.VLLM_V41_READ_HALF,
        "VLLM_V41_PROMPT_TAIL": envs.VLLM_V41_PROMPT_TAIL != "0", "VLLM_V41_TWICE": bool(envs.VLLM_V41_TWICE), "VLLM_V41_DOWN6": envs.VLLM_V41_DOWN6,
    }  # fmt: skip
    if on := [name for name, there in others.items() if there]:
        raise ValueError(f"{KNOB}: {', '.join(on)} would read these matrices in their Q5_K form")


def prepare(blocks: Sequence[V41Block]) -> None:
    """This card's part of every layer's six matrices, out of the file into one piece of memory. Each card looks whether a quarter of the
    tensors are DeepSeek's to the bit."""
    if not ON:
        return
    from safetensors import safe_open

    from vllm.distributed import get_tensor_model_parallel_rank

    _refuse()
    card = get_tensor_model_parallel_rank()
    device = blocks[0].attn_norm.weight.device
    if device.type == "cuda":  # a library that is missing or another one stops the start, not a chat
        from vllm.models.deepseek_v41 import draft_chain

        v41dense8_bind.library(), v41dense8_bind.lean(), v41_few_rows._library(), draft_chain.ops()
    memory = torch.empty(len(blocks) * LAYER_BYTES, dtype=torch.uint8, device=device)
    at = 0

    def placed(t: Tensor) -> Tensor:
        nonlocal at
        room = memory[at : at + t.numel()].view(t.shape)
        at += t.numel()
        return room.copy_(t)

    noted = _looks(card)
    with safe_open(Path(FILE), "pt") as file:
        for block in blocks:
            layer = block.attn.layer
            for name, matrix in MATRICES.items():
                method = block.get_submodule(name).quant_method
                if not isinstance(method, Dense8Method) or method.part != matrix.part:
                    raise RuntimeError(f"{KNOB}: layer {layer}'s {name} is {type(method).__name__}, not a part of {matrix.part}")
                own = [_part(file, f"layers.{layer}.{matrix.name}.{kind}", matrix, unit, card, noted).to(device) for kind, unit in (("weight", 1), ("scale", 32))]
                method.packed = Packed(*(placed(t) for t in pack(*own)))
            shared: V41SharedMLP = block.ffn.shared_experts
            shared.dense8 = SharedExpert(*(p.quant_method.packed for p in (shared.gate_proj, shared.up_proj, shared.down_proj)))
    if at != len(memory):
        raise AssertionError(f"{KNOB}: {at} bytes laid of {len(memory)}")
    logger.info("%s: %d layers, %.0f MiB on this card, DeepSeek's own bytes of %s", KNOB, len(blocks), at / 2**20, FILE)


def _part(file: object, name: str, matrix: Matrix, unit: int, card: int, noted: Mapping[str, str]) -> Tensor:
    """Card ``card``'s bytes of a tensor with one entry for ``unit`` x ``unit`` weights. ``noted``: the hashes that this card looks at."""
    whole = file.get_tensor(name)  # type: ignore[attr-defined]
    if whole.shape != (matrix.outputs // unit, matrix.inputs // unit) or whole.element_size() != 1:
        raise ValueError(f"{KNOB}: {name} is {whole.dtype} {tuple(whole.shape)}")
    whole = whole.view(torch.uint8)
    if name in noted and hashlib.sha256(whole.numpy()).hexdigest() != noted[name]:
        raise ValueError(f"{KNOB}: {name} in {FILE} is not DeepSeek's: its SHA-256 is another one")
    return whole.chunk(CARDS, matrix.side)[card].contiguous()
