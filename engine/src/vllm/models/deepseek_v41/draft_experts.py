# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_DRAFT_EXPERTS=<file>: of the drafter's three times 128 routed experts the cards keep those that the file names, and no others.

The drafter only guesses; the target checks every guess. Another set of its experts changes how many guesses are kept, never the law of the text, and a greedy
answer not at all. The memory of the rest holds experts of the target.

A layer's table holds its kept experts in the order of their numbers. The router's matrix is sorted alike, the kept experts in front: the router's kernels name
places of the table, whatever form they have. Behind the kept ones the matrix is zero and the bias minus infinity. A closed expert's score is then minus
infinity for every input, also an infinite one, and a kept one's never: no kernel can be sent past the end of the table. The weights of a row's three experts are
shares of their own sum (1.5 in all), so they need no correction.

The file: {"drafter": the digest of the checkpoint's routers (digest_of), "experts": three ascending lists of numbers}. tools/four/draft_set.py makes it from the
routes of public texts.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from torch import Tensor

from vllm import envs

KNOB = "VLLM_V41_RAM_DRAFT_EXPERTS"
LAYERS, EXPERTS, TOP = 3, 128, 3


def digest_of(biases: Sequence[Tensor]) -> str:
    """Of the three routers' published biases: whose experts the numbers of a file are."""
    if [(tuple(b.shape), b.dtype) for b in biases] != [((EXPERTS,), torch.float32)] * LAYERS:
        raise ValueError(f"{KNOB}: three FP32 biases of {EXPERTS} experts, not {[(tuple(b.shape), b.dtype) for b in biases]}")
    return hashlib.sha256(b"".join(b.detach().cpu().contiguous().numpy().tobytes() for b in biases)).hexdigest()


@dataclass(frozen=True)
class DraftExperts:
    """Which experts each layer keeps, in the order of their numbers."""

    drafter: str
    layers: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]

    @classmethod
    def parse(cls, text: str) -> DraftExperts:
        said = json.loads(text)
        if set(said) != {"drafter", "experts"} or len(said["experts"]) != LAYERS:
            raise ValueError(f"{KNOB}: the file has {sorted(said)}, not a drafter and the experts of its {LAYERS} layers")
        layers = tuple(tuple(numbers) for numbers in said["experts"])
        for i, numbers in enumerate(layers):
            if any(type(n) is not int for n in numbers) or list(numbers) != sorted({*numbers}) or not {*numbers} <= {*range(EXPERTS)} or len(numbers) < TOP:
                raise ValueError(f"{KNOB}: layer {i} needs at least {TOP} different experts below {EXPERTS} in ascending order")
        return cls(said["drafter"], layers)

    @property
    def count(self) -> int:
        return sum(map(len, self.layers))

    def check(self, biases: Sequence[Tensor]) -> None:
        if (found := digest_of(biases)) != self.drafter:
            raise ValueError(f"{KNOB}: the file was made for another drafter ({self.drafter[:12]}, here {found[:12]})")

    def of_table(self, layer: int, experts: Tensor) -> Tensor:
        """The kept ones of a tensor whose first dimension counts a layer's experts, in memory of their own."""
        if len(experts) != EXPERTS:
            raise ValueError(f"{KNOB}: layer {layer} has {len(experts)} experts")
        return experts[torch.tensor(self.layers[layer], device=experts.device)]

    def router(self, layer: int, gate: Tensor, bias: Tensor) -> tuple[Tensor, Tensor]:
        """The router's FP32 matrix and bias, which name the table's places."""
        kept = len(self.layers[layer])
        sorted_gate, sorted_bias = torch.zeros_like(gate), torch.full_like(bias, float("-inf"))
        sorted_gate[:kept], sorted_bias[:kept] = self.of_table(layer, gate), self.of_table(layer, bias)
        if not bool(torch.isfinite(sorted_gate).all() and torch.isfinite(sorted_bias[:kept]).all()):
            raise ValueError(f"{KNOB}: the router of layer {layer} is not finite")
        return sorted_gate, sorted_bias


@cache
def _read(path: str) -> DraftExperts:
    return DraftExperts.parse(Path(path).read_text())


def chosen() -> DraftExperts | None:
    """None: every expert stays."""
    if not envs.VLLM_V41_RAM_DRAFT_EXPERTS:
        return None
    if not envs.VLLM_V41_DRAFT_CHAIN:
        raise ValueError(f"{KNOB} needs VLLM_V41_DRAFT_CHAIN")
    return _read(envs.VLLM_V41_RAM_DRAFT_EXPERTS)
