# SPDX-License-Identifier: Apache-2.0
"""A prompt step's own memory: the last places of the pool, while the pool is lent to the prompt.

What only prompts need lies here and costs no expert its place while a chat is written. The block is laid out anew at every step:
``take`` cuts the next piece off, ``reset`` makes all of it free. Whoever takes a piece uses it on the stream that computes, behind
the launches that came before; so a piece of the last step is through before the first launch of the next one touches it.
"""

from __future__ import annotations

from math import prod

import torch

GRAIN = 256  # bytes; every piece begins at a multiple


def aligned(size: int) -> int:
    return (size + GRAIN - 1) // GRAIN * GRAIN


class Zone:
    def __init__(self, block: torch.Tensor) -> None:
        """``block``: bytes in one piece, from a multiple of 256 on."""
        if block.dtype != torch.uint8 or block.ndim != 1 or not block.is_contiguous() or block.data_ptr() % GRAIN:
            raise ValueError(f"a prompt's block is bytes in one piece at a multiple of {GRAIN}, not {block.dtype} {tuple(block.shape)}")
        self.block, self.used = block, 0

    def take(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
        """The next piece, with whatever lies there."""
        size = prod(shape) * dtype.itemsize
        if size < 1 or self.used + size > len(self.block):
            raise ValueError(f"{size} bytes wanted for {tuple(shape)}, {len(self.block) - self.used} of {len(self.block)} are left")
        piece = self.block[self.used : self.used + size].view(dtype).view(shape)
        self.used = min(aligned(self.used + size), len(self.block))
        return piece

    def reset(self) -> None:
        self.used = 0
