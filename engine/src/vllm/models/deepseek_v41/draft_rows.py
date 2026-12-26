# SPDX-License-Identifier: Apache-2.0
"""For studies, never for serving: what the target hands the drafter when it reads a text.

VLLM_V41_RAM_DRAFT_ROWS=<folder>: into a new folder of its own there, named by the time, a server's first card writes, for every prompt chunk of one request
with at least LEAST rows, the target's three taps of the rows whose keys the drafter keeps (draft_context.py: the last 320 or so), as [rows, 3, 5120] in FP16,
30 KB a row. With them and the text, one card replays the drafter at every place of the text, with any set of experts, without the target (tools/four/draft_set.py
makes the set).

A file is called NUMBER-FIRST-END.npy: the chunk's number, the position of its first row, the position behind its last. No word and no token of the text stands
in it, but the rows are the text's own hidden states: only a server that reads public texts may have the switch on. After MOST chunks nothing more is written.
Empty (the default): ``build`` gives None and a prompt meets one comparison with it.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.models.deepseek_v41.draft_context import ContextShare, LastRows

logger = init_logger(__name__)
SWITCH = "VLLM_V41_RAM_DRAFT_ROWS"
LEAST, MOST = 192, 200  # rows of a chunk: the drafter's window of 128 and some places behind it; chunks: at most 2 GB


class DraftRows:
    def __init__(self, folder: Path, keep: int) -> None:
        self.folder, self.keep, self.written = folder, keep, 0

    def take(self, taps: "list[Tensor | LastRows]", positions: Tensor, share: ContextShare) -> None:
        rows = min(share.tokens, self.keep)
        if rows < LEAST or self.written == MOST:
            return
        kept = torch.stack([tap[share.tokens - rows : share.tokens].cpu() for tap in taps], 1)  # nothing new on the card
        end = int(positions[share.tokens - 1]) + 1
        name = f"{self.written:03d}-{end - rows}-{end}.npy"
        part = self.folder / (name + ".part")
        with part.open("xb") as f:
            np.save(f, kept.to(torch.float16).numpy())
        part.rename(self.folder / name)
        self.written += 1
        if self.written == MOST:
            logger.warning("%s: %d chunks are written, no more follow", SWITCH, MOST)


def build(rank: int, keep: int | None) -> DraftRows | None:
    folder = envs.VLLM_V41_RAM_DRAFT_ROWS
    if not folder:
        return None
    if keep is None:
        raise ValueError(f"{SWITCH} needs VLLM_V41_DRAFT_CONTEXT_ROWS=1")
    logger.warning("%s is on: hidden states of every text this server reads go to %s. For public texts only.", SWITCH, folder)
    if rank != 0:
        return None
    own = Path(folder) / time.strftime("%Y%m%dt%H%M%Sz", time.gmtime())
    own.mkdir(mode=0o700, parents=True)
    return DraftRows(own, keep)
