# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EVICT6: a round's six rows read their weights so that these leave the second cache before anything else does.

A V100 keeps code and data in one cache of 6 MB, and a layer of a round reads about 170 MB of weights, each word once. A line that comes in by
``ld.global.cs`` is the first to go again, so the programs of the launches behind it stay. The marks stand in the kernels' own sources behind V41_EVICT
(``EVICT=1 build.sh OUT``) and change no value; each library with them lies beside the one without. All of them or none: marks on some of a layer's
large reads and not on others make it longer.
"""

from __future__ import annotations

from pathlib import Path

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def build_of(library: Path) -> Path:
    """The file of a kernel library that a round runs."""
    if not envs.VLLM_V41_EVICT6:
        return library
    logger.info("VLLM_V41_EVICT6=1 active: %s reads its weights evict-first", library.stem)
    return library.with_stem(library.stem + "_evict")
