# SPDX-License-Identifier: Apache-2.0
"""A round's graph with places where the host works: captured in pieces, replayed in their order on one stream.

What a piece makes keeps its address until the capture ends, as inside one graph: all pieces take their memory from one pool.
A cut's work is not done while capturing (nothing before it has run then), only at every replay.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, ClassVar

import torch


class Segments:
    """Takes the place of one torch.cuda.CUDAGraph for whoever replays it."""

    _open: ClassVar[Segments | None] = None

    def __init__(self) -> None:
        self.parts: list[Callable[[], None]] = []
        self._graph: torch.cuda.CUDAGraph | None = None
        self._pool: tuple[Any, ...] = ()

    @contextmanager
    def capture(self, pool: Any, stream: torch.cuda.Stream) -> Iterator[None]:
        """torch.cuda.graph(self, pool, stream=stream)."""
        if Segments._open is not None:
            raise RuntimeError("two graphs cannot be captured at once")
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        self._pool = () if pool is None else (pool,)
        with torch.cuda.stream(stream):
            Segments._open = self
            try:
                self._begin()
                yield
                self._end()
            finally:
                Segments._open = None

    def _begin(self) -> None:
        self._graph = torch.cuda.CUDAGraph()
        self._graph.capture_begin(*self._pool)

    def _end(self) -> None:
        graph, self._graph = self._graph, None
        assert graph is not None
        graph.capture_end()
        self.parts.append(graph.replay)

    @classmethod
    def cut(cls, work: Callable[[], None]) -> None:
        """Between what is captured before and after this call, ``work`` runs at every replay."""
        graph = cls._open
        if graph is None:
            raise RuntimeError("the graph being captured cannot be cut: capture it with Segments")
        graph._end()
        graph.parts.append(work)
        graph._begin()

    def replay(self) -> None:
        for part in self.parts:
            part()
