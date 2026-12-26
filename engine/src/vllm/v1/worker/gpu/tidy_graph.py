# SPDX-License-Identifier: Apache-2.0
"""A recorded round without the edges that say nothing new.

A stream beside the round's own that is used again brings an edge from its last launch to its next one. The round has waited for that launch long
before, so the edge orders nothing; but it keeps a branch open from one use to the next, and CUDA starts every launch beside an open branch later.
``tidy`` takes out exactly the edges whose order the other edges give already: whatever waited for a launch before waits for it afterwards.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

Edge = tuple[int, int]


def followers(count: int, edges: list[Edge]) -> list[int]:
    """For each launch the set, as bits, of all launches that wait for it, directly or through others."""
    after: list[list[int]] = [[] for _ in range(count)]
    waits = [0] * count
    for a, b in edges:
        after[a].append(b)
        waits[b] += 1
    order = [i for i in range(count) if not waits[i]]
    for a in order:  # grows while it is read
        for b in after[a]:
            waits[b] -= 1
            if not waits[b]:
                order.append(b)
    if len(order) != count:
        raise ValueError("the recorded launches wait for each other in a ring")
    sets = [0] * count
    for a in reversed(order):
        for b in after[a]:
            sets[a] |= sets[b] | 1 << b
    return sets


def needless(count: int, edges: list[Edge]) -> list[Edge]:
    """The edges whose order a longer way through other launches gives already."""
    sets = followers(count, edges)
    through = [0] * count  # what the launches directly behind this one are waited for by
    for a, b in edges:
        through[a] |= sets[b]
    return [(a, b) for a, b in edges if through[a] >> b & 1]


@dataclass(frozen=True)
class Shape:
    """How much of a round runs with something else beside it."""

    launches: int
    beside: int  # launches that at least one other launch is free to overlap
    stretches: int  # runs of such launches between two that everything else is ordered with
    longest: int  # launches in the longest of these runs


def shape(sets: list[int]) -> Shape:
    count = len(sets)
    before = [0] * count
    for later in sets:
        while later:
            low = later & -later
            before[low.bit_length() - 1] += 1
            later ^= low
    # A launch that is ordered with all others stands at the place that the number before it says; between two of them lies a stretch.
    alone = sorted(before[i] for i in range(count) if before[i] + sets[i].bit_count() == count - 1)
    gaps = [b - a - 1 for a, b in zip([-1, *alone], [*alone, count], strict=True)]
    return Shape(count, count - len(alone), sum(g > 0 for g in gaps), max(gaps))


class _Recorded:
    """The launches and edges of a torch.cuda.CUDAGraph(keep_graph=True) whose recording has ended."""

    def __init__(self, graph: torch.cuda.CUDAGraph) -> None:
        from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

        self.lib = CudaRTLibrary().lib
        version = ctypes.c_int()
        self._ask("cudaRuntimeGetVersion", ctypes.byref(version))
        if version.value // 1000 != 12:
            raise RuntimeError(f"the calls for a graph's edges are those of CUDA 12, here runs {version.value}")
        self.graph = ctypes.c_void_p(graph.raw_cuda_graph())
        size = ctypes.c_size_t()
        self._ask("cudaGraphGetNodes", self.graph, None, ctypes.byref(size))
        self.nodes = (ctypes.c_void_p * size.value)()
        self._ask("cudaGraphGetNodes", self.graph, self.nodes, ctypes.byref(size))
        self.place = {node: i for i, node in enumerate(self.nodes)}

    def _ask(self, name: str, *args: object) -> None:
        if code := getattr(self.lib, name)(*args):
            raise RuntimeError(f"{name} returned {code}")

    def edges(self) -> list[Edge]:
        size = ctypes.c_size_t()
        self._ask("cudaGraphGetEdges", self.graph, None, None, ctypes.byref(size))
        a, b = (ctypes.c_void_p * size.value)(), (ctypes.c_void_p * size.value)()
        self._ask("cudaGraphGetEdges", self.graph, a, b, ctypes.byref(size))
        return [(self.place[x], self.place[y]) for x, y in zip(a, b, strict=True)]

    def remove(self, edges: list[Edge]) -> None:
        a, b = ((ctypes.c_void_p * len(edges))(*(self.nodes[e[side]] for e in edges)) for side in (0, 1))
        self._ask("cudaGraphRemoveDependencies", self.graph, a, b, ctypes.c_size_t(len(edges)))


def tidy(graph: torch.cuda.CUDAGraph) -> Shape:
    """Take the needless edges out of a recorded graph (``keep_graph=True``) and make it ready to run."""
    recorded = _Recorded(graph)
    count, edges = len(recorded.nodes), recorded.edges()
    before, out = followers(count, edges), needless(count, edges)
    if out:
        recorded.remove(out)
    if followers(count, recorded.edges()) != before:
        raise RuntimeError("the graph's launches are no longer ordered as they were recorded")
    graph.instantiate()
    made = shape(before)
    logger.info(
        "VLLM_V41_RAM_TIDY_GRAPH=1: %d of %d edges taken out; %d of %d launches have others beside them, in %d stretches, the longest of %d launches",
        len(out),
        len(edges),
        made.beside,
        made.launches,
        made.stretches,
        made.longest,
    )
    return made
