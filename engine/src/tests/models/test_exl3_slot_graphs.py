# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_SLOT_GRAPHS_SHARE: which stream and which pool each slot's rounds are captured with, through the runner's own
init_graphs and the manager's own capture. That replays then give the same words: tools/exl3_8card/kernels/test_slot_graphs.py."""

from __future__ import annotations

import contextlib
import itertools
import weakref
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import alloc_grow
from vllm.v1.worker.gpu import cudagraph_utils as cu
from vllm.v1.worker.gpu import v41_multi_seq as multi
from vllm.config.compilation import CUDAGraphMode

SLOTS = 4


class Desc(NS):
    __hash__, __eq__ = object.__hash__, object.__eq__


@pytest.fixture
def engine(monkeypatch):
    """init_graphs and capture as they are; only what needs a card is replaced."""
    state, count = NS(captured=[], claimed=[]), itertools.count()

    class Manager(cu.ModelCudaGraphManager):
        def __init__(self, config, device, cudagraph_mode, decode_query_len):
            self.device, self.cudagraph_mode, self.pool = device, cudagraph_mode, "the drafter's"
            self.capture_context, self.graphs, self._graphs_captured = None, {}, False
            self._capture_descs = {CUDAGraphMode.FULL: [Desc(cg_mode=CUDAGraphMode.FULL, rows=r) for r in (6, 1)]}

    @contextlib.contextmanager
    def graph(graph, pool, stream):
        state.captured.append((pool, stream.name))
        yield

    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: NS(name=f"stream {next(count)}", device=device))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: f"pool {next(count)}")
    monkeypatch.setattr(torch.cuda, "CUDAGraph", lambda keep_graph=False: object())
    monkeypatch.setattr(torch.cuda, "graph", graph)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cu, "graph_capture", lambda device, context: contextlib.nullcontext())
    monkeypatch.setattr(cu, "sm70_decode_graph_compilation", lambda full: contextlib.nullcontext())
    monkeypatch.setattr(cu, "graph_policy", lambda: NS(compile_graph=False))
    monkeypatch.setattr(cu, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(multi, "ModelCudaGraphManager", Manager)
    monkeypatch.setattr(multi, "single_seq_scheduler_config", lambda config, n=1: None)
    monkeypatch.setattr(multi, "slot_compilation_config", lambda config, sizes=(): None)
    monkeypatch.setattr(alloc_grow, "claim_workspace", lambda stream: state.claimed.append(stream.name) or 12 << 20)
    return state


def runner_of(mode=CUDAGraphMode.FULL):
    runner = NS(cudagraph_manager=NS(cudagraph_mode=mode), device="cuda:0", vllm_config=NS(compilation_config=None))
    me = object.__new__(multi.V41MultiSeqRunner)
    me.__dict__.update(runner=runner, capacity=SLOTS, managers=[], group_graphs=False, group_managers={})
    return me


def captured(state, me):
    me.init_graphs()
    assert me.runner.cudagraph_manager is me.managers[0] and len(me.managers) == SLOTS
    for manager in me.managers:
        cu.CudaGraphManager.capture(manager, lambda desc: (lambda mode: None, None))
    assert len(state.captured) == 2 * SLOTS
    return [len({way[i] for way in state.captured}) for i in (0, 1)]


def test_on_the_slots_capture_on_one_stream_into_one_pool(engine, monkeypatch):
    monkeypatch.setenv("VLLM_V41_SLOT_GRAPHS_SHARE", "1")
    me = runner_of()
    assert captured(engine, me) == [1, 1]
    (pool, stream), *_ = engine.captured
    assert pool != "the drafter's"  # never the global one, where the drafter's own graphs lie
    assert engine.claimed == [stream]
    assert len({id(m.graphs) for m in me.managers}) == SLOTS  # every slot has its own graphs


def test_off_every_slot_has_its_own(engine, monkeypatch):
    monkeypatch.delenv("VLLM_V41_SLOT_GRAPHS_SHARE", raising=False)
    assert captured(engine, runner_of()) == [SLOTS, SLOTS]
    assert engine.claimed == []


@pytest.fixture
def six_sizes(engine, monkeypatch):
    """The manager's own table of steps, for sizes of 1 to 6 rows; and which steps of the start ran, with a graph or without."""
    ran = []

    class Manager(cu.ModelCudaGraphManager):
        def __init__(self, config, device, cudagraph_mode, decode_query_len):
            self.device, self.cudagraph_mode, self.pool = device, cudagraph_mode, "the drafter's"
            self.capture_context, self.graphs, self._graphs_captured = None, {}, False
            self._capture_sizes, self._capture_descs, self._candidates = list(range(1, 7)), {}, []
            self.decode_query_lens, self.decode_query_len, self.max_num_reqs, self._sm70_dflash2_tail_graphs = [1], 1, 1, False
            self._init_candidates()

    monkeypatch.setenv("VLLM_V41_SLOT_GRAPHS_SHARE", "1")
    monkeypatch.setattr(multi, "ModelCudaGraphManager", Manager)

    def start():
        me = runner_of()
        me.init_graphs()
        for manager in me.managers:
            cu.CudaGraphManager.capture(manager, lambda desc: (lambda mode: ran.append(desc.num_tokens), None))
        return me

    return NS(start=start, ran=ran, captured=engine.captured)


def dispatched(manager, rows):
    desc = manager.dispatch(1, rows, None)
    return desc.cg_mode, desc.num_tokens, desc in manager.graphs


@pytest.mark.parametrize("only", ["0", "1"])
def test_graphs_for_whole_rounds_only(six_sizes, monkeypatch, only):
    """VLLM_V41_RAM_ROUND_GRAPHS: one graph a slot. A shorter step finds none, and none that is longer: it runs with its own rows, without a graph.
    All sizes run once at the start all the same, for what they load."""
    monkeypatch.setenv("VLLM_V41_RAM_ROUND_GRAPHS", only)
    me = six_sizes.start()
    assert set(six_sizes.ran) == set(range(1, 7))
    assert len(six_sizes.captured) == SLOTS * (1 if only == "1" else 6)
    for manager in me.managers:
        assert dispatched(manager, 6) == (CUDAGraphMode.FULL, 6, True)
        assert dispatched(manager, 7) == (CUDAGraphMode.NONE, 7, False)
        for rows in range(1, 6):
            assert dispatched(manager, rows) == ((CUDAGraphMode.NONE, rows, False) if only == "1" else (CUDAGraphMode.FULL, rows, True))


def test_without_graphs_it_is_refused(engine, monkeypatch):
    monkeypatch.setenv("VLLM_V41_SLOT_GRAPHS_SHARE", "1")
    with pytest.raises(ValueError, match="needs CUDA graphs"):
        runner_of(CUDAGraphMode.NONE).init_graphs()
    monkeypatch.setenv("VLLM_V41_SLOT_GRAPHS_SHARE", "0")
    runner_of(CUDAGraphMode.NONE).init_graphs()


def test_the_workspace_is_asked_for_beside_a_free_piece_of_ten_mib(monkeypatch):
    """PyTorch's rule, written out: a request takes the smallest free block of its stream that holds it, else a piece of
    20 MiB, or of its own size from 10 MiB on."""
    held, free, on, mib = [0], [], [None], 1 << 20

    class Piece:
        def __init__(self, size):
            fits = sorted(b for b in free if b >= size)
            if fits:
                free.remove(fits[0])
            else:
                held[0] += size if size >= 10 * mib else 20 * mib
            weakref.finalize(self, free.append, size)

    @contextlib.contextmanager
    def stream(s):
        on[0] = s
        yield
        on[0] = None

    def mm(a, b):
        assert on[0] is side
        state.append(Piece(8_519_680))

    state, side = [], NS(device="cuda:0")
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: held[0])
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch, "empty", lambda n, dtype, device: Piece(n))
    monkeypatch.setattr(torch, "ones", lambda shape, device: None)
    monkeypatch.setattr(torch, "mm", mm)
    assert alloc_grow.claim_workspace(side) == 10 * mib and len(state) == 1
    held[0], free[:], on[0] = 0, [], side
    mm(None, None)
    assert held[0] == 20 * mib  # as it is without
