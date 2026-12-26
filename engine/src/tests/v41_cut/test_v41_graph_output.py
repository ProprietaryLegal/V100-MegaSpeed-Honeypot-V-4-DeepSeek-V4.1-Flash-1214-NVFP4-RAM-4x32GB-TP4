# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_GRAPH_OUTPUT on the CPU: the manager's own capture and replay, with a stand-in for the card's graphs that does what
they do: it writes down every operation of a capture and a replay runs them again on the same places in memory."""

from __future__ import annotations

import contextlib
import gc
import weakref
from types import SimpleNamespace as NS

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from vllm.config import AttentionConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.models.deepseek_v41.early_rows import Departed
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import cudagraph_utils as cu
from vllm.v1.worker.gpu import model_runner

KNOB, WIDTH, GUESSES = "VLLM_V41_GRAPH_OUTPUT", 16, 5
FULL = CUDAGraphMode.FULL


class Tape(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.done = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        places = [t.view_as(t) if isinstance(t, torch.Tensor) else t for t in tree_leaves(out)]  # the place, not the object
        self.done.append((func, args, kwargs or {}, places))
        return out

    @torch.inference_mode()
    def replay(self):
        for func, args, kwargs, places in self.done:
            for new, old in zip(tree_leaves(func(*args, **kwargs)), places):
                if isinstance(new, torch.Tensor) and new.data_ptr() != old.data_ptr():
                    old.copy_(new)


class LastBoard:
    """Rows and three layers' means, each in a place of its own."""

    outputs = 4

    def __call__(self, positions, intermediate_tensors, **_):
        hidden, pre = intermediate_tensors["hidden"], intermediate_tensors["pre"]
        ways = [hidden.mean(1).mul_(k).half() for k in (1.0, 0.5, 0.25)]
        return (hidden * pre[..., None]).sum(1).add_(positions[:, None]).half(), ways


class FirstBoard:
    outputs = 2

    def __call__(self, input_ids, positions, **_):
        hidden = (input_ids[:, None, None] * torch.arange(1.0, 5)[:, None]).expand(-1, -1, WIDTH).clone()
        return IntermediateTensors({"hidden": hidden.add_(positions[:, None, None]), "pre": hidden[..., 0].contiguous()})


@pytest.fixture
def card(monkeypatch):
    now = NS(tape=None)

    @contextlib.contextmanager
    def capture(graph, pool, stream):
        graph.tape = now.tape = Tape()
        with graph.tape:
            yield
        now.tape = None

    def init(self, config, device, mode, decode_query_len):
        self.vllm_config, self.device, self.cudagraph_mode, self.decode_query_len = config, device, mode, decode_query_len
        self.is_first_pp_rank, self.is_last_pp_rank = config.first, config.last
        self.max_num_reqs, self.dp_size, self.graphs, self.pool = 1, 1, {}, "pool"
        self.capture_context, self._graphs_captured, self._sm70_dflash2_tail_graphs = NS(stream=None), False, False
        self._capture_descs = {FULL: [cu.BatchExecutionDescriptor(FULL, rows, 1) for rows in range(6, 0, -1)]}

    graph = type("Graph", (), {"__init__": lambda self, keep_graph=False: None, "replay": lambda self: self.tape.replay()})
    monkeypatch.setattr(torch.cuda, "graph", capture)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", graph)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: now.tape is not None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setattr(cu.CudaGraphManager, "__init__", init)
    monkeypatch.setattr(cu, "graph_capture", lambda device, context: contextlib.nullcontext())
    monkeypatch.setattr(cu, "sm70_decode_graph_compilation", lambda full: contextlib.nullcontext())
    monkeypatch.setattr(cu, "graph_policy", lambda: NS(compile_graph=True))
    monkeypatch.setattr(cu, "_worker_device_is_pre_ampere", lambda: True)
    monkeypatch.setattr(cu, "is_global_first_rank", lambda: False)
    monkeypatch.setattr(cu, "set_forward_context", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(cu, "prepare_inputs_to_capture", lambda *a, **k: cu.CapturedAttentionState(None, None))
    monkeypatch.setattr("vllm.platforms.sm70.graph_policy.resolve_graph_plan", lambda config: NS(compressed_buckets=()))
    return now


def config(first, last, guesses=GUESSES):
    drafts = None if guesses is None else NS(num_speculative_tokens=guesses)
    return NS(first=first, last=last, speculative_config=drafts, attention_config=AttentionConfig())


class Slot:
    """One slot's manager over the input buffers that all slots share."""

    def __init__(self, board, inputs, **more):
        self.inputs, self.last = inputs, isinstance(board, LastBoard)
        self.manager = cu.ModelCudaGraphManager(config(not self.last, self.last, **more), "cpu", FULL, 1)
        self.manager.capture(
            board, NS(prepare_dummy_inputs=lambda reqs, rows: {}), inputs,
            None if not self.last else inputs.arriving, None, None, None, use_aux_hidden_state_outputs=self.last,
        )

    def round(self, rows, seed):
        torch.manual_seed(seed)
        self.inputs.input_ids[:rows] = torch.randint(1, 99, (rows,))
        self.inputs.positions[:rows] = torch.arange(rows) + seed
        for tensor in self.inputs.arriving.tensors.values():
            tensor[:rows] = torch.randn(tensor[:rows].shape)
        desc = next(d for d in self.manager.graphs if d.num_tokens == rows)
        return self.manager.run_fullgraph(desc)


def shared_inputs():
    return NS(
        input_ids=torch.ones(6, dtype=torch.int64), positions=torch.zeros(6, dtype=torch.int64),
        arriving=IntermediateTensors({"hidden": torch.ones(6, 4, WIDTH), "pre": torch.ones(6, 4)}),
    )


def tensors(output):
    if isinstance(output, IntermediateTensors):
        return list(output.tensors.values())
    return [output[0], *output[1]]


def words(output):
    return [t.clone() for t in tensors(output)]


def equal(a, b):
    return len(a) == len(b) and all(x.dtype == y.dtype and torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("board", [LastBoard, FirstBoard])
def test_every_round_gives_the_words_of_today(card, monkeypatch, board):
    answers = []
    for on in "01":
        monkeypatch.setenv(KNOB, on)
        inputs = shared_inputs()
        slots = [Slot(board(), inputs) for _ in range(2)]
        assert [bool(s.manager.own_outputs) for s in slots] == [on == "1"] * 2
        answers.append([words(slots[turn % 2].round(rows, turn)) for turn, rows in enumerate((6, 6, 3, 6, 6, 1, 6, 5, 2, 6, 4, 6))])
    assert all(equal(a, b) for a, b in zip(*answers))
    assert not equal(answers[1][0], answers[1][1])  # the rounds are not all alike


@pytest.mark.parametrize("board", [LastBoard, FirstBoard])
def test_a_whole_round_ends_with_its_last_layer(card, monkeypatch, board):
    work = {}
    for on in "01":
        monkeypatch.setenv(KNOB, on)
        slot = Slot(board(), shared_inputs())
        copies = {d.num_tokens: sum("copy_" in str(op[0]) for op in g.tape.done) for d, g in slot.manager.graphs.items()}
        work[on] = copies
        rows = slot.round(6, 1)
        shared = slot.manager.hidden_states if slot.last else slot.manager.intermediate_tensors["hidden"]
        assert (tensors(rows)[0].data_ptr() == shared.data_ptr()) == (on == "0")
    assert work["0"][6] - work["1"][6] == board.outputs
    assert all(work["0"][n] == work["1"][n] for n in range(1, 6))


@pytest.mark.parametrize("board", [LastBoard, FirstBoard])
def test_one_slots_output_outlives_the_other_slots_rounds(card, monkeypatch, board):
    """The board after this one, and the drafter, read a round's output while another chat's graph may run."""
    monkeypatch.setenv(KNOB, "1")
    inputs = shared_inputs()
    a, b = Slot(board(), inputs), Slot(board(), inputs)
    held = a.round(6, 3)
    before = words(held)
    for seed, rows in ((4, 6), (5, 2), (6, 6)):
        b.round(rows, seed)
    a.round(4, 7)  # another size of the same slot
    assert equal(before, tensors(held))
    seen = [weakref.ref(t) for t in tensors(held)]
    del held
    gc.collect()
    assert all(ref() is not None for ref in seen)  # who else would keep the pool from lending their places


class SendsItself(FirstBoard):
    """VLLM_V41_PP_EARLY6: six rows leave inside the forward, and what comes out of it says so."""

    def __init__(self, told):
        self.left = type("Left", (Departed,), {"again": lambda left: told.append("again")})()

    def __call__(self, input_ids, positions, **more):
        out = super().__call__(input_ids, positions, **more)
        return self.left if len(positions) == 6 else out


def test_a_round_that_sends_itself(card, monkeypatch):
    """Its launches are counted before each replay, and the other sizes keep their buffers, though six rows are captured first."""
    monkeypatch.setenv(KNOB, "1")
    told = []
    replay = torch.cuda.CUDAGraph.replay
    monkeypatch.setattr(torch.cuda.CUDAGraph, "replay", lambda graph: (told.append(6 if not graph.tape.done[-1:] else 0), replay(graph)), raising=True)
    board = SendsItself(told)
    slot, plain = Slot(board, shared_inputs()), Slot(FirstBoard(), shared_inputs())
    assert not told and tuple(slot.manager.intermediate_tensors["hidden"].shape) == (5, 4, WIDTH)
    for turn, rows in enumerate((6, 6, 5, 6, 1)):
        told.clear()
        out = slot.round(rows, turn)
        if rows == 6:
            assert out is board.left and told[0] == "again" and len(told) == 2
        else:
            assert told == [told[0]] and told[0] != "again" and equal(words(out), words(plain.round(rows, turn)))


def test_what_the_capture_refuses(card, monkeypatch):
    monkeypatch.setenv(KNOB, "1")
    with pytest.raises(ValueError, match="none are drafted"):
        Slot(LastBoard(), shared_inputs(), guesses=None)
    with pytest.raises(ValueError, match="between two others"):
        cu.ModelCudaGraphManager(config(False, False), "cpu", FULL, 1)

    class Turned(LastBoard):
        def __call__(self, **inputs):
            rows, ways = super().__call__(**inputs)
            return rows, [w.repeat(1, 2)[:, ::2] for w in ways]

    with pytest.raises(RuntimeError, match="contiguous False"):
        Slot(Turned(), shared_inputs())


class Seen(Exception):
    pass


@pytest.mark.parametrize(
    "on, reqs, rows, scheduled, guesses, whole",
    [
        ("1", 1, 6, 6, 5, True), ("1", 1, 3, 3, 2, True), ("0", 1, 6, 6, 5, False),
        ("1", 1, 6, 6, 2, False),  # a prompt's end with guesses behind it
        ("1", 1, 8, 6, 5, False),  # padded rows
        ("1", 2, 6, 6, 4, False),  # two chats of three rows
    ],
)
def test_the_sampler_reads_a_whole_round_in_its_place(monkeypatch, on, reqs, rows, scheduled, guesses, whole):
    monkeypatch.setenv(KNOB, on)
    hidden = torch.randn(rows, WIDTH)
    logits = reqs + guesses
    batch = NS(num_reqs=reqs, num_tokens=scheduled, num_draft_tokens=guesses, logits_indices=torch.arange(scheduled - logits, scheduled))

    def target(model, sampler, seen, *_, **__):
        raise Seen(seen)

    me = NS(rejection_sampler=object(), speculator=NS(try_sample_target=target), model=None, lora_config=None)
    with pytest.raises(Seen) as caught:
        model_runner.GPUModelRunner.sample(me, hidden, batch, None)
    seen, = caught.value.args
    assert (seen is hidden) == whole
    assert torch.equal(seen, hidden[batch.logits_indices])
