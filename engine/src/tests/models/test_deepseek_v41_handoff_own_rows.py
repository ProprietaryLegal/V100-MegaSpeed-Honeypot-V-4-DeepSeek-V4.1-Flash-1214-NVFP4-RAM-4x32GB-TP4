# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_EDGE_ROWS leaves the rows of the other ranks unset where the
hand-off sends each rank's own quarter. Through the hand-off's own sending
code: nothing unset may leave, whatever way it cuts the tensors."""

from types import SimpleNamespace as NS

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.models.deepseek_v41 import model
from vllm.v1.worker.gpu import v41_pp_handoff as h


def shard(rank, name, tensor, field, own_quarter=False):
    """What LeanHandoff really sends of ``tensor`` on this rank."""
    sent = {}
    handoff = object.__new__(h.LeanHandoff)
    handoff.send_schema = (field,)
    handoff.tp = NS(world_size=4, rank_in_group=rank)
    handoff.pp = NS(isend_tensor_dict_static=lambda t: sent.update(t) or [])
    handoff.device, handoff.send_mirror = tensor.device, False
    handoff.send_gather6 = False
    handoff.bulk_send = handoff.bulk_check = None
    handoff.bulk_rows = 9
    handoff.six_bulk, handoff.own_quarter, handoff.let_go = False, own_quarter, False
    handoff.gather6_sent = handoff._mirror_witnessed = True
    step = h.ForwardStep(0, tensor.shape[0], 0)
    control = NS(submit_end_ns=0, submit_start_ns=0)
    handoff._post_send(step, {name: tensor}, control, None)
    return sent[name]


@pytest.mark.parametrize("own_quarter", [False, True])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("rows", [768, 769, 877, 893, 1024, 2168, 3069, 4090, 4092])
def test_nothing_unset_leaves(monkeypatch, rank, rows, own_quarter):
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(model, "_LEAN_HANDOFF", True)
    whole = torch.arange(rows * 4 * 8, dtype=torch.float32).view(rows, 4, 8)
    split = model._PrefillRows.split(rows)
    # what a gather would bring back on this rank
    monkeypatch.setattr(model._PrefillRows, "gather", lambda self, local: whole)
    hidden = torch.full_like(whole, float("nan"))
    hidden[split.part] = whole[split.part]
    field = h.TensorField("hidden", (4, 8), torch.float32)
    sent = shard(rank, "hidden", split.complete(hidden), field, own_quarter)
    assert torch.equal(sent, whole.view(4, -1)[rank])


class Engine:
    """Stands for BulkSend: what it was given, and which of it has been let go, in order."""

    def __init__(self) -> None:
        self.done: list[tuple[str, list[int]]] = []
        self.held: list[StorageWeakRef] = []

    def __call__(self, tensors):
        self.done.append(("copies", [t.data_ptr() for t in tensors]))
        self.held += [StorageWeakRef(t.untyped_storage()) for t in tensors]
        return "moved"

    def let_go(self, tensors) -> None:
        self.done.append(("let go", [t.data_ptr() for t in tensors]))


@pytest.mark.parametrize("payload", [h.Payload.QUARTER, h.Payload.FULL])
@pytest.mark.parametrize("on", [False, True])
def test_a_sent_copy_goes_once_the_copy_engine_is_told(monkeypatch, on, payload):
    rows, divided = 880, payload is h.Payload.QUARTER
    monkeypatch.setattr(h.hc_quarter, "divided", lambda n: divided)
    handoff, engine = object.__new__(h.LeanHandoff), Engine()
    handoff.send_schema = (h.TensorField("hidden", (4, 8), torch.float32), h.TensorField("pre", (4,), torch.float32))
    handoff.tp, handoff.device = NS(world_size=4, rank_in_group=1), torch.device("cpu")
    handoff.bulk_send, handoff.bulk_check, handoff.bulk_rows = engine, None, 9
    handoff.send_mirror = handoff.send_gather6 = False
    handoff.own_quarter, handoff.let_go = True, on
    tensors = {"hidden": torch.ones(rows // 4 if divided else rows, 4, 8), "pre": torch.ones(rows, 4)}
    step = h.ForwardStep(0, rows, 0)
    before = {k: t.clone() for k, t in tensors.items()}
    sent = handoff._post_send(step, tensors, NS(submit_end_ns=0, submit_start_ns=0), None, payload)
    assert sent.payload_work == ["moved"]  # the next chunk still waits for it in the order of its stream
    assert all(torch.equal(tensors[k], t) for k, t in before.items())
    if on:
        assert engine.done == [("copies", engine.done[0][1]), ("let go", engine.done[0][1])]
        assert not sent.shards and all(held.expired() for held in engine.held)
    else:
        assert [what for what, _ in engine.done] == ["copies"]
        assert list(sent.shards) == ["hidden", "pre"] and not any(held.expired() for held in engine.held)


def test_letting_go_needs_the_copy_engine_and_copies_of_our_own(monkeypatch):
    for name in ("LET_GO", "BULK", "OWN_QUARTER"):
        monkeypatch.setenv(f"VLLM_V41_PP_{name}", "1")
    assert h.handoff_options(True).let_go
    monkeypatch.setenv("VLLM_V41_PP_BULK", "check")
    with pytest.raises(ValueError, match="LET_GO=1 requires VLLM_V41_PP_BULK=1 and VLLM_V41_PP_OWN_QUARTER=1, got check and 1"):
        h.handoff_options(True)
    monkeypatch.setenv("VLLM_V41_PP_BULK", "1")
    monkeypatch.setenv("VLLM_V41_PP_OWN_QUARTER", "0")
    with pytest.raises(ValueError, match="got 1 and 0"):
        h.handoff_options(True)


@pytest.mark.parametrize("rows", [1, 6, 65, 877, 4092])
def test_handed_engram_rows_decode_as_the_reader_does(rows):
    """Table rows > packed words > four shards > gathered > decoded, against
    the decoder on the table rows themselves."""
    from vllm.model_executor.layers import deepseek_v41_engram_io as io

    generator = torch.Generator().manual_seed(rows)
    codes = torch.randint(0, 256, (rows * 24, 128), dtype=torch.uint8, generator=generator)
    scales = torch.randint(110, 130, (rows * 24, 8), dtype=torch.uint8, generator=generator)
    table = io.pack_mxfp4_rows(codes, scales)
    packed = table.view(torch.int32).view(rows, -1)
    field = h.TensorField("engram_rows", (h.ENGRAM_ROW_WORDS,), torch.int32)
    arrived = torch.cat([shard(r, "engram_rows", packed, field) for r in range(4)])
    handed = object.__new__(io.HandedEngram)
    handed.codec, handed.channel, handed._rows = "mxfp4", 1, None
    handed.payload = io._PromptPayload(dma=False, unpack=False)
    handed.hand(arrived.view(rows, h.ENGRAM_ROW_WORDS))
    want = io.dequantize_mxfp4_rows(table, torch.float16).view(rows, 6144)
    assert torch.equal(handed.lookup(1, rows), want)
    with pytest.raises(RuntimeError, match="was handed"):
        handed.lookup(1, rows)  # each step's rows are read once
