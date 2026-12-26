# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_CALL_ROOMS: a prompt step's dense multiplies give what they gave, in rooms of exactly their size that
are gone when the call returns. The kernels are stand-ins that check every shape they are handed; the card test is
tools/exl3_8card/kernels/test_call_rooms.py."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.model_executor.kernels import v41_few_rows
from vllm.model_executor.layers.quantization import gguf_dense_hmma as hmma, shared_prefill
from vllm.models.deepseek_v41 import dense_tm, fixed_blas, prompt_cache as pc, unpack16

ENGINE = Path(__file__).resolve().parents[2]
BITS = (4, 5, 6, 4, 8)
SCALES = {0: (32, torch.int32, 4), 1: (32, torch.int64, 8), 2: (16, torch.int64, 8), 3: (32, torch.int16, 2), 4: (32, torch.int32, 4)}
# (inputs, outputs, format, rows): the Engram projection, wq_b and wo_b at rows no FP16 program takes, a wo_a half,
# the shared expert's gate, and each other format once.
PACKED = (
    (6144, 6400, 1, 877), (6144, 6400, 1, 4092), (1280, 8192, 1, 65), (2048, 5120, 1, 200), (4096, 1024, 1, 893),
    (5120, 576, 1, 893), (5120, 1280, 4, 4092), (2560, 4096, 2, 300), (2560, 1536, 0, 300), (2560, 1536, 3, 300),
)


@pytest.fixture
def card(monkeypatch):
    state = NS(rooms=[], capturing=False, restored=[], on=True)

    def restore(weight, stats, codes, high, scale, fmt, k, n):
        group, kind, size = SCALES[fmt]
        assert weight.shape == (k, n // (4 if fmt == 4 else 8)) and weight.dtype == torch.int32
        assert stats.shape == (k // group, n) and stats.dtype == kind
        assert weight.is_contiguous() and stats.is_contiguous()
        if state.on:
            assert stats.untyped_storage().nbytes() == k // group * n * size
        weight.fill_(int(codes[0]) + fmt)
        weight[-1, -1] = 77
        stats.fill_(int(scale[0]))
        stats[-1, -1] = 55
        state.restored.append((k, n, fmt))

    def packed(out, rows, weight, stats, *rest):
        assert int(weight[-1, -1]) == 77 and int(stats[-1, -1]) == 55 and int(weight[0, 0]) != 0
        out.copy_(rows[:, :1] * int(weight[0, 0]) + int(stats[0, 0]))

    def unpack(out, matrices, fmt):
        assert out.dtype == torch.float16 and out.is_contiguous()
        out.zero_()
        out[:4] = float(sum(int(m[0][0]) for m in matrices))

    def multiply(x, w, out, *_, **__):
        out.copy_((x[:, :4].float() @ w[:4].float()).half())

    def call_room(*args, real=pc.call_room):
        room = real(*args)
        state.rooms.append((StorageWeakRef(room.untyped_storage()), room.untyped_storage().nbytes()))
        return room

    ops = dict(gguf_dense_restore_canonical_sm70_out=restore, gguf_affine_gemm_sm70_out=packed, gguf_lut4_gemm_sm70_out=packed)
    for name, op in ops.items():
        monkeypatch.setattr(torch.ops._C, name, op, raising=False)
    monkeypatch.setattr(unpack16, "ENABLED", True)
    monkeypatch.setattr(unpack16, "unpack", unpack)
    monkeypatch.setattr(fixed_blas, "multiply", multiply)
    monkeypatch.setattr(v41_few_rows, "form", lambda *_: None)
    monkeypatch.setattr(torch, "mm", lambda a, b, out=None: multiply(a, b, out))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: NS(cuda_stream=7))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.capturing)
    for name, value in dict(UNPACK=True, JOINED_BLAS=True, QKV_BLAS=True, MODE=pc.Mode.ALL, ENABLED=True, CALL_ROOMS=True, _loan=None, _scratches={}, call_room=call_room).items():
        monkeypatch.setattr(pc, name, value)
    monkeypatch.setattr(shared_prefill, "ENABLED", False)
    monkeypatch.setattr(hmma, "_workspaces", {})
    monkeypatch.setattr(hmma, "MIN_WORKSPACE_BYTES", dict(weight=6144 * 6400 // 8 * 4, stats=192 * 6400 * 8))
    return state


def planes(name):
    return tuple(torch.full((4,), name + part, dtype=torch.uint8) for part in range(3))


def rows(n, k):
    return torch.randn(n, k, generator=torch.Generator().manual_seed(n)).half()


def restored(k, n, fmt, count):
    out = torch.empty(count, n).half()
    codes, high, scale = planes(3)
    hmma.restore_and_apply(rows(count, k), codes, scale, high, fmt, n, out, 1, 1)
    return out


def both_ways(card, monkeypatch, work):
    """What the switch gives, against what serves without it."""
    said = {}
    for on in (False, True):
        monkeypatch.setattr(pc, "CALL_ROOMS", on)
        card.on = on
        hmma._workspaces.clear()
        pc._scratches.clear()
        card.rooms.clear()
        said[on] = work()
        assert bool(card.rooms) == on
    assert all(torch.equal(a, b) for a, b in zip(said[False], said[True], strict=True))


def nothing_stays(card):
    assert card.rooms and all(room.expired() for room, _ in card.rooms), "a room outlives its call"
    assert pc._scratches == {}
    assert all("weight" not in bank and "stats" not in bank for bank in hmma._workspaces.values())


@pytest.mark.parametrize("k,n,fmt,count", PACKED)
def test_the_packed_multiply(card, monkeypatch, k, n, fmt, count):
    both_ways(card, monkeypatch, lambda: [restored(k, n, fmt, count)])
    assert card.restored == [(k, n, fmt)] * 2
    group, _, size = SCALES[fmt]
    assert [size for _, size in card.rooms] == [k * n * (8 if fmt == 4 else 4) // 8, k // group * n * size]
    nothing_stays(card)


def projection(name, k, n, fmt):
    codes, high, scales = planes(name)
    p = NS(codes=codes, segment_high=high, stats=scales, segment_format=fmt, kernel=NS(config=NS(partition_weight_shape=(k, n))),
           logical_output_size=n, gguf_tm_k_ld=131072, gguf_tm_q_ld=2048)
    return NS(gguf_tm_projections=(p,))


@cache
def wo_a_module():
    """prefill_dense_blas without its frozen library, which needs CUDA."""
    path = Path(pc.__file__).with_name("prefill_dense_blas.py")
    text = path.read_text()
    for old, new in (("_ARTIFACT = _load_artifact()\n", "_ARTIFACT = None\n"), ("\ndirect_register_custom_op(\n", "\n(lambda **_: None)(\n")):
        assert text.count(old) == 1
        text = text.replace(old, new)
    module = ModuleType("vllm.models.deepseek_v41.prefill_dense_blas_rooms")
    module.__package__, module.__file__ = "vllm.models.deepseek_v41", str(path)
    sys.modules[module.__name__] = module
    exec(compile(text, str(path), "exec"), module.__dict__)  # noqa: S102 (our own file)
    return module


def unpacked(which):
    if which == "wq_b":
        x, out = rows(893, 1280), torch.empty(893, 8192).half()
        assert pc.pair(x, out, *planes(5), 1, 1280, 8192, None, None)
        return [out]
    if which == "wo_b":
        out = torch.empty(4092, 5120).half()
        codes, high, scale = planes(6)
        hmma.restore_and_apply(rows(4092, 2048), codes, scale, high, 1, 5120, out, 1, 1)
        return [out]
    if which == "wq_a|wkv":
        return list(pc.qkv(rows(1023, 5120), projection(7, 5120, 1280, 4), projection(8, 5120, 512, 4)))
    if which == "gate|up":
        return [pc.shared_joined(rows(893, 5120), projection(9, 5120, 576, 1), projection(10, 5120, 576, 1))]
    return [wo_a_module()._project(rows(893, 8192).view(893, 2, 4096), *planes(11), 131072, 2048)]


ROOMS = {"wq_b": 20.0, "wo_b": 20.0, "wq_a|wkv": 17.5, "gate|up": 11.25, "wo_a": 16.0}


def admit_wo_a(monkeypatch):
    monkeypatch.setattr(dense_tm, "WO_A_BATCHED_4K_ENABLED", False)
    monkeypatch.setattr(dense_tm, "takes_wo_a_blas", lambda output: True)
    monkeypatch.setattr(dense_tm, "takes_wo_a_place", lambda output: True)
    wo_a_module()
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))


@pytest.mark.parametrize("which", ROOMS)
def test_an_unpacked_matrix(card, monkeypatch, which):
    if which == "wo_a":
        admit_wo_a(monkeypatch)
    both_ways(card, monkeypatch, lambda: unpacked(which))
    assert card.restored == [] and [size / 2**20 for _, size in card.rooms] == [ROOMS[which]]
    nothing_stays(card)


@pytest.mark.parametrize("count", [4092, 4096, 893])
def test_the_room_behind_the_shared_experts_codes(card, monkeypatch, count):
    """shared_prefill unpacks into the bytes behind the codes: they are there where it runs, and only there."""
    k, n = 5120, 576

    def project(x, weight, stats, room, out):
        assert room.numel() >= weight.nbytes + 2 * k * n and room.data_ptr() == weight.data_ptr()
        behind = room[weight.nbytes : weight.nbytes + 2 * k * n]
        behind.fill_(1)
        assert int(weight[-1, -1]) == 77 and int(stats[-1, -1]) == 55
        out.copy_(x[:, :1] * int(weight[0, 0]))

    monkeypatch.setattr(shared_prefill, "ENABLED", True)
    monkeypatch.setattr(shared_prefill, "project", project)
    both_ways(card, monkeypatch, lambda: [restored(k, n, 1, count)])
    assert card.rooms[0][1] == k * n // 2 + (0 if count == 893 else 2 * k * n)
    nothing_stays(card)


def test_what_a_card_keeps(card, monkeypatch):
    """The bank of the first board at rest: 28.1 MiB less; what graphs of a few rows use stays, at one address."""
    kept = {}
    for on in (False, True):
        monkeypatch.setattr(pc, "CALL_ROOMS", on)
        hmma._workspaces.clear()
        kept[on] = hmma.workspace(torch.device("cpu"))
        assert hmma.workspace(torch.device("cpu")) is kept[on]
    small = {name: t.shape for name, t in kept[False].items() if name not in ("weight", "stats")}
    assert small == {name: t.shape for name, t in kept[True].items()}
    assert sum(t.nbytes for t in kept[False].values()) - sum(t.nbytes for t in kept[True].values()) == 28.125 * 2**20


def test_never_inside_a_graph(card):
    card.capturing = True
    with pytest.raises(RuntimeError, match="captured graph"):
        restored(6144, 6400, 1, 877)
    with pytest.raises(RuntimeError, match="captured graph"):
        pc._scratch(torch.device("cpu"), 5120, 1152)
    assert card.rooms == [] and card.restored == []
    card.capturing = False
    pc.CALL_ROOMS = False  # monkeypatch puts it back
    with pytest.raises(RuntimeError, match="CALL_ROOMS"):
        pc.call_room(torch.device("cpu"), (4,), torch.uint8)


def test_a_road_that_still_wants_the_bank_stops(card):
    with pytest.raises(KeyError):
        hmma.workspace(torch.device("cpu"))["weight"]


@pytest.mark.parametrize("few", [None, 1])
@pytest.mark.parametrize("which", ["wq_a|wkv", "gate|up", "wo_a"])
def test_the_result_is_asked_for_before_the_room(card, monkeypatch, which, few):
    """A result behind the room keeps the gap open where the room was: 20 MiB more of the card in a launch."""
    if which == "wo_a":
        admit_wo_a(monkeypatch)
    asked, ask, room = [], torch.Tensor.new_empty, pc.call_room
    monkeypatch.setattr(v41_few_rows, "form", lambda *_: few)
    monkeypatch.setattr(v41_few_rows, "multiply", lambda x, w, out, *_: out.zero_())
    monkeypatch.setattr(torch.Tensor, "new_empty", lambda self, *a, **k: asked.append("result") or ask(self, *a, **k))
    monkeypatch.setattr(pc, "call_room", lambda *a: asked.append("room") or room(*a))
    unpacked(which)
    assert asked == ["result", "room"]


KEPT = []
BROKEN = {
    "the codes' room a row short": (hmma, "_restore_rooms", "(code_bytes + more,)", "(code_bytes + more - 4 * n,)"),
    "the scales' room for the wrong group": (hmma, "_restore_rooms", "(stats_bytes,)", "(stats_bytes // 2,)"),
    "no bytes behind the codes": (hmma, "_restore_rooms", "2 * k * n if", "0 if"),
    "bytes behind the codes for every matrix": (hmma, "_restore_rooms", "2 * k * n if _takes_shared_prefill(rows, n, fmt) else 0", "2 * k * n"),
    "scales over the codes": (hmma, "_restore_rooms", "stats = scales[:stats_bytes]", "stats = room[:stats_bytes]"),
    "the room is kept": (pc, "_scratch", "return call_room(device, (k, n), torch.float16)", "KEPT.append(call_room(device, (k, n), torch.float16)); return KEPT[-1]"),
    "20 MiB for every matrix": (pc, "_scratch", "call_room(device, (k, n), torch.float16)", "call_room(device, (10 << 20,), torch.float16)[: k * n].view(k, n)"),
    "gate and up's room before their result": (pc, "shared_joined", "both = rows.new_empty((have, 2 * _SHARED_N))  # before the room: call_room\n", "early = _scratch(rows.device, _SHARED_K, 2 * _SHARED_N); both = rows.new_empty((have, 2 * _SHARED_N))\n"),
    "wq_a and wkv's room before their result": (pc, "qkv", "both = x.new_empty((x.shape[0], sum(_QKV_NS)))  # before the room: call_room\n    weight = _scratch(x.device, _QKV_K, sum(_QKV_NS))\n", "weight = _scratch(x.device, _QKV_K, sum(_QKV_NS))\n    both = x.new_empty((x.shape[0], sum(_QKV_NS)))\n"),
    "the columns' room kept wide": (pc, "_scratch", "call_room(device, (k, n), torch.float16)", "call_room(device, (k, 2 * n), torch.float16)[:, :n]"),
}


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_build_is_found(card, monkeypatch, name):
    module, function, old, new = BROKEN[name]
    text = inspect.getsource(getattr(module, function))
    assert text.count(old) == 1
    space = dict(vars(module), KEPT=KEPT)
    recorded = pc.call_room
    space["call_room"] = recorded
    exec(text.replace(old, new), space)
    monkeypatch.setattr(module, function, space[function])
    found = []

    def attempt(check, *args):
        with pytest.MonkeyPatch.context() as patch:
            card.restored.clear()
            try:
                check(card, patch, *args)
            except (AssertionError, RuntimeError) as error:
                found.append(repr(error)[:60])

    for shape in ((6144, 6400, 1, 877), (5120, 576, 1, 893)):
        attempt(test_the_packed_multiply, *shape)
    attempt(test_the_room_behind_the_shared_experts_codes, 4092)
    for which in ROOMS:
        attempt(test_an_unpacked_matrix, which)
    for which in ("wq_a|wkv", "gate|up"):
        attempt(test_the_result_is_asked_for_before_the_room, which, None)
    KEPT.clear()
    assert found, f"nobody noticed: {name}"


@pytest.mark.parametrize("settings,error", [
    ({}, "requires VLLM_V41_UNPACK16=1"),
    ({"VLLM_V41_UNPACK16": "1", "VLLM_V41_PROMPT_CACHE": "1"}, "PROMPT_CACHE=0, 3 or 4"),
    ({"VLLM_V41_UNPACK16": "1", "VLLM_V41_PROMPT_CACHE": "2"}, "PROMPT_CACHE=0, 3 or 4"),
    ({"VLLM_V41_UNPACK16": "1", "VLLM_V41_PROMPT_CACHE": "3"}, None),
])
def test_what_it_goes_with(settings, error):
    clean = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_V41_") or k == "VLLM_V41_MHC_LIB"}
    code = "from vllm.models.deepseek_v41 import prompt_cache as pc; assert pc.CALL_ROOMS"
    run = subprocess.run([sys.executable, "-B", "-c", code], env=clean | settings | {"VLLM_V41_CALL_ROOMS": "1"}, cwd=ENGINE, capture_output=True, text=True)
    assert (run.returncode == 0) == (error is None), run.stderr[-600:]
    assert error is None or error in run.stderr


def test_off_by_default():
    clean = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_V41_")}
    code = "from vllm import envs; assert envs.VLLM_V41_CALL_ROOMS is False"
    assert subprocess.run([sys.executable, "-B", "-c", code], env=clean, cwd=ENGINE).returncode == 0
