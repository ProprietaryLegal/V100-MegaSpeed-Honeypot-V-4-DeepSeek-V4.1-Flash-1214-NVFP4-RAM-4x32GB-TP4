# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PACKED on CPU: who gets the packed keys, what score() hands to its kernel, and that a step picks today's keys.

The kernel is stood in for by its contract (index_packed.cu): whole lines of 64 scores a row, zeros from the last live key on. The kernel itself was
compared on the CPU and on a card."""

import ctypes as ct
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.model_executor.kernels import v41_index_push
from vllm.model_executor.kernels.v41_index_packed import KNOB, MAX_KEYS, PIECE, IndexPacked, attach
from vllm.models.deepseek_v41 import attention_ops, index_fuse

VALUE = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def packed_keys(n: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(n)
    return torch.cat([torch.randint(0, 256, (n, 64), generator=g), torch.randint(118, 126, (n, 4), generator=g)], 1).to(torch.uint8)


def unpacked(keys: torch.Tensor) -> torch.Tensor:
    codes = torch.stack([keys[:, :64] & 15, keys[:, :64] >> 4], 2).view(-1, 128).long()
    scale = torch.pow(2.0, keys[:, 64:].float() - 127).repeat_interleave(32, 1)
    return (torch.where(codes > 7, -1.0, 1.0) * VALUE[codes & 7] * scale).half()


def scores(q: torch.Tensor, weights: torch.Tensor, keys: torch.Tensor, live: int) -> torch.Tensor:
    s = (q.float() @ keys.float().T).half().clamp_(min=0)
    s = (s * weights[:, :, None]).sum(1, dtype=torch.float32).half()
    s[:, live:] = 0
    return s


def at(pointer: int, shape: tuple[int, ...], kind) -> np.ndarray:
    size = int(np.prod(shape)) * np.dtype(kind).itemsize
    return np.frombuffer((ct.c_char * size).from_address(pointer), kind).reshape(shape)


class Kernel:
    def __init__(self) -> None:
        self.asked: list[tuple[int, int, int, int]] = []

    def __call__(self, out, stride, q, weights, keys, rows, width, live, stream) -> int:
        self.asked.append((rows, width, live, stride))
        assert stride % 64 == 0 and stride - width in range(64)
        view = [torch.from_numpy(at(p, s, k).copy()) for p, s, k in ((q, (rows, 8, 128), np.float16), (weights, (rows, 8), np.float16), (keys, (live, 68), np.uint8))]
        made = at(out, (rows, stride), np.float16)
        made[:] = 0
        made[:, :live] = scores(view[0], view[1], unpacked(view[2]), live).numpy()
        return 0


@pytest.fixture
def packed(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    it = IndexPacked.__new__(IndexPacked)
    it._partial = Kernel()
    return it


@pytest.mark.parametrize(("rows", "width", "live"), [(1, 8192, 8192), (PIECE, 8193, 8190), (PIECE + 5, 8250, 8250), (2 * PIECE + 1, 8256, 1)])
def test_score_is_todays_partial(packed, rows, width, live):
    g = torch.Generator().manual_seed(rows)
    keys = packed_keys(width)
    q, weights = (torch.randn(rows, 8, 128, generator=g) * 0.1).half(), torch.rand(rows, 8, generator=g).half()
    room = torch.full((rows + 1, width), float("nan"), dtype=torch.float16)
    packed.score(room[:rows], q, weights, keys, live)
    assert torch.equal(room[:rows], scores(q, weights, unpacked(keys), live))
    assert room[rows].isnan().all()
    assert [n for n, *_ in packed._partial.asked] == [min(PIECE, rows - a) for a in range(0, rows, PIECE)]


def test_which_keys_it_takes(packed):
    keys = torch.empty(MAX_KEYS + 8, 68, dtype=torch.uint8, device="meta")
    assert packed.takes(keys, 8192) and packed.takes(keys, MAX_KEYS)
    assert not packed.takes(keys, 8191) and not packed.takes(keys, MAX_KEYS + 1)
    assert not packed.takes(keys[:9000], 9001)  # a table shorter than the step looks at
    assert not packed.takes(keys[::2], 9000) and not packed.takes(torch.empty(9000, 128, dtype=torch.float16, device="meta"), 9000)


@pytest.mark.parametrize("live", [9001, 8000])
def test_a_step_hands_over_the_stored_keys_and_picks_the_same(monkeypatch, packed, live):
    """select_packed_positions itself: with the switch no FP16 copy is made from 8,192 keys on, and below that the copy stays."""
    rows, keys = 40, packed_keys(9100)
    g = torch.Generator().manual_seed(live)
    q, weights = (torch.randn(rows, 8, 128, generator=g) * 0.1).half(), torch.rand(rows, 8, generator=g).half()
    positions, valid = torch.arange(live - rows, live), torch.ones(rows, dtype=torch.bool)
    copies = []

    class Unpack:
        def __getitem__(self, grid):
            def go(keys, positions, out, *rest, **more):
                copies.append(len(out))
                out.copy_(unpacked(keys[: len(out)]))
            return go

    def topk(out, s, positions, valid, ratio, k):
        for r in range(len(out)):
            out[r] = s[r, : int(positions[r]) + 1].float().sort(descending=True, stable=True).indices[:k].sort().values.int()

    def today(out, q, weights, keys, live):
        assert keys.dtype == torch.float16
        out.copy_(scores(q, weights, keys, live))

    push = SimpleNamespace(packed=packed, long=None, place=None, check=False, takes=lambda *a: False)
    monkeypatch.setattr(attention_ops, "_unpack_index_keys", Unpack())
    monkeypatch.setattr(attention_ops, "_INDEX_FUSE", index_fuse.Fuse("ilp4", 2, 64 << 20, today))
    monkeypatch.setattr(attention_ops, "_SCORE_PREFILL", False)
    monkeypatch.setattr(attention_ops, "_SCORE_PAIRS", False)
    monkeypatch.setattr("vllm.models.deepseek_v41.index_topk.index_topk", topk)
    monkeypatch.setattr(v41_index_push, "_ACTIVE", push)
    monkeypatch.setattr(envs, "VLLM_V41_INDEX_TWO", False, raising=False)
    found = {}
    for on in (False, True):
        monkeypatch.setattr(envs, "VLLM_V41_INDEX_PACKED", on, raising=False)
        found[on] = attention_ops.select_packed_positions(q, weights, keys, positions, valid, 1, lambda t: t * 1)
    assert torch.equal(found[False], found[True]) and found[True].shape == (rows, 512)
    assert copies == ([live] if live >= 8192 else [live, live])
    assert [a[1:3] for a in packed._partial.asked] == ([(live, live)] if live >= 8192 else [])


def test_check_mode_compares_with_the_unpacked_copy(monkeypatch, packed):
    keys, rows = packed_keys(8300), 32
    g = torch.Generator().manual_seed(1)
    q, weights = (torch.randn(rows, 8, 128, generator=g) * 0.1).half(), torch.rand(rows, 8, generator=g).half()
    seen = {}
    monkeypatch.setattr(attention_ops, "_INDEX_FUSE", index_fuse.Fuse("ilp4", 2, 64 << 20, lambda out, q, w, k, live: out.copy_(scores(q, w, k, live))))
    monkeypatch.setattr(attention_ops, "_SCORE_PREFILL", False)
    monkeypatch.setattr(attention_ops, "_SCORE_PAIRS", False)
    monkeypatch.setattr(attention_ops, "unpack_index_keys", lambda keys, last: seen.setdefault("copy", (int(last[0]), unpacked(keys)))[1])
    monkeypatch.setattr(attention_ops.index_fuse, "select", lambda *a, **k: seen.update(k))
    monkeypatch.setattr(v41_index_push, "_ACTIVE", SimpleNamespace(packed=packed))
    attention_ops._select_fused(q, weights, keys, 8290, None, None, 1, None, 512)
    out = torch.empty(rows, 8300, dtype=torch.float16)
    seen["today_scorer"](out, q, weights, keys, 8290)
    assert torch.equal(out, scores(q, weights, unpacked(keys), 8290)) and seen["copy"][0] == 8289 and not packed._partial.asked
    assert seen["scorer"] == packed.score


def test_it_refuses_another_order_of_heads(monkeypatch):
    monkeypatch.setenv(index_fuse.KNOB, "ilp2")
    with pytest.raises(ValueError, match=f"{KNOB} needs {index_fuse.KNOB}=ilp4"):
        attach(SimpleNamespace())


def test_it_needs_the_push(monkeypatch):
    for name, value in dict(INDEX_PUSH="0", INDEX_LONG="0", INDEX_TWO=False, INDEX_PACKED=True).items():
        monkeypatch.setattr(envs, f"VLLM_V41_{name}", value, raising=False)
    with pytest.raises(ValueError, match="VLLM_V41_INDEX_PACKED needs VLLM_V41_INDEX_PUSH"):
        v41_index_push.start(None, torch.device("cpu"))
