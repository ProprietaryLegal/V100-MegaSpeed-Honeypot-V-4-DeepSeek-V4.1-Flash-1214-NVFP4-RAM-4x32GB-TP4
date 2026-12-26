# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_NORM_ONE: which rows take the one launch, what reaches its library, and the two places that hand it the
window's rows. No card; the bytes were compared on SM70."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import model, norm_one


class OnCard(torch.Tensor):
    is_cuda = True


def rows_of(rows, width, dtype=torch.float16):
    return torch.randn(rows, width).to(dtype).as_subclass(OnCard)


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def entry(*given):
        calls.append(given)
        return 0

    monkeypatch.setattr(norm_one, "ON", True)
    monkeypatch.setattr(norm_one, "_library", lambda: NS(v41pf25_norm=entry))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: NS(cuda_stream=99))
    return calls


@pytest.mark.parametrize("rows,width", [(16, 1280), (893, 1280), (1023, 512), (4096, 128)])
def test_a_norm_is_one_launch(seen, rows, width):
    norm, x = model.V41Norm(width), rows_of(rows, width)
    before = x.clone()
    out = norm(x)
    assert seen == [(x.data_ptr(), norm.weight.data_ptr(), None, out.data_ptr(), width, rows, 99)]
    assert out.shape == x.shape and out.dtype == torch.float16 and out.data_ptr() != x.data_ptr() and torch.equal(x, before)


@pytest.mark.parametrize(
    "x",
    [rows_of(15, 1280), rows_of(7, 512), rows_of(4097, 512), rows_of(64, 5120), rows_of(64, 512, torch.float32), rows_of(64, 1024)[:, ::2], torch.zeros(64, 512).half()],
)  # fmt: skip
def test_other_rows_keep_todays_launches(seen, x):
    norm = model.V41Norm(x.shape[1])
    norm.weight.data.copy_(torch.rand(x.shape[1]))
    values = x.as_subclass(torch.Tensor).float()
    want = (values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-20) * norm.weight).to(x.dtype)
    assert torch.equal(norm(x).as_subclass(torch.Tensor), want) and not seen


def test_another_epsilon_is_not_the_librarys(seen):
    norm = model.V41Norm(512, eps=1e-6)
    norm.weight.data.fill_(1)
    norm(rows_of(64, 512))
    assert not seen


def test_off_nothing_reaches_it(seen, monkeypatch):
    monkeypatch.setattr(norm_one, "ON", False)
    norm = model.V41Norm(512)
    norm.weight.data.fill_(1)
    norm(rows_of(64, 512))
    assert not seen


def attention(angles, wkv=None):
    a = object.__new__(model.V41Attention)
    torch.nn.Module.__init__(a)
    a.heads, a.ratio = 2, 2
    a.kv_norm, a.q_norm = model.V41Norm(512), model.V41Norm(1280)
    a.shared = NS(step_angles=lambda ratio: angles)
    a.wq_b = lambda q: torch.zeros(len(q), 1024).half()
    a.wkv, a.wq_a = wkv, lambda x: rows_of(len(x), 1280)
    return a


def test_a_turns_window_is_one_launch(seen, monkeypatch):
    monkeypatch.setattr(model, "attn_prep", lambda *a: None)
    monkeypatch.setattr(model, "turn", lambda x, angles: x)
    angles, kv = torch.zeros(4096, 64), rows_of(893, 512)
    a = attention(angles)
    _, window = a._prep_fused(893, torch.zeros(893, 1280).half(), kv, torch.arange(893), None)
    assert seen == [(kv.data_ptr(), a.kv_norm.weight.data_ptr(), angles.data_ptr(), window.data_ptr(), 512, 893, 99)]


@pytest.mark.parametrize("rank", [0, 3])
def test_a_chunks_window_turns_by_its_own_rows(seen, monkeypatch, rank):
    # A card's quarter of 4,092 rows begins at row 1,023 * rank: so must the angles it is turned by.
    part = slice(1023 * rank, 1023 * (rank + 1))
    monkeypatch.setattr(model._PrefillRows, "split", classmethod(lambda cls, n: NS(part=part, gather=lambda x: x)))
    monkeypatch.setattr(model.dense_tm, "fused", lambda *a: None)
    angles, kv = torch.zeros(4096, 64), rows_of(1023, 512)
    a = attention(angles, wkv=lambda x: kv)
    none, window = a._window_rows(torch.zeros(4092, 8), torch.arange(4092), None, window_only=True)
    assert none is None
    assert seen == [(kv.data_ptr(), a.kv_norm.weight.data_ptr(), angles[part].data_ptr(), window.data_ptr(), 512, 1023, 99)]
    seen.clear()
    query, _ = a._window_rows(torch.zeros(4092, 8), torch.arange(4092), None)
    assert [(c[2] is None, c[4], c[5]) for c in seen] == [(False, 512, 1023), (True, 1280, 1023)] and query.shape == (1023, 1280)


def test_without_a_steps_angles_the_window_keeps_todays_way(seen, monkeypatch):
    did = []
    monkeypatch.setattr(model, "attn_prep", lambda *a: None)
    monkeypatch.setattr(model, "apply_rope", lambda x, positions, table: did.append(tuple(x.shape)) or x)
    monkeypatch.setattr(model, "attention_qdq", lambda x: x)
    attention(None)._prep_fused(893, torch.zeros(893, 1280).half(), rows_of(893, 512), torch.arange(893), None)
    assert did == [(893, 2, 512), (893, 512)]
    assert [(c[2] is None, c[4]) for c in seen] == [(True, 512)]  # its norm alone


@pytest.mark.parametrize("angles", [torch.zeros(63, 64), torch.zeros(64, 32), torch.zeros(64, 64).half(), torch.zeros(64, 128)[:, ::2]])
def test_wrong_angles_stop(seen, angles):
    with pytest.raises(ValueError, match="VLLM_V41_NORM_ONE"):
        norm_one.window(rows_of(64, 512), torch.ones(512), angles)
    assert not seen


def test_a_wrong_weight_and_a_failed_launch_stop(seen, monkeypatch):
    with pytest.raises(ValueError, match="1280 FP32 weights"):
        norm_one.rms(rows_of(64, 1280), torch.ones(512))
    monkeypatch.setattr(norm_one, "_library", lambda: NS(v41pf25_norm=lambda *a: 1))
    with pytest.raises(RuntimeError, match="failed with CUDA 1"):
        norm_one.rms(rows_of(64, 512), torch.ones(512))


def test_another_pytorch_is_refused_at_boot(monkeypatch):
    monkeypatch.setattr(torch, "__version__", "2.11.0")
    with pytest.raises(RuntimeError, match="order of PyTorch 2.10"):
        norm_one.prepare()


def test_a_library_that_is_not_the_named_one_is_refused(monkeypatch, tmp_path):
    lib = tmp_path / "v41pf25_norm.so"
    lib.write_bytes(b"other")
    lib.with_suffix(".sha256").write_text("0" * 64)
    monkeypatch.setattr(norm_one, "_LIBRARY", lib)
    norm_one._library.cache_clear()
    with pytest.raises(RuntimeError, match="not the library"):
        norm_one._library()
