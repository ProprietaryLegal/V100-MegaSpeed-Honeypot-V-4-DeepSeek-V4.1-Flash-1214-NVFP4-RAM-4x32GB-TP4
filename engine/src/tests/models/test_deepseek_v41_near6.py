# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_NEAR6 in the attention's own forward: what reaches the launch, what no longer runs, and which steps keep their launches.
No card. The launch's bytes are in tests/v41_cut/test_v41_near6.py."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41near6_bind as bind
from vllm.models.deepseek_v41 import model, six_rows

spec = importlib.util.spec_from_file_location("skip_keys", Path(__file__).with_name("test_deepseek_v41_skip_keys.py"))
skip_keys = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skip_keys)
OLD = {"prepare", "attend_paged_latents", "insert_window_ring", "insert_latents"}


@pytest.fixture
def layer(monkeypatch):
    """Layer 0 (its window in the manager's pages) or 1 (in a ring) for six rows in a graph, with recorders for its kernels."""

    def make(*, on=True, turn=True, rows=6, capturing=True, ring=True, ratio=0, floor=0, eps=bind.EPS):
        monkeypatch.setenv("VLLM_V41_NEAR6", str(int(on)))
        monkeypatch.setenv("VLLM_V41_TURN_ATTEND6", str(int(turn)))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        a, _, _ = skip_keys.attention(monkeypatch, ring=ring, norm_rows=False, ratio=ratio)
        a.order, a.got = [], []
        for name in ("compressor", "indexer"):
            del a.__dict__[name]
        a.__dict__.update(groups=2, kv_norm=NS(weight=torch.ones(512), eps=eps), attn_sink=torch.zeros(2), anchor_ring=False)
        a.shared.angles, a.shared.floor = torch.arange(2 * 4096 * 64.0).view(2, 4096, 64), floor
        a.shared.step_angles = lambda compressed: a.shared.angles[int(bool(compressed))]
        a.shared.metadata.block_table = torch.zeros(1, 8, dtype=torch.int32)
        if not ring:
            a.window_cache.kv_cache = torch.zeros(3, 16, 512).half()
        monkeypatch.setattr(model, "FUSE_ATTN_PREP", True)
        monkeypatch.setattr(model.V41Attention, "_prep_fused", lambda self, n, q, k, *_: a.order.append("prepare") or (self.wq_b(q).view(n, 2, 512), k))
        monkeypatch.setattr(model.V41Attention, "_project_quantized", lambda self, y, local_wo=False: a.order.append("project") or y)
        for name in ("attend_paged_latents", "insert_window_ring", "insert_latents"):
            old = getattr(model, name)
            monkeypatch.setattr(model, name, lambda *g, _old=old, _name=name, **k: a.order.append(_name) or _old(*g, **k))

        def near6(*given):
            a.order.append("near6")
            a.got.append(given)
            return torch.full((rows, 16, 512), 3.0, dtype=torch.half)

        monkeypatch.setattr(bind, "near6", near6)
        a.x, a.positions = torch.randn(rows, 8, generator=torch.Generator().manual_seed(1)).half(), torch.arange(100, 100 + rows)
        a.out = a.forward(a.x, a.positions, None)
        return a

    return make


@pytest.mark.parametrize("turn", [True, False], ids=["beside TURN_ATTEND6", "alone"])
@pytest.mark.parametrize("ring", [True, False], ids=["ring", "pages"])
def test_the_launch_gets_what_the_projections_wrote(layer, ring, turn):
    a = layer(ring=ring, turn=turn)
    ((high, low, norm, positions, valid, angles, before, sink),) = a.got
    assert torch.equal(high, (a.x * 2).repeat(1, 128).view(6, 2, 512)) and torch.equal(low, a.x + 1)  # wq_b's queries; wkv's rows before their norm
    assert norm is a.kv_norm.weight and positions is a.positions and valid.all() and sink is a.attn_sink
    assert torch.equal(angles, a.shared.angles[0, :6])  # the window's base, not the compressed one's
    if ring:
        assert before is a.window_ring
    else:
        assert before.cache is a.window_cache.kv_cache and before.table is a.shared.metadata.block_table
    assert a.order == ["near6", "project"] and (a.out == 3).all()


@pytest.mark.parametrize("how", [dict(on=False), dict(capturing=False), dict(rows=12), dict(floor=4)], ids=["off", "no graph", "twelve rows", "dead rows"])
@pytest.mark.parametrize("ring", [True, False], ids=["ring", "pages"])
def test_the_ordinary_launches_stay(layer, ring, how):
    a = layer(ring=ring, **how)
    assert not a.got and {"prepare", "attend_paged_latents"} <= set(a.order)


def test_a_layer_that_picks_keys_is_not_taken(monkeypatch):
    monkeypatch.setenv("VLLM_V41_NEAR6", "1")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert [six_rows.near(NS(ratio=r, shared=NS(floor=0)), 6) for r in (0, 1, 2)] == [True, False, False]


@pytest.mark.parametrize("lost", ["norm", "angles", "pages"])
def test_what_the_launch_cannot_do_without_stops(layer, lost):
    a = layer(ring=False)
    if lost == "norm":
        a.kv_norm.eps = 1e-6
    elif lost == "angles":
        a.shared.step_angles = lambda compressed: None
    else:
        a.shared.metadata.block_size = 32
    with pytest.raises(RuntimeError, match="VLLM_V41_NEAR6"):
        a.forward(a.x, a.positions, None)


@pytest.mark.parametrize("off", six_rows._NEAR_NEEDS)
def test_it_needs_the_launches_it_replaces(monkeypatch, off):
    for name in ("VLLM_V41_NEAR6", *six_rows._NEAR_NEEDS):
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(off, "0")
    with pytest.raises(ValueError, match=f"VLLM_V41_NEAR6 needs {off}"):
        six_rows.prepare(torch.device("cpu"))


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("VLLM_V41_NEAR6", raising=False)
    from vllm import envs

    assert envs.VLLM_V41_NEAR6 is False
