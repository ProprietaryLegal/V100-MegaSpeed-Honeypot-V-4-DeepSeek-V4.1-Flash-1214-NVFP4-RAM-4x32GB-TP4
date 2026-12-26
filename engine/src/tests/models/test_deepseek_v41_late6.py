# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LATE6 in a round's graph: which settle leaves its coefficients to the launch behind it, who takes them, and that nobody can read
them before. No card. The bytes are in tests/v41_cut/test_v41_late6.py."""

import hashlib
from types import SimpleNamespace as NS

import pytest
import torch

from vllm import envs
from vllm.model_executor.kernels import v41choose6_bind as choose
from vllm.model_executor.kernels import v41late6_bind as bind
from vllm.model_executor.kernels import v41slims_bind as slims
from vllm.model_executor.kernels import v41turn6_bind as turn
from vllm.models.deepseek_v41 import six_rows

CPU, F16, PEERS = torch.device("cpu"), torch.half, (4096, 8192, 12288, 16384)
OLD = NS(choose6_work=lambda: 16)  # a library without a settle


@pytest.fixture
def seen(monkeypatch):
    """What each library entry was given, by address, on a card that records a graph."""
    calls = []

    def entry(name, count):
        def call(*given):
            at = next(a for a in given if hasattr(a, "_length_") and len(a) == count)
            calls.append((name, [at[i] for i in range(count)], given))
            return 0

        return call

    lib = NS(settle6=entry("settle", 11), choose6=entry("choose", 14), turn6=entry("turn", 20), choose6_work=lambda: 6 * 384 * 8 + 16)
    for name in ("SETTLE6", "SLIM_SETTLE6", "CHOOSE6", "TURN_ATTEND6", "LATE6"):
        monkeypatch.setenv(f"VLLM_V41_{name}", "1")
    monkeypatch.setattr(bind, "library", lambda: lib)
    monkeypatch.setattr(slims, "settle6", lambda *given: calls.append(("today", None, given)))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: NS(cuda_stream=None))
    monkeypatch.setattr(six_rows, "_work", (torch.zeros(6, 20, 26), torch.zeros(3, dtype=torch.int32)))
    monkeypatch.setattr(six_rows, "_choosing", choose.new_work(lib, CPU))
    monkeypatch.setattr(six_rows, "_turning", turn.new_work(CPU))
    monkeypatch.setattr(six_rows, "_late", None)
    return calls


def settle(projection, **how):
    given = [torch.zeros(6, 4, 5120), torch.zeros(6, 4), torch.zeros(6, 4, 4), torch.zeros(6, 4), torch.ones(5120), torch.zeros(24, 20480), torch.zeros(3), torch.zeros(24)]
    residual, *rest = given
    return given, six_rows.settle(NS(peers=PEERS, rank=2, device=CPU), residual, projection, *rest, **how)


def x() -> torch.Tensor:
    return torch.zeros(6, 5120, dtype=F16)


def router():
    ffn = NS(scale=1.5, gate=NS(temperature=1.0, weight=torch.zeros(384, 5120, dtype=torch.bfloat16), bias=torch.zeros(384)), live=None, experts=NS(top_k=6), expert_topp=None)
    return six_rows.choose(ffn, x())


def attention():
    store = NS(hot={20: torch.zeros(4096, 288, dtype=torch.uint8)}, direct_decode=True)
    a = NS(kv_norm=NS(eps=turn.EPS, weight=torch.ones(512)), attn_sink=torch.zeros(16))
    arguments = {"packed": (store, 20), "window_ring": torch.zeros(256, 512, dtype=F16), "topk": torch.zeros(6, 512, dtype=torch.int32), "ratio": 2}
    return six_rows.turn_and_attend(
        a, torch.zeros(6, 16, 512, dtype=F16), torch.zeros(6, 512, dtype=F16), torch.arange(6), torch.ones(6, dtype=torch.bool), torch.zeros(6, 64), arguments
    )


def test_after_the_attention_the_router_takes_the_rest(seen, monkeypatch):
    monkeypatch.setattr("vllm.models.deepseek_v41.expert_topp.active_rule", lambda *a: None)
    part = x()
    (residual, post, comb, collapse, norm, fn, scale, base), (out, mix) = settle(part)
    router()
    (first, at, given), (second, to, _) = seen
    sums, arrived = six_rows._work
    assert (first, second) == ("settle", "choose") and given[0] == 2 and list(given[1]) == list(PEERS) and given[3] == bind.WAIT_NS
    assert at == [part.data_ptr(), None, *(t.data_ptr() for t in (residual, post, comb, fn, collapse, norm, out, sums, arrived))]
    assert to[8:] == [t.data_ptr() for t in (sums, scale, base, *mix)] and [t.shape for t in mix] == [(6, 4), (6, 4), (6, 4, 4)]
    six_rows.nothing_left("the end")


@pytest.mark.parametrize("sent", [False, True])
def test_after_the_experts_the_attention_takes_the_rest(seen, sent):
    shared, routed, order = x(), x(), []
    rows = six_rows.UnsentRows(NS(send=lambda *given: order.append((len(seen), given))), shared) if sent else six_rows.SummedRows(routed, shared)
    (*_, scale, base), (_, mix) = settle(rows, turns=True)
    out, own = attention()
    (first, at, _), (second, to, _) = seen
    assert (first, second) == ("settle", "turn") and out.shape == (6, 16, 512) and own.shape == (6, 512)
    assert at[:2] == ([None, None] if sent else [shared.data_ptr(), routed.data_ptr()])
    assert not sent or order == [(0, (PEERS, 2, shared))]  # sent before the settle
    assert to[14:] == [t.data_ptr() for t in (six_rows._work[0], scale, base, *mix)]


def test_where_turn6_does_not_follow_the_settle_is_todays(seen):
    settle(six_rows.SummedRows(x(), x()))
    assert [name for name, *_ in seen] == ["today"] and six_rows._late is None


def test_six_routes_go_to_todays_settle(seen):
    settle(six_rows.RoutedRows(torch.zeros(36, 5120, dtype=F16), torch.zeros(6, 6), x()), turns=True)
    assert [name for name, *_ in seen] == ["today"] and six_rows._late is None


def test_nobody_reads_what_nobody_has_made(seen):
    settle(x())
    with pytest.raises(RuntimeError, match="before a layer's end"):
        six_rows.nothing_left("a layer's end")
    with pytest.raises(RuntimeError, match="before the next settle"):
        settle(six_rows.SummedRows(x(), x()), turns=True)
    assert [name for name, *_ in seen] == ["settle"]


def test_off_is_todays(seen, monkeypatch):
    monkeypatch.setenv("VLLM_V41_LATE6", "0")
    settle(x())
    settle(six_rows.SummedRows(x(), x()), turns=True)
    assert [name for name, *_ in seen] == ["today", "today"] and six_rows._late is None and six_rows._host() is None


def test_a_launch_of_another_build_refuses_the_rest():
    late = bind.Late(torch.zeros(6, 20, 26), torch.zeros(3), torch.zeros(24), bind.Mix(torch.zeros(6, 4), torch.zeros(6, 4), torch.zeros(6, 4, 4)))
    with pytest.raises(ValueError, match="no block"):
        choose.choose6(x(), torch.zeros(384, 5120, dtype=torch.bfloat16), torch.zeros(384), None, torch.zeros(16, dtype=torch.uint8), OLD, late=late)


def test_it_needs_the_launches_that_take_the_rest(monkeypatch):
    for name in ("SETTLE6", "SLIM_SETTLE6", "TURN_ATTEND6"):
        monkeypatch.setenv(f"VLLM_V41_{name}", "0")
    monkeypatch.setenv("VLLM_V41_LATE6", "1")
    assert envs.VLLM_V41_LATE6
    with pytest.raises(ValueError, match="VLLM_V41_LATE6 needs VLLM_V41_SLIM_SETTLE6"):
        six_rows.prepare(torch.device("cuda", 0))


def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path):
    (tmp_path / "v41late6.so").write_bytes(b"not what was built")
    (tmp_path / "v41late6.sha256").write_text("0" * 64)
    monkeypatch.setattr(bind, "__file__", str(tmp_path / "v41late6_bind.py"))
    bind.library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        bind.library()


@pytest.mark.parametrize(("on", "name"), [("0", "v41late6"), ("1", "v41unit6")])
def test_unit6_is_another_library_of_the_same_launches(on, name, monkeypatch, tmp_path):
    monkeypatch.setenv("VLLM_V41_UNIT6", on)
    (tmp_path / f"{name}.so").write_bytes(b"built")
    (tmp_path / f"{name}.sha256").write_text(hashlib.sha256(b"built").hexdigest())
    monkeypatch.setattr(bind, "__file__", str(tmp_path / "v41late6_bind.py"))
    monkeypatch.setattr(bind, "load", lambda path: path.name)
    bind.library.cache_clear()
    assert bind.library() == f"{name}.so"
    bind.library.cache_clear()


def test_unit6_alone_stops_the_boot(monkeypatch):
    monkeypatch.setenv("VLLM_V41_UNIT6", "1")
    monkeypatch.setenv("VLLM_V41_LATE6", "0")
    with pytest.raises(ValueError, match="VLLM_V41_UNIT6 needs VLLM_V41_LATE6"):
        six_rows.prepare(torch.device("cuda", 0))
