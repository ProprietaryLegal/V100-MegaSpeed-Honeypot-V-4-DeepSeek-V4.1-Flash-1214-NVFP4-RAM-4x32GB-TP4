# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_READ_AHEAD without a card: what the setting says, which pieces of a matrix a launch reads for the next one, and that a launch without such
blocks gets no plan. That no word changes and what it is worth: tests/v41ram/test_ahead.py, on a card."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41ahead, v41split_bind
from vllm.model_executor.kernels.v41ahead import Read, parse
from vllm.models.deepseek_v41 import six_rows

SWITCH, MIB = "VLLM_V41_RAM_READ_AHEAD", 1 << 20


@pytest.mark.parametrize(
    "text,wanted",
    [("", {}), ("wq_b=4@4", {"wq_b": Read(4, 4)}), ("wo_a=3@7,wq_b=5@0", {"wo_a": Read(3, 7), "wq_b": Read(5, 0)}), ("wo_a=6@20", {"wo_a": Read(6, 20)})],
)
def test_the_setting(text, wanted):
    assert parse(text) == wanted


@pytest.mark.parametrize(
    "text",
    ["wq_b", "wq_b=", "wq_b=4", "wq_b=4@", "wq_b=@4", "wq_b=0@4", "wq_b=7@4", "wq_b=4@21", "wo_b=2@4", "gate=2@4", "wq_b=1@4,wq_b=2@4", "wq_b=4@4,", ",wq_b=4@4", ",", "wq_b=-1@4", "wq_b=1.5@4", "wq_b=4@-1"],
)
def test_what_it_refuses(text):
    with pytest.raises(ValueError, match=SWITCH):
        parse(text)


def bytes_of(plan):
    return [(plan.place[i], plan.sectors[i] * 32) for i in range(plan.count)]


def on_a_sector(size):
    whole = torch.empty(size + 32, dtype=torch.uint8)
    return whole[-whole.data_ptr() % 32 :][:size]


def test_the_first_megabytes_across_the_pieces():
    whole = on_a_sector(8 * MIB)
    codes, high, scale = whole[: 2 * MIB], whole[4 * MIB : 4 * MIB + MIB // 2], whole[6 * MIB : 7 * MIB].view(torch.float16)
    plan = v41ahead.plan("wq_b", Read(3, 4), [codes, high, scale])
    assert bytes_of(plan) == [(codes.data_ptr(), 2 * MIB), (high.data_ptr(), MIB // 2), (scale.data_ptr(), MIB // 2)]  # 2 + 0.5 and the first half of the last


@pytest.mark.parametrize("target,blocks", [("wq_b", 80 - 34), ("wo_a", 80 - 61)])
def test_the_free_units_the_wait_and_no_place_to_write(target, blocks):
    plan = v41ahead.plan(target, Read(1, 4), [on_a_sector(MIB)])
    assert (plan.blocks, plan.after, plan.nowhere) == (blocks, 6120, None)  # 4 us of a clock of 1530 MHz


def test_only_sectors_that_hold_the_piece():
    whole = on_a_sector(4096)
    piece = whole[48 : 48 + 1000]  # begins in the middle of a sector and ends in one
    ((place, size),) = bytes_of(v41ahead.plan("wo_a", Read(6, 0), [piece]))
    assert place == whole.data_ptr() + 32 and size == 31 * 32
    assert place + 32 > piece.data_ptr() and place + size <= piece.data_ptr() + 1000


def test_what_a_plan_cannot_hold():
    for pieces, word in (([on_a_sector(64) for _ in range(7)], "7 pieces"), ([on_a_sector(16)], "0 pieces"), ([torch.empty(64, 64)[:, ::2]], "gaps")):
        with pytest.raises(ValueError, match=word):
            v41ahead.plan("wo_a", Read(6, 4), pieces)


def test_the_struct_is_the_kernels():
    """Offsets of ahead::Plan by the rules of C: six pointers, six ints, two ints, an int64 on 8 bytes, a pointer."""
    plan = v41ahead.Plan
    assert [getattr(plan, f).offset for f, _ in plan._fields_] == [0, 48, 72, 76, 80, 88] and v41ahead.ct.sizeof(plan) == 96


HOSTS = {"VLLM_V41_WIDE6": "1", "VLLM_V41_QUICK6": "1"}


@pytest.fixture
def switches(monkeypatch):
    for name in (SWITCH, *HOSTS, "VLLM_V41_EVICT6", "VLLM_V41_DENSE8"):
        monkeypatch.delenv(name, raising=False)
    return lambda **given: [monkeypatch.setenv(name, value) for name, value in given.items()]


def test_which_library(switches, tmp_path):
    split, attend = tmp_path / "v41wide6.so", tmp_path / "v41quick6.so"
    assert v41ahead.build_of(split, "wq_b") == split
    switches(**{SWITCH: "wq_b=4@4"})
    assert v41ahead.build_of(split, "wq_b") == tmp_path / "v41wide6_ahead.so"
    assert v41ahead.build_of(attend, "wo_a") == attend  # reads nothing: the library as it was


def test_what_it_stands_on(switches):
    v41ahead.needs()
    switches(**{SWITCH: "wq_b=4@4,wo_a=4@5"}, **HOSTS)
    v41ahead.needs()
    switches(VLLM_V41_DENSE8="file")
    v41ahead.needs()


@pytest.mark.parametrize(
    "given,word",
    [
        ({SWITCH: "wq_b=4@4", "VLLM_V41_QUICK6": "1"}, "WIDE6's launch, which is off"),
        ({SWITCH: "wo_a=4@4", "VLLM_V41_WIDE6": "1"}, "QUICK6's launch, which is off"),
        ({SWITCH: "wo_a=4@4", **HOSTS, "VLLM_V41_EVICT6": "1"}, "EVICT6"),
    ],
)
def test_what_it_cannot_stand_on(switches, given, word):
    switches(**given)
    with pytest.raises(ValueError, match=word):
        v41ahead.needs()


def test_the_matrix_as_its_own_launch_finds_it(switches):
    """The planes in the order the launch behind reads them: our Q5_K runner's without the planes it has not, or DeepSeek's 8-bit pair."""
    codes, high, scale, eight, scales = (torch.empty(1) for _ in range(5))
    layer = NS(v41_small_m=NS(codes=[codes], high=[high, None], scale=[scale]), quant_method=NS(packed=(eight, scales)))
    assert [id(t) for t in six_rows._planes(layer, "v41_small_m")] == [id(codes), id(high), id(scale)]
    switches(VLLM_V41_DENSE8="file")
    assert [id(t) for t in six_rows._planes(layer, "v41_small_m")] == [id(eight), id(scales)]


def test_the_split_is_handed_the_plan(monkeypatch):
    """The five things of an ordinary split go on as they are, with the plan behind them, and the runtime's error comes back."""
    seen = []
    plan = v41ahead.plan("wq_b", Read(1, 4), [on_a_sector(MIB)])
    monkeypatch.setattr(v41split_bind, "_library", lambda: NS(slim_split6_ahead=lambda *given: seen.append(given) or 7))
    assert v41split_bind.reading(plan)(2, "boxes", "places", 99) == 7
    ((rank, boxes, places, stream, address),) = seen
    assert (rank, boxes, places, stream) == (2, "boxes", "places", 99) and address._obj is plan
