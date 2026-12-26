# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_MISS=fetch without a card: whatever a step routes to, each route is computed once and from its own expert."""

import ctypes
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.exl3_8r import config as exl3_config
from vllm.model_executor.layers.fused_moe.experts.v41ram import config, fetch, layout

PLACES = 40


class Kernels:
    """What the native launches do with a set's slots and factors: the expert in a place says who it is by its factor."""

    def __init__(self, work, tensors, found):
        self.factors, self.slot, self.count = tensors[1:3], tensors[3], found.count

    def rows(self, x, ids, side, wide):
        slot = self.slot[ids.long()].long()
        here = slot < self.count
        name = self.factors[0][slot.clamp(max=self.count - 1)] + 1000 * self.factors[1][slot.clamp(max=self.count - 1)]
        self.made = torch.where(here, name * x[:, :1].float(), 0.0)

    def add(self, ids, weights, wide, out, part):
        out += (self.made * weights).sum(1, keepdim=True)


class Named(fetch.Records):
    def bring(self, layer, experts, places, bank):
        for half in range(2):
            bank.factors[half][torch.tensor(places)] = torch.tensor(experts, dtype=torch.float32) + 1 + layer


@pytest.fixture
def layer(monkeypatch):
    monkeypatch.setattr(fetch, "NativeExperts", Kernels)
    # The arrays' real shapes would take 188 MB; nobody reads them here.
    monkeypatch.setattr(fetch, "SHAPES", ((32, 32),) * 4)
    work = SimpleNamespace(device=torch.device("cpu"), buffers=lambda rows: (None, None))
    return fetch.FetchedLayer(work, Named(), 3, PLACES)


def steps(seed):
    """Rounds of 1 to 6 rows among few experts, and prompts that need more experts than there are places."""
    draw = np.random.default_rng(seed)
    for n in range(60):
        rows = int(draw.integers(1, 7)) if n % 7 else int(draw.integers(20, 300))
        among = draw.permutation(384)[:384 if n % 7 == 0 else 50]
        yield np.stack([draw.permutation(among)[:6] for _ in range(rows)])


def wrong_steps(layer, seed):
    wrong = 0
    for routes in steps(seed):
        ids = torch.tensor(routes, dtype=torch.int32)
        x = torch.rand(len(ids), 1)
        weights = torch.rand(len(ids), 6)
        out = torch.full((len(ids), 1), 7.0)
        layer.compute(x, ids, weights, out)
        want = ((ids + 4) * 1001.0 * x * weights).sum(1, keepdim=True)
        wrong += not torch.allclose(out, want, rtol=1e-5)
    return wrong


@pytest.mark.parametrize("seed", [1, 2])
def test_every_route_once(layer, seed):
    assert wrong_steps(layer, seed) == 0
    assert layer.fetched > 0


def test_a_table_that_names_the_pass_before_is_caught(layer, monkeypatch):
    right = fetch.Residents.passes

    def all_residents(self, routed):
        for experts, places, _ in right(self, routed):
            yield experts, places, np.where(self.place >= 0, self.place, self.count).astype(np.int32)

    monkeypatch.setattr(fetch.Residents, "passes", all_residents)
    assert wrong_steps(layer, 1) > 0


def test_what_was_used_last_stays():
    residents = fetch.Residents(36)
    first, second = np.arange(36), np.arange(36, 66)
    assert [p[0] for p in residents.passes(first)] == [list(range(36))]
    list(residents.passes(np.arange(6)))  # these six are used again
    ((come, places, table),) = residents.passes(second)
    assert come == list(range(36, 66)) and len(set(places)) == 30
    assert (residents.place[:6] >= 0).all() and (residents.place[6:36] < 0).all()
    assert (table[:36] == 36).all() and sorted(table[36:66]) == sorted(places)


def test_switches(monkeypatch, tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "4800", "VLLM_V41_RAM_MISS": "fetch", "VLLM_V41_RAM_PACKS": str(tmp_path), "VLLM_V41_RAM_LIBS": str(tmp_path)}
    on["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"
    assert config.parse({}) is None
    assert config.parse(on) == config.RamConfig(4800, config.Miss.FETCH, config.Packs(tmp_path), tmp_path)
    for wrong in (
        {"VLLM_V41_RAM_MISS": "fetch"},  # without places
        on | {"VLLM_V41_RAM_DIR": str(tmp_path)},  # two sources
        on | {"VLLM_V41_RAM_MISS": "ask"},  # the processor needs the store
        on | {"VLLM_V41_RAM_MISS": ""},
        on | {"VLLM_V41_RAM_PLACES": "15361"},
        {k: v for k, v in on.items() if not k.endswith("LIBS")},
        {k: v for k, v in on.items() if not k.endswith("STREAM")},  # a side stream does not survive a cut
    ):
        with pytest.raises(ValueError):
            config.parse(wrong)
    for key, value in on.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("VLLM_V41_EXL3_NATIVE", raising=False)
    assert exl3_config.parse(False, {"engram_path": "x"}).places == 4800
    with pytest.raises(ValueError):
        exl3_config.parse(True, {})


def test_a_record_of_the_store_comes_with_a_byte_a_scale():
    """The record is put together here as csrc/v41ram/mailbox.h and scale_word.h describe it, not by the program that makes stores."""
    draw = np.random.default_rng(4)
    n, experts, places = 3, [7, 300, 5], [2, 0, 3]
    codes = [draw.integers(0, 256, (n, *fetch.SHAPES[half]), np.uint8) for half in (0, 2)]

    def scales(tiles, stretches, count):
        least, more = draw.integers(0, 9, (n, tiles, stretches, 1, 32)), draw.integers(0, 8, (n, tiles, stretches, count, 32))
        words = least[:, :, :, 0].astype(np.uint64)
        for j in range(count):
            words |= more[:, :, :, j].astype(np.uint64) << np.uint64(4 + 3 * j)
        return (112 + least + more).astype(np.uint8), words

    (up, up_words), (down, down_words) = scales(36, 8, 20), scales(160, 1, 18)
    whole = np.concatenate([part.reshape(n, -1).view(np.uint8) for part in (codes[0], up_words, codes[1], down_words)], 1)
    store = np.zeros((1, layout.EXPERTS, layout.RECORD), np.uint8)  # but for these three no memory
    store[0, experts] = whole
    factors = torch.from_numpy(draw.random((1, layout.EXPERTS, 2), np.float32))
    bank = fetch.Bank.empty(4, torch.device("cpu"))
    fetch.StoreRecords(torch.from_numpy(store), factors).bring(0, experts, places, bank)
    for half, bytes_ in enumerate((up, down)):
        assert np.array_equal(bank.codes[half][places].numpy(), codes[half])
        assert np.array_equal(bank.scales[half][places].flatten(1).numpy(), bytes_.reshape(n, -1))
        assert torch.equal(bank.factors[half][places], factors[0, experts, half])


def test_the_set_the_kernels_get():
    assert ctypes.sizeof(fetch._Set) == 64 and sum(a * b for a, b in fetch.SHAPES) == fetch.PACKED == 4_700_160
