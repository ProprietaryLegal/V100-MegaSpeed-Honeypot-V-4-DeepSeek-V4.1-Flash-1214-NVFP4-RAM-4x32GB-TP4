# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_QUARTERS: a card keeps a quarter of wq_a and wkv, and everybody who multiplies by them still finds the loader's bytes. Four threads
stand for the four workers; the launch is played tile by tile from its description, not from the code under test. No card."""

import ctypes
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.kernels import v41split_bind as split
from vllm.model_executor.kernels.v41quarter_bind import BYTES
from vllm.models.deepseek_v41 import dense_tm, prompt_cache, quarter_qkv, six_rows

LAYERS, CODES, SCALES = 3, 40 * 4096, 40 * 512


def played(boxes, planes, which, stream):
    """Tile t of the 56 lies with card t // 14; that card's codes come first, then its scales. wq_a has the tiles 0 to 39."""
    for t in range(56):
        if not which & (1 if t < 40 else 2):
            continue
        box, at, to = boxes[t // 14], t % 14, t if t < 40 else t - 40
        codes, scales = (planes[0], planes[1]) if t < 40 else (planes[2], planes[3])
        ctypes.memmove(codes + to * CODES, box + at * CODES, CODES)
        ctypes.memmove(scales + to * SCALES, box + 14 * CODES + at * SCALES, SCALES)
    return 0


class Module(torch.nn.Module):
    """A linear layer: what its multiply sees of its planes."""

    def __init__(self, codes, scales) -> None:
        super().__init__()
        p = torch.nn.Module()
        p.codes, p.stats, p.segment_high = (torch.nn.Parameter(t, False) for t in (codes, scales, torch.empty(0, dtype=torch.uint8)))
        p.segment_format, p.kernel = 4, SimpleNamespace(config=SimpleNamespace(partition_weight_shape=(5120, len(codes) // 5120)))
        self.gguf_tm_projections = torch.nn.ModuleList([p])

    def forward(self, x):
        p = self.gguf_tm_projections[0]
        return p.codes.clone(), p.stats.clone()


def loaded(seed: int):
    """[layer][codes, scales of wq_a, codes, scales of wkv], as every card loads them."""
    draw = np.random.default_rng(seed)
    return [[torch.from_numpy(draw.integers(0, 256, tiles * size, dtype=np.uint8)) for tiles in (40, 16) for size in (CODES, SCALES)] for _ in range(LAYERS)]


def attention(planes):
    wq_a, wkv = Module(planes[0].clone(), planes[1].clone()), Module(planes[2].clone(), planes[3].clone())
    runner = object.__new__(dense_tm.SmallM)
    vars(runner).update(role="qkv", k=5120, widths=[1280, 512], codes=[wq_a.gguf_tm_projections[0].codes.data, wkv.gguf_tm_projections[0].codes.data],
                        scale=[wq_a.gguf_tm_projections[0].stats.data, wkv.gguf_tm_projections[0].stats.data], high=[None, None], formats=[4, 4], dense6=True,
                        shared6=False, slim6=False, use_x=False, split=1, warps=4, tp=1, workspace=None, counters=None, quarters=None)  # fmt: skip
    wq_a.v41_small_m = runner
    return SimpleNamespace(wq_a=wq_a, wkv=wkv)


def install(what, fetch=played) -> list:
    """``what(card)``: the planes that this card has loaded."""
    memory = [np.zeros(LAYERS * BYTES + 16, np.uint8) for _ in range(4)]
    own = [m[-m.ctypes.data % 16 :][: LAYERS * BYTES] for m in memory]
    gate, out = threading.Barrier(4, timeout=60), [None] * 4

    def worker(card: int) -> None:
        try:
            layers = [attention(p) for p in what(card)]
            freed = quarter_qkv.install(layers, card, [o.ctypes.data for o in own], torch.from_numpy(own[card]), SimpleNamespace(quarter_fetch=fetch), gate.wait, lambda: None)
            out[card] = layers, freed, own
        except BaseException as wrong:
            out[card] = wrong

    threads = [threading.Thread(target=worker, args=(c,)) for c in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


def test_everybody_finds_the_layers_own_bytes(monkeypatch):
    planes = loaded(1)
    workers = install(lambda card: planes)
    seen = []
    monkeypatch.setattr(torch.ops._C, "sm70_dmv13_out", lambda x, codes, high, scale, *rest: seen.append([t.clone() for pair in zip(codes, scale) for t in pair]), raising=False)
    monkeypatch.setattr(prompt_cache, "QKV_BLAS", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(prompt_cache, "_scratch", lambda device, *shape: torch.empty(shape, dtype=torch.half))
    monkeypatch.setattr(prompt_cache.unpack16, "unpack", lambda out, matrices, fmt: seen.append([t.clone() for codes, _, scales in matrices for t in (codes, scales)]))
    from vllm.models.deepseek_v41 import fixed_blas

    monkeypatch.setattr(fixed_blas, "multiply", lambda *a: None)
    x = torch.zeros(3, 5120, dtype=torch.half)
    for card, (layers, freed, _) in enumerate(workers):
        assert freed == LAYERS * 4 * BYTES - LAYERS * BYTES - 4 * BYTES
        for n in (2, 0, 1, 1):  # in any order: the place holds whatever came last
            wrong = [int((a != b).sum()) for a, b in zip([*layers[n].wq_a(x), *layers[n].wkv(x)], planes[n], strict=True)]
            layers[n - 1].wq_a(x)
            layers[n].wq_a.v41_small_m(x)  # a step of three rows
            layers[n - 1].wkv(x)
            prompt_cache.qkv(torch.zeros(300, 5120, dtype=torch.half), layers[n].wq_a, layers[n].wkv)  # a prompt
            for got in seen:
                wrong += [int((a != b).sum()) for a, b in zip(got, planes[n], strict=True)]
            assert len(seen) == 2 and wrong == [0] * 12, (card, n)
            seen.clear()


@pytest.mark.parametrize("missing", ["module", "few rows", "prompt"])
def test_a_reader_that_does_not_ask_is_seen(monkeypatch, missing):
    """Each of the three doors, left without its fetch, shows another layer's bytes."""
    planes = loaded(2)
    layers = install(lambda card: planes)[1][0]
    a, x, seen = layers[0], torch.zeros(3, 5120, dtype=torch.half), []
    monkeypatch.setattr(torch.ops._C, "sm70_dmv13_out", lambda x, codes, *rest: seen.append(codes[0].clone()), raising=False)
    monkeypatch.setattr(prompt_cache, "QKV_BLAS", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(prompt_cache, "_scratch", lambda device, *shape: torch.empty(shape, dtype=torch.half))
    monkeypatch.setattr(prompt_cache.unpack16, "unpack", lambda out, matrices, fmt: seen.append(matrices[0][0].clone()))
    from vllm.models.deepseek_v41 import fixed_blas

    monkeypatch.setattr(fixed_blas, "multiply", lambda *a: None)
    layers[2].wq_a(x)  # another layer was the last one here
    if missing == "module":
        a.wq_a._forward_pre_hooks.clear()
        seen.append(a.wq_a(x)[0])
    elif missing == "few rows":
        a.wq_a.v41_small_m.quarters = None
        a.wq_a.v41_small_m(x)
    else:
        a.wq_a.v41_quarters = None
        prompt_cache.qkv(torch.zeros(300, 5120, dtype=torch.half), a.wq_a, a.wkv)
    assert torch.equal(seen[0], planes[2][0]) and not torch.equal(seen[0], planes[0][0])


def test_a_round_reads_its_own_tiles(monkeypatch):
    """The launch adds its tile's place to the planes' beginnings: with those it is given it must land in the card's quarter, on the right bytes."""
    planes, calls = loaded(3), []
    monkeypatch.setattr(split, "_library", lambda: SimpleNamespace(slim_split6=lambda rank, boxes, at, stream: calls.append((rank, list(boxes), [at[i] for i in range(8)])) or 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    workers = install(lambda card: planes)
    x, norm = torch.zeros(6, 5120, dtype=torch.half), torch.ones(1280)
    for card, (layers, _, own) in enumerate(workers):
        monkeypatch.setattr(six_rows, "_boxes", ((4096, 8192, 12288, 16384), card))
        low, high = own[card].ctypes.data, own[card].ctypes.data + own[card].nbytes
        for n, layer in enumerate(layers):
            calls.clear()
            query, key = six_rows.project(layer.wq_a.v41_small_m, x, norm, 1e-20)
            ((rank, boxes, at),) = calls
            assert (rank, boxes) == (card, [4096, 8192, 12288, 16384])
            assert (at[0], at[5], at[6], at[7]) == (x.data_ptr(), norm.data_ptr(), query.data_ptr(), key.data_ptr())
            for t in range(14 * card, 14 * card + 14):
                m, to = int(t >= 40), t - 40 * (t >= 40)
                for s, size in ((0, CODES), (1, SCALES)):
                    place = at[1 + 2 * m + s] + to * size
                    assert low + n * BYTES <= place and place + size <= min(high, low + (n + 1) * BYTES)
                    assert ctypes.string_at(place, size) == planes[n][2 * m + s][to * size : (to + 1) * size].numpy().tobytes()


def test_a_card_with_other_weights_stops_the_start():
    planes, others = loaded(4), loaded(4)
    others[1][2][5 * CODES + 77] ^= 1  # one code of wkv's tile 5, which card 3 keeps
    out = install(lambda card: others if card == 3 else planes)
    assert all(isinstance(out[c], RuntimeError) and "attention 1" in str(out[c]) for c in (0, 1, 2))


def test_a_wrong_launch_stops_the_start():
    def next_card(boxes, planes, which, stream):
        return played([boxes[1], boxes[2], boxes[3], boxes[0]], planes, which, stream)

    planes = loaded(5)
    assert all(isinstance(o, RuntimeError) and "attention 0" in str(o) for o in install(lambda card: planes, next_card))


def test_the_switch():
    assert not quarter_qkv.on({}) and not quarter_qkv.on({quarter_qkv.KNOB: "0"})
    arm = {quarter_qkv.KNOB: "1", "VLLM_V41_SPLIT_QKV6": "1", "VLLM_V41_QKV6": "1"}
    assert quarter_qkv.on(arm)
    for wrong in ({quarter_qkv.KNOB: "2"}, {quarter_qkv.KNOB: "1", "VLLM_V41_QKV6": "1"}, {**arm, "VLLM_V41_PROMPT_CACHE": "3"}):
        with pytest.raises(ValueError):
            quarter_qkv.on(wrong)
