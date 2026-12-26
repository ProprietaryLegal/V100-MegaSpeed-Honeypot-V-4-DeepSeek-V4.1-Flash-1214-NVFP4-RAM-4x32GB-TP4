# SPDX-License-Identifier: Apache-2.0
"""holes.py against a model of torch's allocator and of pages that are mapped one by one. The card's half, csrc/v41ram/room.cu, and torch itself are
tested on a card: x/room/holes_card.py of the four-card build."""

from __future__ import annotations

import random
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import holes
from vllm.model_executor.layers.fused_moe.experts.v41ram.holes import PAGE, Hole, give_back, holes_of
from vllm.v1.worker.gpu import model_runner

MIB = 1 << 20


class Torch:
    """torch's rules for tensors over 1 MiB: segments of 20 MiB, or of the tensor's size in whole pages from 10 MiB on; the smallest free block
    that is large enough, then the lowest address; what is left over stays a block, neighbours that are free become one."""

    def __init__(self) -> None:
        self.at, self.blocks, self.mapped = 7 * PAGE, {}, set()  # blocks: segment -> [address, size, tensor or None]

    def tensor(self, size: int) -> tuple[int, object]:
        size = -(-size // 512) * 512
        free = [(b[1], b[0], s) for s, blocks in self.blocks.items() for b in blocks if b[2] is None and b[1] >= size]
        if not free:
            whole = 20 * MIB if size < 10 * MIB else -(-size // PAGE) * PAGE
            self.blocks[self.at] = [[self.at, whole, None]]
            self.mapped |= set(range(self.at, self.at + whole, PAGE))
            free, self.at = [(whole, self.at, self.at)], self.at + whole + PAGE
        _, address, segment = min(free)
        blocks = self.blocks[segment]
        i = next(i for i, b in enumerate(blocks) if b[0] == address)
        left, name = blocks[i][1] - size, object()
        blocks[i : i + 1] = [[address, size, name]] + ([[address + size, left, None]] if left else [])
        return address, name

    def free(self, address: int) -> None:
        for segment, blocks in self.blocks.items():
            for b in blocks:
                if b[0] == address:
                    b[2] = None
            joined = [blocks[0]]
            for b in blocks[1:]:
                if b[2] is None and joined[-1][2] is None:
                    joined[-1][1] += b[1]
                else:
                    joined.append(b)
            self.blocks[segment] = joined

    def living(self) -> list[tuple[int, int]]:
        return [(a, n) for blocks in self.blocks.values() for a, n, name in blocks if name is not None]

    def has_memory(self, address: int, size: int) -> bool:
        return all(page in self.mapped for page in range(address // PAGE * PAGE, address + size, PAGE))

    # -- holes.Pool
    def segments(self) -> list[dict]:
        return [
            {
                "stream": 0,
                "allocated_size": sum(b[1] for b in blocks if b[2] is not None),
                "blocks": [{"address": a, "size": n, "state": "inactive" if name is None else "active_allocated"} for a, n, name in blocks],
            }
            for blocks in self.blocks.values()
        ]

    def take(self, size: int) -> tuple[int, object]:
        return self.tensor(size)

    def out(self, address: int, size: int) -> int:
        whole = {page for page in self.mapped if address <= page and page + PAGE <= address + size}
        self.mapped -= whole
        return len(whole) * PAGE


def loaded(seed: int) -> Torch:
    """A start: tensors of all sizes, half of which go again while others come."""
    torch, pick, here = Torch(), random.Random(seed), []
    for _ in range(300):
        here.append(torch.tensor(pick.choice([MIB + 512, 3 * MIB, 9 * MIB + 1536, 14 * MIB, 25 * MIB + 512, 64 * MIB, 110 * MIB - 1024]))[0])
        if pick.random() < 0.55:
            torch.free(here.pop(pick.randrange(len(here))))
    return torch


@pytest.mark.parametrize("seed", range(8))
def test_what_lies_under_no_tensor_goes_back_and_nothing_else(seed: int) -> None:
    torch = loaded(seed)
    weights = torch.living()
    touched = {page for a, n in weights for page in range(a // PAGE * PAGE, a + n, PAGE)}
    kept = {s for s, blocks in torch.blocks.items() if any(b[2] is not None for b in blocks)}
    expected = {s + i for s in kept for i in range(0, sum(b[1] for b in torch.blocks[s]), PAGE)} - touched
    before = set(torch.mapped)
    back, plugs = give_back(torch, 0)
    assert before - torch.mapped == expected and back == len(expected) * PAGE and back > 0 and plugs
    assert all(torch.has_memory(a, n) for a, n in weights)
    # Whatever torch gives out later has memory.
    pick = random.Random(seed + 100)
    assert all(torch.has_memory(*(torch.tensor(size)[0], size)) for size in (pick.randrange(MIB, 40 * MIB) for _ in range(200)))


def test_an_empty_segment_as_large_as_a_hole_is_not_taken_for_it() -> None:
    torch = Torch()
    empty, whole, weight = torch.tensor(24 * MIB)[0], torch.tensor(30 * MIB)[0], None
    torch.free(whole)
    weight = torch.tensor(30 * MIB - 24 * MIB)[0]
    torch.free(empty)  # 24 MiB in a segment without a tensor, below the hole of 24 MiB behind the weight
    assert [h.size for h in holes_of(torch.segments(), 0)] == [24 * MIB]
    back, plugs = give_back(torch, 0)
    assert back == 24 * MIB and len(plugs) == 1 and torch.has_memory(weight, 6 * MIB) and torch.has_memory(empty, 24 * MIB)


def test_only_the_stream_of_the_model() -> None:
    segments = Torch(), Torch()
    for torch in segments:
        torch.free(torch.tensor(30 * MIB)[0])
        torch.tensor(5 * MIB)
    ours, theirs = segments[0].segments(), [{**s, "stream": 9} for s in segments[1].segments()]
    assert [h.pages for h in holes_of(ours + theirs, 0)] == [24 * MIB]


def test_broken_a_page_that_a_weight_shares(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pages rounded outwards: a weight loses its last bytes."""

    class Outwards(Torch):
        def out(self, address: int, size: int) -> int:
            return super().out(address // PAGE * PAGE, -(-(address + size) // PAGE) * PAGE - address // PAGE * PAGE)

    monkeypatch.setattr(Hole, "pages", property(lambda h: -(-(h.address + h.size) // PAGE) * PAGE - h.address // PAGE * PAGE))
    torch = Outwards()
    torch.free(torch.tensor(30 * MIB)[0])
    weight = torch.tensor(5 * MIB)[0]
    give_back(torch, 0)
    assert not torch.has_memory(weight, 5 * MIB)


def test_broken_the_hole_stays_torchs() -> None:
    """Without a tensor in it torch gives the hole to the next one that fits."""
    torch = Torch()
    torch.free(torch.tensor(30 * MIB)[0])
    torch.tensor(5 * MIB)
    for hole in holes_of(torch.segments(), 0):
        torch.out(hole.address, hole.size)
    assert not torch.has_memory(torch.tensor(20 * MIB)[0], 20 * MIB)


def test_pages_that_do_not_come_back_end_the_start(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = loaded(1)
    monkeypatch.setattr(torch, "out", lambda address, size: 0)
    with pytest.raises(RuntimeError, match="came back"):
        give_back(torch, 0)
    assert holes.PAGE == 2 * MIB


@pytest.mark.parametrize("on, idle", [(False, 66), (True, 0)])
def test_the_chats_windows_get_blocks_of_their_own(monkeypatch: pytest.MonkeyPatch, on: bool, idle: int) -> None:
    """What a server said at the end of its start: windows of 34 MiB alone in a segment of 80, two in another, and one of 34 beside
    a tensor of 4 in one of 46: 66 MiB for nobody. Through the runner's own method, which the check run stands before."""
    card = Torch()

    def empty_cache() -> None:
        card.blocks = {s: blocks for s, blocks in card.blocks.items() if any(b[2] is not None for b in blocks)}

    class Made(Exception):
        pass

    def windows(*_: object, **__: object) -> None:
        for size in (34, 34, 34, 34, 4):
            card.tensor(size * MIB)
        raise Made

    for address, _ in [card.tensor(size * MIB) for size in (46, 80, 80)]:  # the check run's
        card.free(address)
    monkeypatch.setenv("VLLM_V41_RAM_HOLES", "1" if on else "0")
    monkeypatch.setattr(torch.accelerator, "empty_cache", empty_cache)
    monkeypatch.setattr(model_runner, "init_attn_backend", windows)
    runner = NS(max_model_len=1, is_encoder_decoder=False, vllm_config=None, device=None, prefill_overlap=None)
    with pytest.raises(Made):
        model_runner.GPUModelRunner.initialize_kv_cache(runner, NS(kv_cache_groups=[]))
    large = [blocks for blocks in card.blocks.values() if any(b[1] == 34 * MIB for b in blocks)]
    assert sum(b[1] for blocks in large for b in blocks if b[2] is None) == idle * MIB
