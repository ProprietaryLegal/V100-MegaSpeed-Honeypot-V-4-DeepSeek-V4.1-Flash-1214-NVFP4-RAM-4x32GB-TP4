# SPDX-License-Identifier: Apache-2.0
"""host_embed.move with four workers as threads: every one of them finds all rows of the vocabulary where it is told, and may not change them."""

from __future__ import annotations

import ctypes
import tempfile
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import host_embed
from vllm.models.deepseek_v41 import open6
from vllm.models.deepseek_v41.open6 import Q5_K, Q5_K_ROW

ROWS = 37  # of one card; its bytes are no whole page


@pytest.fixture
def folder() -> Iterator[Path]:
    """Where the server puts the file: memory of this machine. On a network drive a file that is still mapped keeps a name when it is unlinked."""
    with tempfile.TemporaryDirectory(dir=host_embed.SHM) as made:
        yield Path(made)


class Group:
    def __init__(self, rank: int, meet: threading.Barrier, said: dict) -> None:
        self.rank_in_group, self.meet, self.said = rank, meet, said

    def broadcast_object(self, obj=None, src: int = 0):
        if self.rank_in_group == src:
            self.said["it"] = obj
        self.meet.wait()
        return self.said["it"]

    def barrier(self) -> None:
        self.meet.wait()


class Card:
    """Host memory is what the processor can read at once."""

    def __init__(self) -> None:
        self.registered: tuple[int, int] | None = None

    def register(self, host: int, size: int) -> None:
        self.registered = (host, size)

    def view(self, at: int, shape: tuple[int, int]) -> torch.Tensor:
        return torch.frombuffer((ctypes.c_uint8 * (shape[0] * shape[1])).from_address(at), dtype=torch.uint8).view(shape)


def four(folder: Path, parts: list[torch.Tensor]) -> list[tuple[torch.Tensor, list[int], Card]]:
    meet, said = threading.Barrier(4, timeout=60), {}

    def worker(rank: int):
        card = Card()
        try:
            return (*host_embed.move(Group(rank, meet, said), parts[rank], card, folder), card)
        except RuntimeError:
            meet.abort()  # as a worker that ends takes the others along
            raise

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(worker, range(4)))


def test_every_card_sees_all_rows(folder: Path) -> None:
    vocabulary = torch.randint(0, 256, (4 * ROWS, Q5_K_ROW), dtype=torch.uint8, generator=torch.Generator().manual_seed(3))
    found = four(folder, list(vocabulary.split(ROWS)))
    assert not list(folder.iterdir())  # nothing is left behind when the workers are gone
    assert len({tables[0] for _, tables, _ in found}) == 4  # each has a map of its own
    for rank, (mine, tables, card) in enumerate(found):
        assert mine.data_ptr() == tables[rank] and torch.equal(mine, vocabulary[rank * ROWS : (rank + 1) * ROWS])
        assert torch.equal(torch.cat([card.view(at, (ROWS, Q5_K_ROW)) for at in tables]), vocabulary)
        assert card.registered == (tables[0], 4 * ROWS * Q5_K_ROW) and all(at % 16 == 0 for at in tables)
        at = next(line for line in Path("/proc/self/maps").read_text().splitlines() if int(line.split("-")[0], 16) <= tables[0] < int(line.split("-")[1].split()[0], 16))
        assert at.split()[1].startswith("r--")  # a wrong write is a fault and not another word


def test_whoever_asks_next_gets_the_same_table(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """VLLM_V41_OPEN6 asks for the addresses, then VLLM_V41_TAIL6: two tables lay in host memory once."""
    monkeypatch.setenv("VLLM_V41_RAM_EMBED", "1")
    monkeypatch.setattr(host_embed, "Cuda", Card)
    monkeypatch.setattr(host_embed.move, "__defaults__", (folder,))
    vocabulary = torch.randint(0, 256, (4 * ROWS, Q5_K_ROW), dtype=torch.uint8, generator=torch.Generator().manual_seed(4))
    meet, said = threading.Barrier(4, timeout=60), {}

    def worker(rank: int):
        shard = SimpleNamespace(org_vocab_start_index=rank * ROWS, org_vocab_end_index=(rank + 1) * ROWS, added_vocab_start_index=0, added_vocab_end_index=0)
        weight = torch.nn.Parameter(vocabulary[rank * ROWS : (rank + 1) * ROWS].clone(), requires_grad=False)
        embedding = SimpleNamespace(qweight=weight, qweight_type=SimpleNamespace(weight_type=Q5_K), shard_indices=shard, org_vocab_size=4 * ROWS)
        refuse = lambda *_: pytest.fail("a table in host memory is not exported")  # noqa: E731
        return [open6.embedding_tables(Group(rank, meet, said), embedding, refuse) for _ in range(2)]

    with ThreadPoolExecutor(4) as pool:
        for rank, ((first, tables), (second, again)) in enumerate(pool.map(worker, range(4))):
            assert again == tables and second.data_ptr() == first.data_ptr() == tables[rank]
            assert torch.equal(second, vocabulary[rank * ROWS : (rank + 1) * ROWS])


def test_cards_that_hold_different_parts(folder: Path) -> None:
    parts = [torch.zeros((ROWS + (rank == 2), Q5_K_ROW), dtype=torch.uint8) for rank in range(4)]
    with pytest.raises((RuntimeError, threading.BrokenBarrierError)):
        four(folder, parts)
