# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENGRAM_ASK_BESIDE without a card: on which stream each step of a prompt's Engram request is launched, and in which order.

The words themselves, with the store's copies beside them and a reader that answers, were compared on a V100: 200 steps of 256 to 4,096
tokens, and two builds broken on purpose (no wait for the ids; their memory given back at once) were both seen in 20 of 20 steps."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers import deepseek_v41_engram_io as io

MAIN, SIDE = "main", "side"


class Planes:
    """The ids of both tables, as the card's own memory."""

    def __init__(self, said: list) -> None:
        self.said = said

    def __getitem__(self, channel: int) -> str:
        return f"ids {channel}"

    def record_stream(self, stream) -> None:
        self.said.append(("kept for", stream.name))


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list:
    """Every launch as (what, stream)."""
    said, now = [], [MAIN]

    @contextmanager
    def on(stream):
        now.append(stream.name)
        yield
        now.pop()

    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(name=now[-1]))
    for name in ("_can_publish", "_copy_request", "_publish"):
        class Kernel:
            def __init__(self, name) -> None:
                self.name = name

            def __getitem__(self, grid):
                return lambda *a, CHANNEL, **k: said.append((f"{self.name} {CHANNEL}", now[-1]))

        monkeypatch.setattr(io, name, Kernel(name))
    return said


def ask(said: list, tokens: int, beside: bool) -> list:
    class Host:
        def __getitem__(self, part):
            return SimpleNamespace(copy_=lambda what, non_blocking: said.append((what, torch.cuda.current_stream().name)))

    side = SimpleNamespace(name=SIDE, wait_stream=lambda other: said.append(("waits for", other.name)))
    card = object.__new__(io.SharedEngramRank)
    card.__dict__.update(
        ready=True, rank=0, maximum=12276 * 24, control_view=None, counters=None, channel_words=100, rank_words=10, control_host=Host(),
        asks=side if beside else None, payload=SimpleNamespace(planes=lambda hashes: Planes(said) if 256 <= hashes.shape[0] <= 4096 else None),
    )
    hashes = SimpleNamespace(ndim=3, shape=(tokens, 2, 24), dtype=torch.int64, device=torch.device("cuda", 0), is_contiguous=lambda: True)
    card.prefetch(hashes)
    return said


def by(stream: str, copies: tuple[str, str]) -> list:
    return [(what, stream) for k in (0, 1) for what in (f"_can_publish {k}", copies[k], f"_publish {k}")]


IDS, KERNEL = ("ids 0", "ids 1"), ("_copy_request 0", "_copy_request 1")


@pytest.mark.parametrize("tokens", [256, 877, 4092])
def test_a_prompt_steps_ids_leave_beside_the_layers(said: list, tokens: int) -> None:
    assert ask(said, tokens, beside=True) == [("waits for", MAIN), *by(SIDE, IDS), ("kept for", SIDE)]


@pytest.mark.parametrize("tokens, copies", [(4092, IDS), (877, IDS), (23, KERNEL)])
def test_without_the_switch_all_stays_on_the_main_stream(said: list, tokens: int, copies) -> None:
    assert ask(said, tokens, beside=False) == by(MAIN, copies)


@pytest.mark.parametrize("tokens", [6, 255])
def test_a_small_turn_asks_by_kernel_as_before(said: list, tokens: int) -> None:
    assert ask(said, tokens, beside=True) == by(MAIN, KERNEL)


def test_the_switch_needs_the_copy_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_V41_ENGRAM_ASK_BESIDE", "1")
    monkeypatch.setattr(torch.accelerator, "current_device_index", lambda: 0)
    monkeypatch.setattr(io._PromptPayload, "from_env", classmethod(lambda cls, codec: cls(dma=False, unpack=True)))
    with pytest.raises(ValueError, match="needs VLLM_V41_ENGRAM_DMA=1"):
        io.SharedEngramRank(None, None, 0, [SimpleNamespace(codec="mxfp4")] * 2)
