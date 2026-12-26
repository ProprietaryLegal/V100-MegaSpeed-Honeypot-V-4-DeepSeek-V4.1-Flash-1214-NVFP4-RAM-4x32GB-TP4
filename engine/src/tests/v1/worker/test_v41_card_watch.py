# SPDX-License-Identifier: Apache-2.0
"""How near a server comes to VLLM_V41_CARD_LIMIT_MIB (card_limit.Watch), without a card.

The end of warm-up is the runner's own (capture_model), the prompts are the real scheduler's, played through both boards with the
real GPUModelRunner (test_v41_shadow_boards.py). Only torch.cuda's allocator is a stand-in: an account of MiB held and used.
"""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from tests.models.test_exl3_alloc_grow import calls, end_of_warm_up  # noqa: F401
from tests.v1.core import test_v41_shadow as core
from tests.v1.worker import test_v41_shadow_boards as boards
from tests.v1.worker.test_v41_shadow_boards import host  # noqa: F401
from vllm.models.deepseek_v41 import card_limit
from vllm.v1.worker.gpu.model_states.deepseek_v41 import DeepseekV41ModelState

pytestmark = pytest.mark.cpu_test
MIB = 1 << 20


class Account:
    """torch.cuda's figures. A card of 32,494 MiB of which 4,000 are free, 9,000 held by the allocator, 11,000 once while loading."""

    def __init__(self) -> None:
        self.held, self.peak, self.used, self.retries, self.looks = 9000, 11000, 8900, 2, 0

    def hold(self, held: int, used: int) -> None:
        self.held, self.used = held, max(self.used, used)
        self.peak = max(self.peak, held)

    def memory_stats(self, device) -> dict[str, int]:
        self.looks += 1
        return {
            "reserved_bytes.all.peak": self.peak * MIB,
            "allocated_bytes.all.peak": self.used * MIB,
            "num_alloc_retries": self.retries,
        }

    def reset_peak_memory_stats(self, device) -> None:
        self.peak = self.held

    def memory_snapshot(self) -> list[dict]:
        def segment(pool, *blocks):
            return {"segment_pool_id": pool, "blocks": [{"size": int(n * MIB), "state": s} for n, s in blocks]}

        return [
            segment((0, 0), (20, "active_allocated"), (31.5, "inactive"), (6, "active_pending_free")),
            segment((0, 0), (12, "inactive"), (4, "active_allocated"), (9, "inactive")),
            segment((0, 7), (50, "inactive"), (3, "active_allocated")),
        ]


@pytest.fixture
def account(calls, monkeypatch) -> Account:  # noqa: F811
    account = Account()
    for name in ("memory_stats", "reset_peak_memory_stats", "memory_snapshot"):
        monkeypatch.setattr(torch.cuda, name, getattr(account, name))
    return account


@pytest.fixture
def lines(monkeypatch) -> list[str]:
    from vllm import logger

    said: list[str] = []
    real = logger.init_logger
    monkeypatch.setattr(
        logger, "init_logger",
        lambda name: NS(info=lambda text, *a: said.append(text % a if a else text)) if name == card_limit.__name__ else real(name),
    )  # fmt: skip
    return said


def prompt(state: DeepseekV41ModelState, rows: int) -> None:
    state._prompt_over = rows
    state.step_over()


def test_the_lines(calls, account, lines, monkeypatch):  # noqa: F811
    """The limit: 9,000 held and 30,600 - (32,494 - 4,000) = 2,106 MiB more."""
    state = end_of_warm_up(calls)
    assert "allocator limit 11106 MiB (headroom 2106)" in lines[0]
    pieces = "V4.1 card memory: 52 MiB lie in 3 free pieces, the largest 31.5 MiB; 50 MiB more are free in the graphs' own pools"
    assert lines[1].startswith(pieces) and len(lines) == 2
    steps = [
        # held, in use, times the limit was reached, the prompt, what is said: held, left, in use, times
        (9000, 8950, 0, 700, None),
        (9007, 8960, 0, 800, None),
        (9008, 8990, 0, 5694, (9008, 2098, 8990, 0)),
        (9100, 9050, 0, 90, (9100, 2006, 9050, 0)),
        (9020, 9000, 0, 4500, None),  # it fell back: nothing new
        (9107, 9051, 0, 4501, None),
        (11100, 10900, 0, 250_000, (11100, 6, 10900, 0)),
        (10950, 10901, 1, 250_900, (11100, 6, 10901, 1)),  # the limit was reached and the request went on
        (10950, 10901, 1, 251_800, None),
    ]
    for held, used, times, rows, says in steps:
        account.hold(held, used)
        account.retries = 2 + times
        del lines[:]
        prompt(state, rows)
        assert lines == ([] if says is None else [
            f"V4.1 card memory: the allocator held at most {says[0]} of its 11106 MiB ({says[1]} left), after a prompt of {rows} "
            f"rows; in use at most {says[2]} MiB, limit reached and free blocks given back {says[3]} times"
        ])  # fmt: skip


def test_without_a_limit_nothing_is_asked_or_said(calls, account, lines, monkeypatch):  # noqa: F811
    monkeypatch.delenv(card_limit.KNOB)
    state = end_of_warm_up(calls)
    account.hold(20_000, 19_000)
    prompt(state, 5000)
    assert state.card_watch is None and account.looks == 0
    assert len(lines) == 1 and "no limit" in lines[0]


class Watched(boards.Pair):
    """Both boards, each with its own account; a prompt of n rows makes a board hold n MiB."""

    def __init__(self, monkeypatch, slots: int) -> None:
        super().__init__(monkeypatch, slots)
        self.seen: tuple[list, list] = ([], [])
        for board, seen in zip((self.first, self.last), self.seen, strict=True):
            limited = card_limit.Limited(card_limit.CardMemory(32_494, 28_494, 9000), 30_600, 11_106)
            state = board.runner.model_state
            state.card_watch = card_limit.Watch(None, limited)
            state.card_watch.after_prompt = lambda rows, board=board, seen=seen: seen.append(
                (rows, len(self.wires.sent), board.runner.execute_model_state is None)
            )


def chats() -> list:
    rng = np.random.default_rng(5)
    lengths = [(0, 700, 60), (12, 4500, 24), (30, 31, 24)]
    return [(at, core.Chat(f"{'abc'[i]}-0", rng, prompt, answer)) for i, (at, prompt, answer) in enumerate(lengths)]


def play(monkeypatch, **options) -> Watched:
    _, pair = boards.run(monkeypatch, chats(), 1, pair=Watched, **options)
    return pair


@pytest.mark.parametrize("round_ahead", [False, True], ids=["", "round ahead"])
def test_each_board_looks_once_behind_every_prompt(account, lines, monkeypatch, round_ahead):
    pair = play(monkeypatch, round_ahead=round_ahead)
    for seen in pair.seen:
        assert sorted(rows for rows, *_ in seen) == [31, 700, 4500]
        assert all(done for *_, done in seen), "in sample_tokens, not in the forward"
    assert all(sent > 0 for _, sent, _ in pair.seen[0]), "the first board has handed on before it looks"


def never_forgets(state) -> None:
    if state._prompt_over is not None and state.card_watch is not None:
        state.card_watch.after_prompt(state._prompt_over)


@pytest.mark.parametrize("name", ["a look in every round behind it", "no look on the last board"])
def test_a_broken_hook_is_caught(account, lines, monkeypatch, name):
    if name == "a look in every round behind it":
        monkeypatch.setattr(DeepseekV41ModelState, "step_over", never_forgets)
    else:
        real = DeepseekV41ModelState.step_over
        monkeypatch.setattr(DeepseekV41ModelState, "step_over", lambda state: None if state._v41_inner.stage.is_last else real(state))
    with pytest.raises(AssertionError):
        test_each_board_looks_once_behind_every_prompt(account, lines, monkeypatch, False)


@pytest.mark.parametrize("name", ["the peak of loading stays", "a rise of 9", "retries not seen", "the graphs' pools counted"])
def test_a_broken_watch_is_caught(calls, account, lines, monkeypatch, name):  # noqa: F811
    if name == "the peak of loading stays":
        monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    elif name == "a rise of 9":
        monkeypatch.setattr(card_limit, "RISE", 9)
    elif name == "retries not seen":
        real = account.memory_stats
        monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: real(device) | {"num_alloc_retries": 2})
    else:
        real = account.memory_snapshot
        monkeypatch.setattr(torch.cuda, "memory_snapshot", lambda: [s | {"segment_pool_id": (0, 0)} for s in real()])
    with pytest.raises(AssertionError):
        test_the_lines(calls, account, lines, monkeypatch)
