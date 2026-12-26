# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_TC_BEHIND: the host asks for the scorer's counters and goes on; it prints them when they have come."""

import importlib.util
import inspect
import sys
from types import ModuleType

import pytest
import torch

from vllm import envs
from vllm.models.deepseek_v41 import index_tiled

SOURCE = inspect.getsource(index_tiled)
NOT_YET = [-1, -1, -1, -1]  # what lies in host memory before the card has written there


def built(monkeypatch, *change: str) -> ModuleType:
    """The module of today with the switch on; ``change``: a line and what stands there in a broken build."""
    monkeypatch.setattr(envs, "VLLM_V41_TC_BEHIND", True, raising=False)
    source = SOURCE
    if change:
        assert source.count(change[0]) == 1, change[0]
        source = source.replace(*change)
    spec = importlib.util.spec_from_loader("index_tiled_built", loader=None)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    exec(compile(source, "index_tiled_built", "exec"), module.__dict__)
    return module


class Card:
    """Copies land in host memory when the card has come to them, not when the host asks."""

    def __init__(self, module: ModuleType) -> None:
        self.counters = torch.zeros(4, dtype=torch.int64)
        self.open: list[tuple[torch.Tensor, list[int], list[bool]]] = []
        card = self

        class Done:
            def __init__(self) -> None:
                self.over = [False]

            def query(self) -> bool:
                return self.over[0]

            def synchronize(self) -> None:
                raise AssertionError("the host waits for its card")

        def ask(counters: torch.Tensor) -> object:
            assert counters is card.counters
            values, done = torch.tensor(NOT_YET), Done()
            card.open.append((values, counters.tolist(), done.over))
            return module._Written(values, done)

        module._Written.ask = staticmethod(ask)
        module._TC_STATE["counters"] = self.counters

    def goes_on(self) -> None:
        for values, then, over in self.open:
            values.copy_(torch.tensor(then))
            over[0] = True
        self.open.clear()


def a_task(module: ModuleType, monkeypatch) -> None:
    """Turns with rounds between them, the way tc_report is called: by every index search of a prompt step."""
    now, printed = [1000.0], []
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(module.logger, "info", lambda line, *values: printed.append(values))
    monkeypatch.setattr(module.logger, "info_once", lambda *_, **__: None)  # that the path ran: test_exl3_ran_lines.py
    module._TC_SECONDS = 30.0
    module._TC_STATE["read_at"] = now[0]
    card = Card(module)

    def turn(rounds: int) -> None:
        for _ in range(4):
            module.tc_report()
        card.counters += torch.tensor([1, 2, 3, 4]) * rounds

    turn(5)
    card.goes_on()
    assert not printed and not card.open  # 30 s are not over

    now[0] += 31
    turn(7)  # asks once; the card is behind, nothing is printed
    assert len(card.open) == 1 and not printed
    turn(1)
    assert len(card.open) == 1 and not printed
    card.goes_on()
    now[0] += 1
    turn(1)  # printed as they stood when it asked: behind five rounds
    assert printed == [(15, 20, 5, 10)] and not card.open

    now[0] += 31
    turn(0)
    card.goes_on()
    turn(0)
    assert printed == [(15, 20, 5, 10), (42, 56, 14, 28)] and not card.open

    now[0] += 31  # no counter moved: asked, not printed again
    turn(0)
    assert len(card.open) == 1
    card.goes_on()
    turn(0)
    assert len(printed) == 2


def test_the_host_goes_on(monkeypatch):
    a_task(built(monkeypatch), monkeypatch)


@pytest.mark.parametrize(
    "change",
    [
        ("        if not _written.arrived():\n            return\n", ""),
        ("        if not _written.arrived():\n            return\n", "        _written.done.synchronize()\n"),
        ("    if now - _TC_STATE[\"read_at\"] >= _TC_SECONDS:\n", "    if True:\n"),
        ("        values, _written = _written.values.tolist(), None\n        _tc_print(values)\n", "        _written = None\n"),
        ("        _TC_STATE[\"read_at\"] = now\n        _written = ", "        _written = "),
        ("        _tc_report_behind(counters)\n        return\n", "        pass\n"),
    ],
    ids=["prints before they come", "waits", "asks always", "never prints", "forgets the time", "reads as today"],
)
def test_a_broken_build_is_caught(monkeypatch, change):
    broken = built(monkeypatch, *change)  # outside: a line that is no longer in the source is not a caught build
    with pytest.raises(AssertionError):
        a_task(broken, monkeypatch)


def test_real_copy_without_a_card():
    counters = torch.arange(4)
    asked = index_tiled._Written.ask(counters)
    counters += 5
    assert asked.arrived() and asked.values.tolist() == [0, 1, 2, 3]


def test_off_reads_as_today(monkeypatch):
    module = built(monkeypatch)
    module._TC_BEHIND = False
    printed = []
    monkeypatch.setattr(module.logger, "info", lambda line, *values: printed.append(values))
    module._TC_SECONDS = 0.0
    module._TC_STATE["counters"] = torch.tensor([1, 2, 3, 4])
    module.tc_report()
    assert printed == [(3, 4, 1, 2)] and module._written is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
def test_on_a_card():
    """The host asks behind 200 ms of work and is back at once; the numbers are those behind that work."""
    import time

    card = torch.device("cuda")
    counters = torch.zeros(4, dtype=torch.int64, device=card)
    index_tiled._Written.ask(counters)  # the first pinned block of its size
    x = torch.randn(8192, 8192, device=card)
    torch.mm(x, x)
    torch.cuda.synchronize()
    for _ in range(12):
        x = torch.mm(x, x) * 1e-4
        counters += 1
    tick = time.monotonic()
    asked = index_tiled._Written.ask(counters)
    behind = time.monotonic() - tick
    counters += 1
    early = asked.arrived()
    torch.cuda.synchronize()
    work = time.monotonic() - tick
    print(f"asked in {1000 * behind:.3f} ms, the card worked {1000 * work:.1f} ms more")
    assert not early and asked.arrived() and asked.values.tolist() == [12] * 4
    assert behind < 0.05 * work
