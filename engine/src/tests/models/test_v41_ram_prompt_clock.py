# SPDX-License-Identifier: Apache-2.0
"""experts/v41ram/prompt_clock.py on a card that is played: its stream is a list of moments, and a mark takes the one that the calls so far have reached."""

from __future__ import annotations

from pathlib import Path

from vllm.model_executor.layers.fused_moe.experts.v41ram.prompt_clock import HEAD, PromptClock, clocked


class Played:
    """A card and a host with a clock each. Every call takes the host ``host`` ms and gives the card's stream ``card`` ms of work."""

    def __init__(self) -> None:
        self.host = self.stream = 0.0
        self.through = float("inf")  # the card has come so far

    def event(self):
        played = self

        class Event:
            def record(self) -> None:
                self.at = played.stream

            def query(self) -> bool:
                return self.at <= played.through

            def elapsed_time(self, end: Event) -> float:
                return end.at - self.at

        return Event()

    def part(self, **calls: tuple[float, float]):
        played = self

        class Part:
            pass

        def made(name: str, card: float, host: float):
            def call(*args):
                played.stream += card
                played.host += host / 1e3
                return name, args

            return call

        part = Part()
        for name, (card, host) in calls.items():
            setattr(part, name, made(name, card, host))
        return part


def test_a_step_s_time_is_told_apart(tmp_path: Path) -> None:
    played = Played()
    side = played.part(open=(1, 1), begin=(10, 2), compute=(3, 0.5), land=(20, 0.25), close=(0, 0.125))
    other = played.part(ask=(0, 4), add=(7, 1))
    clock = PromptClock(tmp_path / "c.csv", played.event, lambda: played.host)
    clock.around(side, {n: n for n in ("begin", "compute", "land", "close")})
    clock.opens(side)
    clock.around(other, {"ask": "ask", "add": "add"})
    for rows in (877, 47):
        assert side.open(rows, "places") == ("open", (rows, "places"))
        for _ in range(3):
            assert side.begin("ids") == ("begin", ("ids",))
            played.host += 5e-3  # the host at something else
            other.ask()
            side.land()
            side.compute()
            other.add()
        side.close()
    lines = (tmp_path / "c.csv").read_text().splitlines()
    assert lines[0] == HEAD and len(lines) == 1 + 7  # the second step is written when a third opens
    want = {"open": (1, 0, 0, 0), "begin": (3, 30, 6, 0), "ask": (3, 0, 12, 15), "land": (3, 60, 0.75, 0), "compute": (3, 9, 1.5, 0), "add": (3, 21, 3, 0), "close": (1, 0, 0.125, 0)}
    got = {w[2]: tuple(float(v) for v in w[3:]) for w in (line.split(",") for line in lines[1:])}
    assert got == want and all(line.startswith("1,877,") for line in lines[1:])
    assert sum(v[1] for v in got.values()) == 3 * (10 + 20 + 3 + 7)  # the marks lie end to end: nothing of the card's time is lost


def test_a_step_that_the_card_is_not_through_with_waits(tmp_path: Path) -> None:
    played = Played()
    side = played.part(open=(1, 1), begin=(10, 1), close=(1, 0))
    clock = PromptClock(tmp_path / "c.csv", played.event, lambda: played.host)
    clock.around(side, {"begin": "begin", "close": "close"})
    clock.opens(side)

    def step(rows: int) -> None:
        side.open(rows)
        side.begin()
        side.close()

    def told() -> list[str]:
        return [line.split(",")[1] for line in (tmp_path / "c.csv").read_text().splitlines()[1:] if ",begin," in line]

    played.through = 0.0
    step(1)
    step(2)
    assert told() == []
    played.through = played.stream
    step(3)
    assert told() == ["1", "2"]


def test_a_step_of_several_chunks_says_its_rows(tmp_path: Path) -> None:
    played = Played()
    side = played.part(open=(0, 0), begin=(1, 1), compute=(1, 1), routes=(0, 0), send=(0, 0), land=(0, 0), finish=(0, 0), close=(0, 0))

    class Wide:
        def open(self, rows, places):
            side.open(4092, places)

        def begin(self, lane):
            played.stream += 2

        routes = compute = add = rounded = bring = landed = close = lambda self, *a: None

    wide = Wide()
    clock = clocked(str(tmp_path), 2, side, None, wide)
    assert clock is not None
    clock.event, clock.now = played.event, lambda: played.host
    for _ in range(2):
        wide.open(9000, 5)
        wide.begin(0)
        side.close()
    lines = (tmp_path / "prompt-clock-tp2.csv").read_text().splitlines()[1:]
    assert lines and all(line.startswith("1,9000,") for line in lines) and "1,9000,wide begin,1,2.000,0.000,0.000" in lines


def test_without_the_switch_nothing_is_touched() -> None:
    side = Played().part(open=(0, 0), begin=(0, 0))
    before = dict(vars(side))
    assert clocked("", 0, side, None, None) is None and vars(side) == before
