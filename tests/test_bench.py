"""tools/bench.py beside a played server; what the program v41ram prints is what it printed beside a real one."""
import json
import re
import sys
import threading
from pathlib import Path

import bench
import pytest

EARLY = """{"turns": 5023, "experts": 11949, "routes": 14996, "ms": 4010.871, "card_layers": 181347, "places": 6176, "shared_blocks": 72049, "shared_quarters": [25, 26, 26, 26, 26, 26, 26, 27, 26, 26, 26, 24]}"""


class Played:
    """A server that answers at once and has counted 7 rounds more whenever it is asked."""

    rounds = 0

    def counters(self) -> dict[str, float]:
        self.rounds += 7
        return {"spec_decode_num_drafts": self.rounds}

    def chat(self, messages: list, thinking: bool, temperature: float, longest: int, first: threading.Event) -> str:
        first.set()
        return messages[0]["content"]


def test_counts_are_subtracted_and_states_are_not(tmp_path: Path) -> None:
    early = json.loads(EARLY)
    late = early | {"turns": 6034, "experts": 13544, "places": 6170, "shared_quarters": [24, *early["shared_quarters"][1:]]}
    # The first look says EARLY, every later one what the program had counted when the next question was through.
    program = tmp_path / "program.py"
    program.write_text(f"from pathlib import Path\nseen = Path({str(tmp_path / 'seen')!r})\nprint({json.dumps(late)!r} if seen.exists() else {json.dumps(early)!r})\nseen.touch()\n")
    asker = bench.Bench(Played(), tmp_path / "out", 0.0, [sys.executable, str(program)], False)
    answers, counted = asker.run([bench.Job([{"role": "user", "content": "a"}]), bench.Job([{"role": "user", "content": "b"}])])
    assert answers == ["a", "b"]
    # 6,034 - 5,023 and 13,544 - 11,949, by hand
    assert (counted["all"]["ram_turns"], counted["all"]["ram_experts"], counted["all"]["spec_decode_num_drafts"]) == (1011, 1595, 14)
    assert counted["now"] == {"ram_places": 6170, "ram_shared_quarters": late["shared_quarters"]}
    assert counted["reading"].keys() == counted["writing"].keys() == counted["all"].keys() == {"spec_decode_num_drafts", *(f"ram_{k}" for k in early)} - set(counted["now"])
    json.dumps(counted)


class Reader(Played):
    """Reads every note but the ones it is told to miss, and says the words it read."""

    def __init__(self, missed: str = "") -> None:
        self.missed, self.prompts = missed, []

    def tokens(self, text: str) -> list[int]:
        return list(range(4000))

    def text(self, tokens: list[int]) -> str:
        return " ".join(f"w{t}" for t in tokens)

    def chat(self, messages: list, thinking: bool, temperature: float, longest: int, first: threading.Event) -> bench.Answer:
        first.set()
        self.prompts.append(messages[0]["content"])
        words = [word for drawer, word in re.findall(r"drawer (\d) is (\S+)\.", messages[0]["content"]) if drawer != self.missed]
        return bench.Answer(prompt=523_000, marks=[(100.0, 1), (100.5, 30)], text="\n".join(words))


def test_three_full_chats_name_what_was_hidden_in_them(tmp_path: Path) -> None:
    server = Reader()
    bench.Bench(server, tmp_path / "out", 0.0, [], False).full()
    row = json.loads((tmp_path / "out").read_text())
    assert (row["part"], row["chats"], row["found"], row["prompt"]) == ("full", 3, [3, 3, 3], [523_000] * 3)
    assert all(len(re.findall(r"drawer \d is", p)) == 3 for p in server.prompts)
    assert len(set(re.findall(r"drawer \d is (\S+)\.", " ".join(server.prompts)))) == 9  # no chat can know a word from another


def test_a_full_chat_that_lost_a_part_stops_the_bench(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="hidden"):
        bench.Bench(Reader(missed="2"), tmp_path / "out", 0.0, [], False).full()


def test_a_chat_that_writes_beside_a_long_read(tmp_path: Path) -> None:
    """The writer writes 100 tokens a second for 5 s, then the long prompt is there for 10 s and it writes 20 a second with one pause of 2 s; then it goes on."""
    now = bench.time.perf_counter()

    class Two(Reader):
        def chat(self, messages: list, thinking: bool, temperature: float, longest: int, first: threading.Event, past_end: bool = False) -> bench.Answer:
            first.set()
            if not past_end:
                return bench.Answer(prompt=131_000, marks=[(10.0, 1), (10.1, 16)], began=now + 5.0)
            marks = [(t / 10, 10 * t) for t in range(1, 51)] + [(5 + t / 10, 500 + 2 * t) for t in range(1, 101) if not 40 < t < 60] + [(20.0, 6000)]
            return bench.Answer(prompt=60, marks=marks, began=now)

    bench.time, real = type("T", (), {"sleep": staticmethod(lambda s: None), "perf_counter": staticmethod(bench.time.perf_counter)}), bench.time
    try:
        bench.Bench(Two(), tmp_path / "out", 0.0, [], False).beside(131_072)
    finally:
        bench.time = real
    row = json.loads((tmp_path / "out").read_text())
    assert (row["part"], row["writers"], row["read_s"], row["rate_before"]) == ("beside", 1, 10.0, [100.0])
    assert abs(row["rate_during"][0] - 20.0) < 0.5
    assert row["longest_gap_s"] == [2.0]
