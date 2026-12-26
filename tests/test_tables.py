"""The figures of the pages are arithmetic over the bench's file; the expected values here are worked out by hand."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import speed_tables

ROOT = Path(__file__).resolve().parent.parent
MACHINE = {"part": "machine", "engine": "e", "processor": "P", "cores": 12, "ram_gib": 512, "ram_shared_gib": 271, "ram_available_gib": 90, "temperature": 0.0, "utc": "2026-12-25T00:00:00Z"}


def cell(part: str, *, tokens: int, seconds: float, rounds: int, experts: int, first: float = 0.5, prompt: int = 200, **more: object) -> dict:
    return {"part": part, "rate": [round((tokens - 1) / seconds, 1)], "written": [tokens], "write_s": [seconds], "first_s": [first], "prompt": [prompt],
            "counted": {"all": {"spec_decode_num_drafts": rounds}, "writing": {"spec_decode_num_drafts": rounds, "ram_experts": experts}, "now": {}}, **more}


def bench(tmp_path: Path, *rows: dict) -> speed_tables.Bench:
    file = tmp_path / "bench.jsonl"
    file.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return speed_tables.Bench([file])


def test_writing_by_kind(tmp_path: Path) -> None:
    b = bench(tmp_path, MACHINE, cell("kinds", kind="code", number=1, tokens=1001, seconds=10.0, rounds=400, experts=36_000),
              cell("kinds", kind="code", number=2, tokens=501, seconds=10.0, rounds=200, experts=18_000))
    # 100 and 50 tok/s: median 75. 1,500 tokens in 600 rounds: 2.50 a round; 20 s in 600 rounds: 33.3 ms; 54,000 experts in 600 rounds: 90.
    assert speed_tables.by_kind(b).splitlines()[-1] == "| Code | 2 | 75.0 | 50.0 to 100.0 | 2.50 | 33.3 | 90 |"


def test_writing_by_kind_with_a_bench_at_temperature_one(tmp_path: Path) -> None:
    b = bench(tmp_path, MACHINE, cell("kinds", kind="code", number=1, tokens=1001, seconds=10.0, rounds=400, experts=36_000))
    (tmp_path / "warm").mkdir()
    warm = bench(tmp_path / "warm", MACHINE | {"temperature": 1.0}, cell("kinds", kind="code", number=1, tokens=601, seconds=10.0, rounds=300, experts=36_000),
                 cell("kinds", kind="code", number=2, tokens=801, seconds=10.0, rounds=300, experts=36_000))
    # 60 and 80 tok/s: median 70.
    head, _, row = speed_tables.by_kind(b, warm).splitlines()
    assert "at temperature 1" in head
    assert row == "| Code | 1 | 100.0 | 100.0 | 70.0 | 2.50 | 25.0 | 90 |"


def test_three_full_chats(tmp_path: Path) -> None:
    b = bench(tmp_path, MACHINE, {"part": "full", "chats": 3, "prompt": [523_000, 522_998, 523_002], "first_s": [100.0, 300.5, 200.0], "found": [3, 3, 3], "rate": [None] * 3})
    # 1,569,000 tokens in 300.5 s: 5,221 a second.
    assert speed_tables.full(b).splitlines()[-1] == "| 3 | 523,000 | 300.5 s | 5,221 | 3 of 3 |"


def test_two_chats_at_once(tmp_path: Path) -> None:
    b = bench(tmp_path, MACHINE, {"part": "chats", "kind": "code", "context": 8192, "chats": 2, "first_s": [2.0, 7.0], "write_s": [10.0, 15.0], "written": [1001, 1001], "rate": [100.0, 66.7], "longest_gap_s": [2.9, 7.79], "prompt": [8192, 8192]},
              {"part": "chats", "kind": "prose", "context": 8192, "chats": 2, "first_s": [2.5, 5.0], "write_s": [20.0, 20.0], "written": [1001, 1001], "rate": [50.0, 50.0], "longest_gap_s": [5.9, 5.9], "prompt": [8192, 8192]})
    # 2,000 tokens from second 2 to second 22: 100 a second, not 100.0 + 66.7. The prose: 2,000 from 2.5 to 25: 89. The longest pause of the four answers is 7.79 s.
    assert speed_tables.together(b, 8192).splitlines()[-1] == "| 2 | 66.7 to 100.0 | 100 | 50.0 | 89 | 2.0 to 7.0 s | 7.8 s |"


def test_experts_a_round(tmp_path: Path) -> None:
    rows = [cell("kinds", kind="code", number=n, tokens=101, seconds=2.0, rounds=r, experts=e) for n, r, e in ((1, 40, 3_600), (2, 60, 5_400))]
    # The keeper saw 90 of the 100 rounds, 3,600 layers, which asked for 78,300 experts: 870 a round.
    for r, layers, experts in zip(rows, (1_600, 2_000), (34_800, 43_500), strict=True):
        r["counted"]["writing"] |= {"ram_card_layers": layers, "ram_card_experts": experts}
    assert speed_tables.missing(rows) == "90 of 870"
    assert speed_tables.missing([cell("kinds", kind="code", number=1, tokens=101, seconds=2.0, rounds=0, experts=0)]) == "-"


def test_reading_by_length(tmp_path: Path) -> None:
    rows = [cell("lengths", kind=k, context=32768, tokens=1001, seconds=10.0, rounds=400, experts=0, first=s, prompt=32_000) for k, s in (("code", 8.0), ("prose", 10.0), ("legal", 8.0))]
    # 4,000, 3,200 and 4,000 tokens a second: 3,733 on the mean.
    assert speed_tables.by_length(bench(tmp_path, MACHINE, *rows)).splitlines()[-1] == "| 32K | 3,733 | 8.0 to 10.0 s | 100.0 | 100.0 | 100.0 |"


def test_two_machines_do_not_go_into_one_table(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="INCONCLUSIVE"):
        bench(tmp_path, MACHINE, MACHINE | {"processor": "another"})


def test_the_page_of_switches_is_that_of_the_settings() -> None:
    done = subprocess.run([sys.executable, str(ROOT / "tools/switches.py"), "--check"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
