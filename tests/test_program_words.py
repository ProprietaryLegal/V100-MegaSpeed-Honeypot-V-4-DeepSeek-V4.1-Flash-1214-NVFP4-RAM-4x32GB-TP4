"""The words scripts/ram.sh starts the program with, from the settings of config/engine.env that the server's workers read too."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LANE = "0,12,1,13,3,15,4,16,6,18,7,19,9,21,10,22/also=2,14,5,17,8,20,11"
# In the program's place: it writes its words down, one a line, and says that it is ready (mailbox.h, Head: the third number is 1).
PROGRAM = """#!/usr/bin/env bash
printf '%s\\n' "$@" > "$(dirname "$0")/words"
printf '\\0\\0\\0\\0\\0\\0\\0\\0\\1\\0\\0\\0' > "$2/box"
while sleep 0.1; do :; done
"""


def begin(at: Path, settings: str, keeper_cpu: str = "23") -> tuple[int, str, list[str]]:
    """`ram.sh begin` and `ram.sh end` in a tree of their own with these lines in config/engine.env: how it ended, what it said, the program's words."""
    for name in ("scripts/common.sh", "scripts/ram.sh", "config/settings.env.example"):
        (at / name).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / name, at / name)
    (at / "config/settings.env").write_text((at / "config/settings.env.example").read_text().replace("/dev/shm/volta-4x", str(at / "ram")))
    (at / "config/engine.env").write_text(settings)
    (at / "scripts/cores.py").write_text(f"print('LANE={LANE}\\nSERVER_CPUS=2,5\\nKEEPER_CPU={keeper_cpu}\\nBOX_NODE=1')\n")
    (at / "ram").mkdir()
    (at / "ram/store").touch()
    (at / "build/bin").mkdir(parents=True)
    (at / "build/venv/bin").mkdir(parents=True)
    (at / "build/venv/bin/python").symlink_to(sys.executable)
    program = at / "build/bin/v41ram"
    program.write_text(PROGRAM)
    program.chmod(0o755)
    ran = subprocess.run(["bash", at / "scripts/ram.sh", "begin"], capture_output=True, text=True, timeout=30)
    subprocess.run(["bash", at / "scripts/ram.sh", "end"], check=True, timeout=30)
    words = at / "build/bin/words"
    return ran.returncode, ran.stdout + ran.stderr, words.read_text().splitlines() if words.exists() else []


def said(at: Path, *words: str) -> list[str]:
    return ["--dir", str(at / "ram"), "--packs", str(at / "models/converted/experts"), "--box-node", "1", *words]


def test_the_program_is_told_what_the_workers_are_told(tmp_path: Path) -> None:
    code, _, words = begin(tmp_path, "# a comment\nVLLM_V41_RAM_FORGET=0.998\nVLLM_V41_RAM_HURRY=1000,96\nVLLM_V41_RAM_KEEPER=1\nVLLM_V41_RAM_TURNS=1\n")
    assert code == 0
    assert words == said(tmp_path, "--lane", LANE + "/turns=1", "--keeper", f"core=23 state={tmp_path}/state/experts.state forget=0.998 hurry=1000 most=96")


def test_what_is_not_set_is_not_said(tmp_path: Path) -> None:
    code, _, words = begin(tmp_path, "VLLM_V41_RAM_KEEPER=1\n", keeper_cpu="")
    assert code == 0
    assert words == said(tmp_path, "--lane", LANE, "--keeper", f"state={tmp_path}/state/experts.state")


def test_the_places_of_hurry_may_be_left_out(tmp_path: Path) -> None:
    code, _, words = begin(tmp_path, "VLLM_V41_RAM_HURRY=500\nVLLM_V41_RAM_KEEPER=1\n")
    assert code == 0
    assert words == said(tmp_path, "--lane", LANE, "--keeper", f"core=23 state={tmp_path}/state/experts.state hurry=500")


@pytest.mark.parametrize("settings", ["VLLM_V41_RAM_FORGET=0.996\n", "VLLM_V41_RAM_KEEPER=0\nVLLM_V41_RAM_TURNS=0\n"])
def test_without_the_keeper_only_the_lane(tmp_path: Path, settings: str) -> None:
    code, _, words = begin(tmp_path, settings)
    assert code == 0
    assert words == said(tmp_path, "--lane", LANE)


def test_hurry_without_the_keeper_is_refused(tmp_path: Path) -> None:
    code, told, words = begin(tmp_path, "VLLM_V41_RAM_HURRY=1000,96\n")
    assert (code, words) == (1, [])
    assert "needs VLLM_V41_RAM_KEEPER=1" in told
