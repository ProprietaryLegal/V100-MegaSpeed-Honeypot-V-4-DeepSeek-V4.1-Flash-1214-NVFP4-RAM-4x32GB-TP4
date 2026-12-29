"""scripts/check.sh: the two minutes it gives the cards are for the copies between them, not for a slow drive that reads the libraries the first time."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


def test_a_slow_drive_is_no_dead_link(tmp_path: Path) -> None:
    for name in ("scripts/common.sh", "scripts/check.sh", "config/settings.env.example"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    (tmp_path / "build/venv/bin").mkdir(parents=True)
    (tmp_path / "build/venv/.packages").touch()
    # The first start of this Python takes two seconds, every later one none; the limit is one second here instead of two minutes.
    program(tmp_path / "build/venv/bin/python", f'[ -e "{tmp_path}/read" ] || sleep 2; touch "{tmp_path}/read"\n[ "$2" = -c ] || echo 26.5\n')
    program(tmp_path / "bin/timeout", 'shift; exec /usr/bin/timeout 1 "$@"\n')
    program(tmp_path / "bin/python3.12", "echo 0,1,2,3\n")  # scripts/cards.py: four cards on one board
    program(tmp_path / "bin/nvidia-smi", "exit 0\n")  # no program on them
    env = {**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"}
    said = subprocess.run(["bash", tmp_path / "scripts/check.sh"], env=env, capture_output=True, text=True).stdout
    assert "ok       the cards hand each other data undamaged; RAM reaches the four of them with 26.5 GB/s together" in said, said
