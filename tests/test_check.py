"""scripts/check.sh on slow drives: its two minutes are for the copies between the cards, not for reading the libraries; and the model needs an SSD."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/bash\n" + text)
    path.chmod(0o755)


def check(at: Path, rotates: int, **words: str) -> str:
    """What check.sh says on a machine with four free cards, whose Python takes two seconds to start the first time and none later."""
    for name in ("scripts/common.sh", "scripts/check.sh", "config/settings.env.example"):
        (at / name).parent.mkdir(exist_ok=True)
        (at / name).write_bytes((ROOT / name).read_bytes())
    program(at / "build/venv/bin/python", f'[ -e "{at}/read" ] || sleep 2; touch "{at}/read"\n[ "$2" = -c ] || echo 26.5\n')
    (at / "build/venv/.packages").touch()
    program(at / "bin/timeout", 'shift; exec /usr/bin/timeout 1 "$@"\n')  # one second here instead of two minutes
    program(at / "bin/python3.12", "echo 0,1,2,3\n")  # scripts/cards.py: four cards on one board
    program(at / "bin/nvidia-smi", "exit 0\n")  # no program on them
    program(at / "bin/lsblk", f"echo '   {rotates}'\n")
    env = {**os.environ, **words, "PATH": f"{at / 'bin'}:{os.environ['PATH']}"}
    return subprocess.run(["bash", at / "scripts/check.sh"], env=env, capture_output=True, text=True).stdout


def test_a_slow_drive_is_no_dead_link(tmp_path: Path) -> None:
    said = check(tmp_path, 0)
    assert "ok       the cards hand each other data undamaged; RAM reaches the four of them with 26.5 GB/s together" in said, said
    assert "an SSD" not in said, said


def test_the_model_does_not_go_on_a_hard_drive(tmp_path: Path) -> None:
    said = check(tmp_path, 1)
    assert f"MISSING  an SSD, best an NVMe, for the model: Linux takes the drive of {tmp_path} for a hard drive." in said, said


def test_an_ssd_that_linux_does_not_know_goes_on(tmp_path: Path) -> None:
    said = check(tmp_path, 1, MODEL_ON_SSD="1")
    assert "an SSD" not in said, said
