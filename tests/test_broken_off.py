"""scripts/convert.sh after a download of the ready model that was broken off: the small lists can be there without the large files."""
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def program(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)


@pytest.mark.parametrize(("lost", "made"), [("", set()), ("engram.bin", {"engram.py"}), ("experts/L39-r3-hot.bin", {"experts.py"})])
def test_a_list_alone_is_no_model(tmp_path: Path, lost: str, made: set[str]) -> None:
    (tmp_path / "convert").mkdir()
    (tmp_path / "scripts").mkdir()
    (tmp_path / "config").mkdir()
    for name in ("scripts/common.sh", "scripts/convert.sh", "config/weights.txt"):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    settings = (ROOT / "config/settings.env.example").read_text()
    (tmp_path / "config/settings.env").write_text(settings)
    checkpoint, model = tmp_path / "models/checkpoint", tmp_path / "models/converted"
    (model / "experts").mkdir(parents=True)
    checkpoint.mkdir()
    for line in (ROOT / "config/weights.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            (checkpoint / line.split()[3]).touch()
            (checkpoint / (line.split()[3] + ".ok")).touch()
    large = ["engram.bin", *(f"experts/L{layer:02d}-r{card}-hot.bin" for layer in range(40) for card in range(4))]
    for name in ["dense.gguf", "DeepSeek-V4.1-Flash-1214-dense8.safetensors", "engram.json", "experts/manifest.json", *large]:
        if name != lost:
            (model / name).touch()
    # The converters and the programs of the machine it asks for: here only which converter was called matters.
    program(tmp_path / "build/venv/bin/python", f'basename "$1" >> "{tmp_path}/called"\n')
    for name in ("gcc-14", "g++-14"):
        program(tmp_path / "bin" / name, "exit 0\n")
    program(tmp_path / "bin/df", "echo Avail; echo 9999\n")
    subprocess.run(["bash", tmp_path / "scripts/convert.sh"], check=True, env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    assert set((tmp_path / "called").read_text().split()) - {"drafter.py"} == made
