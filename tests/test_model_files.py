"""A file of the model is gone after scripts/model.sh had finished: start.sh names it, model.sh fetches it again and only it. The scripts run as
they are, in a folder of their own with a list of two small files. Only curl is ours: it hands out the file that the address names."""
import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = {"dense.gguf": b"d" * 70, "experts/L14-r1-hot.bin": b"e" * 90}


@pytest.fixture
def run(tmp_path: Path) -> SimpleNamespace:
    for folder in ("scripts", "config"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    page, stubs = tmp_path / "page", tmp_path / "stubs"
    for name, data in FILES.items():
        (page / name).parent.mkdir(parents=True, exist_ok=True)
        (page / name).write_bytes(data)
    rows = [f"a/page revision {name} {name} {len(data)} {hashlib.sha256(data).hexdigest()}" for name, data in FILES.items()]
    (tmp_path / "config/model.txt").write_text("# a list\n" + "\n".join(rows) + "\n")
    folders = {"BUILD_DIR": "build", "CHECKPOINT_DIR": "checkpoint", "MODEL_DIR": "model", "STATE_DIR": "state"}
    lines = (tmp_path / "config/settings.env.example").read_text().splitlines()
    lines = [f"{key}={folders[key]}" if (key := line.partition("=")[0]) in folders else line for line in lines]
    (tmp_path / "config/settings.env").write_text("\n".join(lines) + "\n")
    for built in ("build/venv/.engine", "build/kernels/source", "build/bin/source"):
        (tmp_path / built).parent.mkdir(parents=True)
        (tmp_path / built).touch()
    stubs.mkdir()
    (stubs / "curl").write_text(f'#!/bin/bash\nwhile [ $# -gt 1 ]; do [ "$1" != -o ] || out=$2; shift; done\ncp "{page}/${{1#*/resolve/revision/}}" "$out"\n')
    (stubs / "nvidia-smi").write_text("#!/bin/bash\nexit 1\n")
    for stub in stubs.iterdir():
        stub.chmod(0o755)

    def script(name: str) -> tuple[int, str]:
        done = subprocess.run(["bash", tmp_path / "scripts" / name], capture_output=True, text=True, env={**os.environ, "PATH": f"{stubs}:{os.environ['PATH']}"})
        return done.returncode, done.stdout + done.stderr

    return SimpleNamespace(script=script, model=tmp_path / "model")


@pytest.mark.parametrize("damage", ["gone", "cut short", "a link to nowhere"])
def test_a_lost_file_is_named_and_fetched_again(run: SimpleNamespace, damage: str) -> None:
    code, said = run.script("model.sh")
    assert code == 0 and "the model is ready" in said and said.count("download ") == 2, said
    lost = run.model / "experts/L14-r1-hot.bin"
    lost.unlink()
    if damage == "cut short":
        lost.write_bytes(b"e" * 40)
    if damage == "a link to nowhere":
        lost.symlink_to("/nowhere/L14-r1-hot.bin")
    code, said = run.script("start.sh")
    assert code == 1 and "experts/L14-r1-hot.bin is missing or cut short" in said, said
    code, said = run.script("model.sh")
    if damage == "cut short":  # a file of other bytes is never replaced silently: it is put aside, and the next start fetches the right one
        assert code == 1 and "experts/L14-r1-hot.bin is not the published file" in said, said
        code, said = run.script("model.sh")
    assert code == 0 and "the model is ready" in said and "download dense.gguf" not in said, said
    assert lost.read_bytes() == FILES["experts/L14-r1-hot.bin"]


def test_a_whole_model_is_not_touched(run: SimpleNamespace) -> None:
    run.script("model.sh")
    code, said = run.script("model.sh")
    assert code == 0 and "download " not in said and "checked " not in said, said
    code, said = run.script("start.sh")
    assert "is missing or cut short" not in said, said


@pytest.mark.parametrize("linked", ["the folder", "the files"])
def test_what_a_link_leads_to_stays_as_it_is(run: SimpleNamespace, tmp_path: Path, linked: str) -> None:
    """Another build's experts, cut otherwise, behind a link in this model's folder: it may be serving from them. They keep their names and what is in them."""
    theirs = tmp_path / "another build"
    theirs.mkdir()
    (theirs / "L14-r1-hot.bin").write_bytes(b"x" * 80)
    (theirs / "L14-r1-cold.bin").write_bytes(b"x" * 10)
    before = {file.name: file.read_bytes() for file in theirs.iterdir()}
    experts = run.model / "experts"
    if linked == "the folder":
        experts.parent.mkdir()
        experts.symlink_to(theirs)
    else:
        experts.mkdir(parents=True)
        for file in theirs.iterdir():
            (experts / file.name).symlink_to(file)
    for _ in range(2):
        code, said = run.script("model.sh")
        assert code == 1 and f"a link leads to {theirs}/L14-r1-hot.bin" in said, said
        assert {file.name: file.read_bytes() for file in theirs.iterdir()} == before
    (theirs / "L14-r1-hot.bin").write_bytes(FILES["experts/L14-r1-hot.bin"])  # now it is the published one
    code, said = run.script("model.sh")
    assert code == 0 and "the model is ready" in said, said
    assert (theirs / "L14-r1-cold.bin").read_bytes() == b"x" * 10
