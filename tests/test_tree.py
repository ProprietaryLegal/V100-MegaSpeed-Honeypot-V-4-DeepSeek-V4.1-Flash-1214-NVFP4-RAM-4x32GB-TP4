"""What one part of this tree says about another."""
import ast
import hashlib
import lzma
import re
import shutil
from pathlib import Path

import build

ROOT = Path(__file__).resolve().parent.parent
PAGES = [p for p in ROOT.rglob("*.md") if not {"src", "LICENSES", "build", ".git"} & set(p.relative_to(ROOT).parts)]


def test_every_library_has_its_sources_and_a_place_of_its_own(tmp_path: Path) -> None:
    table = build.libraries()
    place = build.Place(ROOT / "engine/src", {}, tmp_path, Path("/site"), Path("/bench"))
    shutil.copytree(ROOT / "kernels", tmp_path / "src")
    for at, step in sorted({(lib.at, step) for lib in table.values() for step in lib.prepare}):
        build.PREPARE[step](place.engine, tmp_path / "src" / at)  # the pinned files of the engine, cut and patched as for a build
    lost = [f"{lib.name}: {name}" for lib in table.values() for name in lib.sources + lib.include
            if not (name.startswith("@site") or place.path(name, place.path(lib.at, tmp_path / "src")).exists())]
    assert not lost
    places = [place.target(lib) for lib in table.values()]
    assert len(places) == len(set(places)) > 40


def test_the_store_fits_the_room_the_scripts_ask_for() -> None:
    header = (ROOT / "engine/src/csrc/v41ram/mailbox.h").read_text()
    record = int(re.search(r"static_assert\(kRecord == ([\d']+)\)", header)[1].replace("'", ""))
    gib = 15360 * 4 * record / 2**30
    room = int(re.search(r"^RAM_STORE_GIB=(\d+)$", (ROOT / "scripts/common.sh").read_text(), re.M)[1])
    assert gib < room < gib + 2  # the factors and the mailbox take a few MiB
    assert f"{record:,} bytes" in (ROOT / "docs/design.md").read_text()
    assert f"{gib:.0f} GiB" in (ROOT / "README.md").read_text() + (ROOT / "RUNNING.md").read_text()


def test_the_8_bit_matrices_have_one_name_and_are_those_the_engine_takes() -> None:
    name = next(line.split()[1] for line in (ROOT / "config/converted.sha256").read_text().splitlines() if line.endswith(".safetensors"))
    assert f"VLLM_V41_DENSE8=$MODEL_DIR/{name}\n" in (ROOT / "scripts/engine_env.sh").read_text()
    assert f'convert dense8.py "$CHECKPOINT_DIR" "$MODEL_DIR/{name}"' in (ROOT / "scripts/convert.sh").read_text()
    tree = ast.parse((ROOT / "convert/dense8.py").read_text())
    ours = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign) and node.targets[0].id == "MATRICES")
    engine = (ROOT / "engine/src/vllm/models/deepseek_v41/dense8.py").read_text()
    assert ours == {name: (int(n), int(k)) for name, n, k in re.findall(r'Matrix\("([\w.]+)", (\d+), (\d+), [01]\)', engine)}


def test_the_texts_are_those_their_page_names() -> None:
    page = (ROOT / "tools/texts/README.md").read_text()
    files = sorted((ROOT / "tools/texts").glob("*.xz"))
    assert len(files) == 2
    for file in files:
        row = next(line for line in page.splitlines() if f"`{file.name}`" in line)
        assert hashlib.sha256(lzma.decompress(file.read_bytes())).hexdigest() in row


def test_every_link_inside_the_tree_leads_somewhere() -> None:
    lost = []
    for page in PAGES:
        for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text()):
            if re.match(r"[a-z]+:", target):
                continue
            path, _, heading = target.partition("#")
            file = (page.parent / path).resolve() if path else page
            if not file.exists():
                lost.append(f"{page.relative_to(ROOT)} -> {target}")
            elif heading and file.suffix == ".md":
                named = {re.sub(r"[^\w\- ]", "", line.lstrip("# ").lower()).replace(" ", "-") for line in file.read_text().splitlines() if line.startswith("#")}
                if heading not in named:
                    lost.append(f"{page.relative_to(ROOT)} -> {target}")
    assert not lost


def test_the_settings_are_switches_of_the_engine() -> None:
    known = (ROOT / "engine/src/vllm/envs.py").read_text()
    source = "\n".join(p.read_text() for p in (ROOT / "engine/src/vllm").rglob("*.py"))
    names = re.findall(r"^(VLLM_\w+)=", (ROOT / "config/engine.env").read_text(), re.M)
    assert len(names) > 100
    assert [n for n in names if n not in known and n not in source] == []
