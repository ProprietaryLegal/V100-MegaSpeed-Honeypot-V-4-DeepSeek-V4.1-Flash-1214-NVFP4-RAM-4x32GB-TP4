# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_FORMS (vllm/triton_utils/v41_forms.py): after one life of a worker that met a few sizes, the next life compiles nothing
inside a step and brings no program to the card there, whatever sizes come between. Real programs of a turn, the real compiler, real
processes; only the card is a stand-in (nothing is launched), so the forms come from real tensors' addresses, not from the module
under test. The programs must be the ones a worker without the switch makes. Six builds broken on purpose must be seen."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm.triton_utils import v41_forms
from vllm.triton_utils.v41_forms import Form, closure, form_of

LIFE = r'''
import json, random, sys
from types import SimpleNamespace
from pathlib import Path
import torch, triton
from triton import knobs
from triton.backends.compiler import GPUTarget
from triton.runtime import driver
driver.set_active(SimpleNamespace(get_current_device=lambda: 0, get_current_stream=lambda d: 0, get_current_target=lambda: GPUTarget("cuda", 70, 32),
    launcher_cls=lambda src, metadata: lambda *a: None,
    utils=SimpleNamespace(load_binary=lambda name, *a: (on_card.append(name) or 1, 1, 0, 0, 1024), get_device_properties=lambda d: {"max_shared_mem": 98304})))
torch.cuda.current_device = lambda: 0
on_card = []
job = json.loads(sys.argv[1])
source = Path(job["module"]).read_text()
if job["broken"]:
    old, new = job["broken"]; assert source.count(old) == 1, old; source = source.replace(old, new)
forms = type(sys)("forms"); forms.__file__ = job["module"]; sys.modules["forms"] = forms; exec(compile(source, job["module"], "exec"), forms.__dict__)
forms.SEED = Path(job["seed"])  # not the one that comes with the engine
from vllm.model_executor.kernels.deepseek_v41_compression import _begin
from vllm.models.deepseek_v41.index_topk import _seg_count
if any(what[0] == "sample" for what in job["launches"]):  # the server's last stage has it from its start
    from vllm.v1.sample.ops.topk_topp_triton import _topk_topp_kernel
used = {}
def begin(n):
    p, at, meta = torch.zeros(4096, dtype=torch.int64), torch.zeros(2, dtype=torch.int64), torch.zeros(4, dtype=torch.int64)
    used["begin", n] = _begin[(1,)](p[:n], at, meta, N=n, BLOCK=triton.next_power_of_2(n))
def count(width, stride, shift):
    s, v = torch.zeros(8, dtype=torch.float16), torch.zeros(64, dtype=torch.bool)
    used["count", width, stride, shift] = _seg_count[(6, 2)](s, torch.zeros(6, dtype=torch.int64), v[shift:], width, stride, torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32),
        triton.cdiv(width, 4096), RATIO=2, K=512, SEGMENT=4096, BLOCK=1024)
def sample(rows):
    f = lambda *shape: torch.zeros(*shape, dtype=torch.float32)
    _topk_topp_kernel[(rows,)](f(rows, 129280), 129280, f(rows, 129280), f(256), f(256), f(rows), f(rows), BATCH_SIZE=rows, MASK_VALUE=-float("inf"), VOCAB_SIZE=129280,
        BLOCK_SIZE=8192, BLOCK_SIZE_TRUNC=4096, TOPK_ENABLED=False, TOPP_ENABLED=True, REFERENCE_ROWS=torch.zeros(rows, dtype=torch.bool))
def launch(what):
    {"begin": begin, "count": count, "sample": sample}[what[0]](*what[1:])
if job["on"]: forms.open_book(job["stage"], 0, 4, job["stages"])
begin(4)
counts = forms.book.prepare() if job["on"] else {}
late = []; before = knobs.runtime.jit_post_compile_hook
def made(**call):
    if not call["is_manual_warmup"]: late.append(call["fn"].name)
    return before(**call) if before else None
knobs.runtime.jit_post_compile_hook = made
on_card.clear()
for what in job["launches"]: launch(what)
import triton.runtime.jit as jit
have = {k: v.hash for f in (_begin, _seg_count) for k, v in f.device_caches[0][0].items()}
print("RESULT", json.dumps({"late": late, "loads": on_card, "counts": counts, "have": have}))
'''
FIRST = [["begin", n] for n in (1, 2, 60, 4092)] + [
    ["count", 5000, 5000, 0], ["count", 65536, 65536, 5], ["count", 80000, 80004, 0], ["count", 4096, 4100, 0]
]  # fmt: skip
SECOND = [["begin", n] for n in (3, 5, 17, 32, 33, 100, 128, 200, 493, 893, 1500, 2049, 4092)] + [
    ["count", 6000, 6016, 9], ["count", 70000, 70001, 1], ["count", 262144, 262144, 0], ["count", 262144, 262145, 3], ["count", 4000, 4000, 2]
]  # fmt: skip


def life(cache: Path, launches, on=True, broken=None, stage=0, stages=2, seed="none"):
    """One worker's life: start, warm-up, preparation, the launches of its turns."""
    job = {"module": v41_forms.__file__, "launches": launches, "on": on, "broken": broken, "stage": stage, "stages": stages, "seed": str(seed)}
    env = {k: v for k, v in os.environ.items() if k != "TRITON_INTERPRET"} | {"TRITON_CACHE_DIR": str(cache)}
    out = subprocess.run([sys.executable, "-B", "-c", LIFE, json.dumps(job)], capture_output=True, text=True, env=env)
    lines = [line for line in out.stdout.splitlines() if line.startswith("RESULT ")]
    if not lines:
        raise RuntimeError(out.stderr[-1500:])
    return json.loads(lines[-1][7:])


@pytest.fixture(scope="module")
def first(tmp_path_factory):
    """The first life of a fresh install, and its cache."""
    cache = tmp_path_factory.mktemp("cache")
    return cache, life(cache, FIRST)


def copied(first, tmp_path):
    subprocess.run(["cp", "-r", str(first[0]) + "/.", str(tmp_path)], check=True)
    return tmp_path


def test_the_first_life_meets_them_and_the_second_does_not(first, tmp_path):
    assert len(first[1]["late"]) == 7  # begin 1, 2, 64, 4096 less the warm-up's 4; four counts
    cache = copied(first, tmp_path)
    again = life(cache, SECOND)
    assert again["late"] == [] == again["loads"] and again["counts"]["refused"] == again["counts"]["program not in this process"] == 0
    plain = life(tmp_path / "plain", SECOND, on=False)
    assert plain["late"] and plain["loads"], "without the switch these launches compile and load"
    assert all(again["have"][key] == made for key, made in plain["have"].items()), "the programs a worker makes today"
    third = life(cache, SECOND)
    assert third["counts"] == again["counts"], "a prepared form is not written down as one that was asked for"


@pytest.mark.parametrize(
    "broken",
    [
        ('dtype.itemsize if value == "" else 0', "0"),
        ("range(min(numbers).bit_length() - 1, max(numbers).bit_length())", "range(0)"),
        ("= itertools.product(*columns)", "= [f.words for f in seen]"),
        ("(16 if value == \"D\" else 7)", "7"),
        ("if self.alone or stage == self.stage", "if self.alone or stage != self.stage"),
        ("                made.run  # noqa: B018  Triton puts a program on the card when this is first read\n", ""),
    ],
    ids=["every address on 16", "no sizes between", "only what was seen", "no number divisible by 16", "the other stage's book", "made, not on the card"],
)  # fmt: skip
def test_broken_builds_are_seen(first, tmp_path, broken):
    cache = copied(first, tmp_path)
    try:
        seen = life(cache, SECOND, broken=broken)
        assert seen["late"] or seen["loads"], "not seen"
    except RuntimeError as e:
        assert "the stand-ins gave another form" in str(e)


def test_a_program_with_an_infinite_constant_is_prepared_too(tmp_path):
    """The first answer with a top-p after every start: its program masks with -inf (READ in sweep1 and sweep2, 30 ms on the second board)."""
    cache, answer = tmp_path / "cache", [["sample", 1]]
    assert life(cache, answer, stage=1)["late"] == ["_topk_topp_kernel"]
    again = life(cache, answer, stage=1)
    assert again["late"] == [] == again["loads"] and again["counts"]["refused"] == again["counts"]["program not in this process"] == 0
    old = ('re.sub(r"\\binf\\b", "1e999", key[:cut])', "key[:cut]")  # as it was: both lives make it inside the step
    lives = [life(tmp_path / "old", answer, stage=1, broken=old)["late"] for _ in range(2)]
    assert lives == [["_topk_topp_kernel"]] * 2, "not seen"
    with pytest.raises(RuntimeError, match="not a form"):
        life(cache, answer, stage=1, broken=old)  # an engine from before this line does not start on a book with such a form


def test_a_stage_prepares_its_own_book(first, tmp_path):
    assert life(copied(first, tmp_path), [], stage=1)["counts"]["forms"] == 1  # what its own warm-up asked for


def test_one_stage_takes_the_books_of_all(first, tmp_path):
    """Its layers are those of both stages, and what it meets anew goes into its own book."""
    def of_the_second(name: str) -> Path:
        cache = tmp_path / name
        cache.mkdir()
        book = copied(first, cache) / "v41_forms" / "pp0.jsonl"
        book.write_text(book.read_text().replace('"stage": 0', '"stage": 1'))
        book.rename(book.with_name("pp1.jsonl"))
        return cache

    of_two, alone = life(of_the_second("two"), SECOND), life(of_the_second("one"), SECOND, stages=1)
    assert of_two["loads"], "a server's first stage does not know what only the second has met"
    assert alone["late"] == [] == alone["loads"] and alone["counts"]["refused"] == 0
    assert (tmp_path / "two" / "v41_forms" / "pp0.jsonl").exists() and not (tmp_path / "one" / "v41_forms" / "pp0.jsonl").exists()
    assert life(of_the_second("broken"), SECOND, stages=1, broken=("self.alone or ", ""))["loads"], "not seen"


def test_a_fresh_install_with_a_seed(first, tmp_path, monkeypatch, capsys):
    """The books of a server become the file that comes with the engine; the next install makes the programs when it starts."""
    monkeypatch.setattr(v41_forms, "SEED", tmp_path / "seed.jsonl")
    v41_forms.main([str(first[0])])
    lines = v41_forms.SEED.read_text().splitlines()
    assert len(lines) == 8 and all(set(json.loads(line)) == {"stage", "module", "name", "key"} for line in lines)
    fresh = life(tmp_path / "fresh", SECOND, seed=v41_forms.SEED)
    assert fresh["late"] == [] == fresh["loads"] and fresh["counts"]["made"] > 8
    assert not (tmp_path / "fresh" / "v41_forms" / "pp0.jsonl").exists(), "nothing was asked for that the seed did not bring"
    # From such an install the seed is written again: what it brought stays in it, for both stages.
    (tmp_path / "fresh" / "v41_forms" / "pp1.jsonl").write_text(Form("m", "f", (("i32", ""),), "{}").line(1))
    v41_forms.main([str(tmp_path / "fresh")])
    assert set(lines) < set(v41_forms.SEED.read_text().splitlines()) and {s for s, _ in v41_forms.read([v41_forms.SEED])} == {0, 1}
    (tmp_path / "fresh" / "v41_forms" / "pp1.jsonl").write_text(Form("m", "f", (("constexpr", "/disk/x"),), "{}").line(1))
    with pytest.raises(ValueError, match="a path in a form"):
        v41_forms.main([str(tmp_path / "fresh")])
    with pytest.raises(FileNotFoundError):
        v41_forms.main([str(tmp_path)])


def test_combinations():
    a = Form("m", "f", (("*i1", "D"), ("i32", ""), ("constexpr", 4)), "{}")
    b = Form("m", "f", (("*i1", ""), ("i32", "D"), ("constexpr", 64)), "{}")
    other = Form("m", "f", (("*i1", ""), ("i32", "D"), ("constexpr", 64)), "{'num_warps': 4}")
    assert len(closure([a])) == 1 and len(closure([a, b])) == 8 and len(closure([a, b, other])) == 9
    c = Form("m", "f", (("*i1", ""), ("i32", "D"), ("constexpr", 16)), "{}")
    assert {f.words[2][1] for f in closure([a, b, c]).values()} == {4, 8, 16, 32, 64}
    assert all(form_of("m", "f", f.key) == f for f in closure([a, b, c, other]).values())
    assert form_of("m", "f", "[('constexpr', int8)]{}") is None  # a type is no plain value
    for key in ("[('constexpr', -inf)]{}", "[('constexpr', inf), ('i32', '')]{'num_warps': 4}"):
        assert form_of("m", "f", key).key == key
    assert form_of("m", "f", "[('constexpr', 'inf')]{}") is None  # a text; none of our programs has one


def test_the_seed_that_comes_with_the_engine():
    """Made by v41_forms.main from the books of two servers: every line a form of a program that this engine has."""
    root = Path(v41_forms.__file__).parents[2]
    forms = {(form.module, form.name) for _, form in v41_forms.read([v41_forms.SEED])}
    lost = [(m, n) for m, n in forms if f"def {n}(" not in (root / f"{m.replace('.', '/')}.py").read_text()]
    assert forms and not lost, lost


def test_every_word_of_the_seed_has_a_stand_in_that_triton_reads_as_that_word():
    """measured a seed with block_table.py's uint64 pointers stopped a server's start, KeyError 'u64'."""
    from triton._C.libtriton import native_specialize_impl
    from triton.backends.compiler import BaseBackend

    words = {word for form in closure(form for _, form in v41_forms.read([v41_forms.SEED])).values() for word in form.words}
    assert ("*u64", "D") in words
    for kind, value in words:
        if kind != "constexpr":
            read = native_specialize_impl(BaseBackend, v41_forms.stand_in((kind, value)), kind.startswith("*k"), value is not None, True)
            assert tuple(read) == (kind, value)
