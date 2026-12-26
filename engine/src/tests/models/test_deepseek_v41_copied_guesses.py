# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_COPY_GUESSES without a card: its law by enumeration, its kernels as CPU code (csrc/v41copies/test_copies.py), and which rounds it is
asked in. The played boards of tests/v1/worker/test_v41_shadow_boards.py show where in a step it stands. On cards: test_copies.py --law."""

import itertools
import os
import subprocess
import sys
from collections import Counter
from fractions import Fraction as F
from functools import cache
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_deepseek_v41_block_check import judged, whole_round  # noqa: E402, F401
from test_deepseek_v41_max_coupling import GUESSES, SLOT, setting  # noqa: E402, F401

from vllm import envs  # noqa: E402

ROOT = Path(__file__).parents[2]
COPIES = ROOT / "csrc/v41copies"
BROKEN = ("OWN_END", "EARLIEST", "RUN_ON", "NO_GATE", "LOOKS_ON", "OLD_LAW", "FOREIGN")

# -- the law: three words, two guesses. P[a]: the target's law behind word a; Q[s][a]: the drafter's for guess s; the chat has COPY standing behind its end.
P = [[F(1, 2), F(1, 3), F(1, 6)], [F(1, 7), F(2, 7), F(4, 7)], [F(3, 5), F(1, 5), F(1, 5)]]
Q = [[[F(1, 4), F(5, 8), F(1, 8)]] * 3, [[F(2, 3), F(1, 6), F(1, 6)], [F(3, 8), F(1, 8), F(1, 2)], [F(1, 9), F(4, 9), F(4, 9)]]]
COPY, ANCHOR = (1, 2), 0


def only(word):
    return [F(x == word) for x in range(3)]


def proposals(how):
    """(the two guesses, the laws the check is told, its chance)"""
    for a, b in itertools.product(range(3), repeat=2):
        chance = Q[0][ANCHOR][a] * Q[1][a][b]
        told = [Q[0][ANCHOR], Q[1][a]]
        if a == COPY[0] and not (how == "looks at the second guess" and b == COPY[1]):
            b = COPY[1]
            if how != "keeps the drafter's law":
                told[1] = only(b)
            if how == "another rule for the whole round":
                told[0] = only(a)
        yield (a, b), told, chance


def text(how):
    """The law of the three words a round and the target behind it write."""
    law = Counter()

    def write(words, chance):
        if not chance:
            return
        if len(words) == 3:
            law[words] += chance
            return
        for x in range(3):
            write((*words, x), chance * P[words[-1] if words else ANCHOR][x])

    for guesses, told, chance in proposals(how):
        words = ()
        for x, q in zip(guesses, told):  # VLLM_V41_MAX_COUPLING: one after another
            p = P[words[-1] if words else ANCHOR]
            kept = min(F(1), p[x] / q[x])
            rest = [max(p[y] - q[y], F(0)) for y in range(3)]
            for y in range(3):
                if sum(rest):
                    write((*words, y), chance * (1 - kept) * rest[y] / sum(rest))
            words, chance = (*words, x), chance * kept
        write(words, chance)
    return law


def test_the_text_keeps_the_targets_law() -> None:
    right = {(a, b, c): P[ANCHOR][a] * P[a][b] * P[b][c] for a, b, c in itertools.product(range(3), repeat=3)}
    assert dict(text("as built")) == right
    for how in ("keeps the drafter's law", "looks at the second guess", "another rule for the whole round"):
        law = text(how)
        assert sum(law.values()) == 1 and dict(law) != right, how


# -- the kernels --------------------------------------------------------------------------------------------------------------------------------
@cache
def library(folder: Path, *broken: str) -> Path:
    subprocess.run(["bash", COPIES / "build.sh", folder, "cpu", *broken], check=True)
    return folder / "v41copies_cpu.so"


def texts(lib: Path, *more: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-B", COPIES / "test_copies.py", lib, "cpu", *more], capture_output=True, text=True, timeout=900, env=dict(os.environ))


def test_the_kernels_do_what_the_search_and_the_rule_say(tmp_path) -> None:
    done = texts(library(tmp_path), "--texts", "200")
    assert done.returncode == 0 and "RESULT OK" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_build_is_caught(tmp_path, name) -> None:
    done = texts(library(tmp_path, f"-DBREAK_{name}"), "--texts", "120")
    assert done.returncode != 0 and "Traceback" not in done.stderr, done.stdout + done.stderr


# -- which rounds -------------------------------------------------------------------------------------------------------------------------------
def test_it_is_asked_where_the_one_launch_choice_chose(judged, monkeypatch) -> None:  # noqa: F811
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")
    s, _, _ = judged
    s.model.greedy_graph = lambda hidden, anchor: torch.tensor(GUESSES)
    batches = []
    accept = type(s)._accept_from_shards
    monkeypatch.setattr(type(s), "_accept_from_shards", lambda self, *a: batches.append(a[3]) or accept(self, *a))

    def asked(temperature, structured=False, **states):
        whole_round(s, temperature, **states)
        batches[-1].has_structured_output_reqs = structured
        said = s.chosen_alone(batches[-1])
        assert s.chosen_alone(batches[-1]) is None  # once a step
        return said

    sampled, greedy = asked(1.0), asked(0.0)
    assert (sampled.slot, sampled.coupling) == (SLOT, s.model.max_coupling) and (greedy.slot, greedy.coupling) == (SLOT, None)
    assert asked(1.0, structured=True) is None and asked(1.0, top_p=0.9) is None
    whole_round(s, 1.0)
    assert s.chosen_alone(object()) is None  # another step's


def test_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_V41_COPY_GUESSES", raising=False)
    assert envs.VLLM_V41_COPY_GUESSES == 0 and len(GUESSES) == 5
