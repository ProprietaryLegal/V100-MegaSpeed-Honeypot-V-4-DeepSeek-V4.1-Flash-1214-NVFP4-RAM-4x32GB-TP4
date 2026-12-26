# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_BLOCK_CHECK through a real round of V41DSparkSpeculator, and its kernels on the CPU (csrc/v41five: law.py, test_five.py). No card."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_deepseek_v41_max_coupling import GUESSES, SLOT, SLOTS, Library, one_round, read, setting, speculator  # noqa: E402, F401

from vllm import envs  # noqa: E402
from vllm.model_executor.kernels import v41five_bind as five  # noqa: E402
from vllm.models.deepseek_v41 import block_check  # noqa: E402
from vllm.models.deepseek_v41 import dspark as dspark_model  # noqa: E402
from vllm.models.deepseek_v41.block_check import BlockCheck  # noqa: E402
from vllm.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM  # noqa: E402
from vllm.v1.spec_decode import coupled_draw  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.dspark.v41 import V41DSparkSpeculator  # noqa: E402

FIVE = Path(__file__).parents[2] / "csrc/v41five"
FRESH, KEYED = SLOT, SLOT + five.KEYED
BROKEN = ("NO_CARRY", "SHARED_NOISE", "NO_SUBTRACTION", "PEEK", "PLACE_NOISE", "ONE_NUMBER", "DRAWS_STAY")


class Five(Library):
    """Keeps what the two launches were given; the arguments they share with v41emc.so have the same names."""

    five_open = Library.emc_open
    five_check = Library.emc_check

    def five_draw(self, a, stream):
        self.temperatures = a.scale, a.keyed
        return self.emc_draw(a, stream)


@pytest.fixture
def judged(setting, monkeypatch):  # noqa: F811
    monkeypatch.setattr(block_check, "torch", sys.modules["vllm.models.deepseek_v41.max_coupling"].torch)
    s, _, calls = speculator(False)
    library = Five()
    s.model.max_coupling = BlockCheck(s.model._draft_tokens, SLOTS, 0.85, 0.7, [16, 32, 48, 64], library)
    s._model_state.keys_np = np.arange(1000, 1000 + SLOTS)
    return s, library, calls


def whole_round(s, temperature, **states):
    """one_round, then what try_sample_target does with its answer."""
    accept = s._accept_from_shards
    given = {}

    def keep(*a):
        given["batch"] = a[3]
        return accept(*a)

    s._accept_from_shards = keep
    out = one_round(s, temperature, **states)
    s._accept_from_shards = lambda *a: out
    s._keyed_verify_fallback = lambda *a, **k: "all_greedy"  # not this test's road
    V41DSparkSpeculator.try_sample_target(s, None, None, None, given["batch"], None)
    del s._accept_from_shards, s._keyed_verify_fallback
    return out


def slots(library):
    return [x[4] for x in library.seen if x[0] == "draw"]


def test_a_plain_round_is_drawn_and_judged_here(judged, monkeypatch):
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")
    s, library, calls = judged
    out = whole_round(s, 1.0)
    assert [x[0] for x in library.seen] == ["open", "draw", "check"] and calls == []
    assert slots(library) == [FRESH] and library.temperatures == (pytest.approx(0.85), pytest.approx(0.7))
    c = s.model.max_coupling
    assert library.seen[2] == ("check", 6, 6, SLOT, 1000 + SLOT, [300, 301, 302, 303, 304, 305], [42, *GUESSES], 1.0, c.score.data_ptr(), c.drawn.data_ptr())
    assert out.sampled_token_ids.tolist() == [[7, 11, 99, 0, 0, 0]] and out.num_sampled.tolist() == [3]
    assert s._shard_round


def test_a_request_checked_by_the_keyed_choice_gets_its_noise_from_the_second_round_on(judged):
    s, library, _ = judged
    whole_round(s, 1.0, top_p=0.9)
    whole_round(s, 1.0, top_p=0.9)
    assert slots(library) == [FRESH, KEYED]
    s._model_state.keys_np[SLOT] = 77  # another request in this slot
    whole_round(s, 1.0)
    whole_round(s, 1.0)
    assert slots(library)[2:] == [FRESH, FRESH]


def test_a_request_that_comes_back_to_a_plain_temperature_is_judged_here_again(judged):
    s, library, _ = judged
    for states in ({"grammar": object()}, {}, {}):
        whole_round(s, 1.0, **states)
    assert slots(library) == [FRESH, KEYED, FRESH]


def test_a_greedy_round_never_comes_near_it(judged):
    s, library, calls = judged
    s.model.greedy_graph = lambda hidden, anchor: torch.tensor(GUESSES)
    whole_round(s, 0.0)
    assert [x[0] for x in library.seen] == ["open"] and calls == [("accept", 0.0)]


def test_the_switch(monkeypatch):
    d = DSparkDeepseekV41ForCausalLM.__new__(DSparkDeepseekV41ForCausalLM)
    torch.nn.Module.__init__(d)
    d._draft_tokens = "picks"
    monkeypatch.delenv("VLLM_V41_BLOCK_CHECK", raising=False)
    monkeypatch.delenv("VLLM_V41_MAX_COUPLING", raising=False)
    assert envs.VLLM_V41_BLOCK_CHECK == 0
    monkeypatch.setenv("VLLM_V41_BLOCK_CHECK", "0.85")
    with pytest.raises(ValueError, match="needs VLLM_V41_MAX_COUPLING=1"):
        d.prepare_max_coupling(4)
    monkeypatch.setenv("VLLM_V41_MAX_COUPLING", "1")
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")
    for name, value in (("_COUPLED_SHARD", True), ("_COUPLED_SHARD_CHECK", False), ("require_one_split", lambda *a: None),
                        ("get_pp_group", lambda: type("G", (), {"world_size": 2})()), ("get_tensor_model_parallel_world_size", lambda: 4),
                        ("build_max_coupling", lambda *a: ("one by one", *a)), ("build_block_check", lambda *a: ("together", *a))):
        monkeypatch.setattr(dspark_model, name, value)
    monkeypatch.setattr(coupled_draw, "ENABLED", True)
    monkeypatch.setattr(coupled_draw, "DRAFT_TEMP_SCALE", 0.7)
    d.prepare_max_coupling(4)
    assert d.max_coupling == ("together", "picks", 4, 0.85, 0.7)
    monkeypatch.setenv("VLLM_V41_BLOCK_CHECK", "0")
    d.prepare_max_coupling(4)
    assert d.max_coupling == ("one by one", "picks", 4, 0.7)


def test_the_two_structures_are_the_kernels(tmp_path):
    assert five.load(library(tmp_path)).five_sizes(1) == ctypes.sizeof(five.Draw)


def library(folder, *broken):
    subprocess.run(["bash", str(FIVE / "build.sh"), str(folder), "cpu", *broken], check=True, capture_output=True, text=True)
    return folder / "v41five_cpu.so"


def run(program, *args):
    return subprocess.run([sys.executable, "-B", str(FIVE / program), *map(str, args)], capture_output=True, text=True, env=os.environ | {"OMP_NUM_THREADS": "2"})


def test_the_rule_keeps_the_law():
    done = run("law.py", "--texts", 4000, "--rounds", 50)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


def test_the_kernels_follow_the_rule(tmp_path):
    done = run("test_five.py", library(tmp_path), "cpu", "--rounds", 40, "--chain", 0)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_build_is_found(name, tmp_path):
    done = run("test_five.py", library(tmp_path, f"-DBREAK_{name}"), "cpu", "--rounds", 40, "--chain", 0, "--expect-broken")
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-2000:]
