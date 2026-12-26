# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_START_ROWS: how long the engine's trial run at start is, and what it makes for itself.

Real: GPUModelRunner.profile_run and _dummy_run, the model's empty hand-off, the room of VLLM_V41_HC_QUARTER.
Played: execute_model, which looks at what it is handed. The sizes expected are arithmetic: a residual is rows x 4 x width x 4 bytes."""

import importlib
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm import envs
from vllm.models.deepseek_v41 import hc_quarter
from vllm.models.deepseek_v41.contract import stage_plans
from vllm.models.deepseek_v41.model import DeepseekV41ForCausalLM
from vllm.v1.worker.gpu import model_runner

pytestmark = pytest.mark.cpu_test
WIDTH, LONGEST = 256, 4096
CONFIG = NS(
    num_hidden_layers=40, hidden_size=WIDTH, kv_source_layer_ids=[2, 8, 14, 20], engram_layer_ids=[1, 14],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36], compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
)  # fmt: skip


@pytest.fixture
def start(monkeypatch):
    """start(stage, rows, kv) -> what the trial run of that board was handed."""
    monkeypatch.setattr(hc_quarter, "ON", True)
    monkeypatch.setattr(hc_quarter, "_room", None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    hc_quarter.lay(torch.zeros(4300 * 4 * WIDTH * 4, dtype=torch.uint8), WIDTH)

    def run(stage: int, rows: int, kv: int | None = 1 << 28):
        monkeypatch.setattr(envs, "VLLM_V41_START_ROWS", rows, raising=False)
        plan = stage_plans(CONFIG, (0, 20))[stage]
        model = NS(config=CONFIG, model=NS(stage=plan))
        model.make_empty_intermediate_tensors = lambda batch_size, dtype, device: (
            DeepseekV41ForCausalLM.make_empty_intermediate_tensors(model, batch_size, dtype, device)
        )
        runner = object.__new__(model_runner.GPUModelRunner)
        runner.max_num_tokens, runner.max_num_reqs, runner.v41_multi_seq = LONGEST, 4, object()
        runner.cache_config, runner.model_config = NS(kv_cache_memory_bytes=kv), NS(dtype=torch.float16)
        runner.device, runner.kv_connector, runner.model = torch.device("cpu"), Mock(), model
        runner.parallel_config, runner.eplb = NS(enable_eplb=False), Mock()
        runner.is_first_pp_rank, runner.is_last_pp_rank = stage == 0, False
        runner.intermediate_tensors = (
            None if stage == 0
            else model.make_empty_intermediate_tensors(hc_quarter.ROWS, torch.float16, runner.device)
        )  # fmt: skip
        seen = []

        def execute(schedule, intermediate_tensors, **how):
            assert how == dict(dummy_run=True, skip_attn_for_dummy_run=True, is_profile=True)
            kept = set() if stage == 0 else {t.untyped_storage()._cdata for t in runner.intermediate_tensors.tensors.values()}
            handed = {} if intermediate_tensors is None else intermediate_tensors.tensors
            own = {k: t.untyped_storage().nbytes() for k, t in handed.items() if t.untyped_storage()._cdata not in kept}
            seen.append((schedule.total_num_scheduled_tokens, sum(schedule.num_scheduled_tokens.values()), {k: len(t) for k, t in handed.items()}, own))

        runner.execute_model = execute
        runner.profile_run()
        (only,) = seen
        return only

    return run


def test_off_is_the_longest_step_and_a_whole_residual_of_its_own(start):
    assert start(0, 0) == (LONGEST, LONGEST, {}, {})
    rows, sum_, handed, own = start(1, 0)
    assert (rows, sum_) == (LONGEST, LONGEST)
    assert handed == {"hidden": LONGEST, "pre": LONGEST}
    assert own["hidden"] == LONGEST * 4 * WIDTH * 4  # 320 MiB at the model's width of 5,120
    assert start(1, 0, kv=None)[0] == LONGEST  # it may size the KV cache


def test_a_short_trial_run_uses_the_room_and_makes_nothing(start):
    assert start(0, 1024) == (1024, 1024, {}, {})
    assert start(1, 1024) == (1024, 1024, {"hidden": 1024, "pre": 1024}, {})


def test_it_is_refused_where_it_would_size_the_kv_cache_or_is_no_prompt(start):
    for kv in (None, 0):
        with pytest.raises(ValueError, match="needs kv_cache_memory_bytes"):
            start(0, 1024, kv=kv)
    for rows in (-1, 1, 8, LONGEST + 1):
        with pytest.raises(ValueError, match="expected 0 or 9 to 4096 rows"):
            start(1, rows)
    assert start(1, 9)[0] == 9 and start(1, LONGEST)[0] == LONGEST


def test_the_switch_reads_a_number_and_is_off_by_default(monkeypatch):
    fresh = importlib.import_module("vllm.envs")
    read = fresh.environment_variables["VLLM_V41_START_ROWS"]
    monkeypatch.delenv("VLLM_V41_START_ROWS", raising=False)
    assert read() == 0
    monkeypatch.setenv("VLLM_V41_START_ROWS", "1024")
    assert read() == 1024
