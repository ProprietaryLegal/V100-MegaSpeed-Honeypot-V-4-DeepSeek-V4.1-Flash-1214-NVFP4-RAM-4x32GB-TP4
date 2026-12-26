# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ALLOC_GROW: the setting is made once, by the runner's own end of warm-up, after
the last graph and before the card limit is measured; off, nothing is called."""

import contextlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from vllm.distributed import utils
from vllm.models.deepseek_v41 import alloc_grow
from vllm.v1.worker.gpu import model_runner as runner


@pytest.fixture
def calls(monkeypatch):
    seen = []

    def note(name, value=None):
        return lambda *a, **k: (seen.append((name, *(x for x in a if isinstance(x, str)))), value)[1]

    monkeypatch.setenv("VLLM_PP_LAYER_PARTITION", "20,20")
    monkeypatch.setenv("VLLM_V41_CARD_LIMIT_MIB", "30600")
    for name in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "VLLM_V41_ALLOC_GROW"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(utils, "get_worker_rank_suffix", lambda: "PP0_TP0")
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch._C, "_accelerator_setAllocatorSettings", note("set"))
    for name, value in dict(
        synchronize=None, empty_cache=None, mem_get_info=(4000 << 20, 32494 << 20), memory_reserved=9000 << 20,
        set_per_process_memory_fraction=None, reset_peak_memory_stats=None, memory_stats={"num_alloc_retries": 0},
        memory_snapshot=[],
    ).items():
        monkeypatch.setattr(torch.cuda, name, note(name, value))
    return seen


def end_of_warm_up(calls):
    me = SimpleNamespace(
        v41_ram=None,  # no experts in host memory
        cudagraph_manager=SimpleNamespace(
            needs_capture=lambda: True, capture=lambda *a, **k: calls.append(("capture",))
        ),
        _check_graph_capture_headroom=lambda free: None, _ple_offload_connector=None,
        maybe_setup_dummy_loras=lambda c: contextlib.nullcontext(), lora_config=None, model=None,
        input_buffers=None, intermediate_tensors=None, block_tables=None, attn_groups=None,
        kv_cache_config=None, use_aux_hidden_state_outputs=False, v41_multi_seq=None, speculator=None,
        model_state=object.__new__(runner.DeepseekV41ModelState), device=None,
        parallel_config=SimpleNamespace(pipeline_parallel_size=2, tensor_parallel_size=4, rank=0),
    )
    runner.GPUModelRunner.capture_model(me)
    return me.model_state


def test_on_it_is_set_between_the_last_graph_and_the_card_limit(calls, monkeypatch):
    monkeypatch.setenv("VLLM_V41_ALLOC_GROW", "1")
    end_of_warm_up(calls)
    names = [c[0] for c in calls]
    assert calls.count(("set", "expandable_segments:True")) == names.count("set") == 1
    here = names.index("set")
    assert "capture" in names[:here] and "capture" not in names[here:]
    # The old free pieces go first, and nothing still runs that uses one.
    assert [n for n in names[:here] if n in ("synchronize", "empty_cache")][-2:] == ["synchronize", "empty_cache"]
    assert names.index("set_per_process_memory_fraction") > here


def test_off_nothing_is_called(calls, monkeypatch):
    end_of_warm_up(calls)
    off = [c[0] for c in calls]
    assert "set" not in off and "empty_cache" not in off
    calls.clear()
    monkeypatch.setenv("VLLM_V41_ALLOC_GROW", "0")
    end_of_warm_up(calls)
    assert [c[0] for c in calls] == off


@pytest.mark.parametrize("name", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_another_setting_is_refused_before_anything_changes(calls, monkeypatch, name):
    monkeypatch.setenv("VLLM_V41_ALLOC_GROW", "1")
    monkeypatch.setenv(name, "max_split_size_mb:64")
    with pytest.raises(ValueError, match=f"unset {name}"):
        end_of_warm_up(calls)
    assert "set" not in [c[0] for c in calls]


def test_the_real_pytorch_takes_the_setting():
    """In a process of its own: the setting is one for the whole process."""
    code = (
        "import sys, torch; put = torch._C._accelerator_setAllocatorSettings; put(sys.argv[1])\n"
        "try: put('no_such_setting:True')\n"
        "except (ValueError, RuntimeError): print('knows its names')"
    )
    done = subprocess.run([sys.executable, "-c", code, alloc_grow.SETTING], capture_output=True, text=True)
    assert (done.returncode, done.stdout.strip()) == (0, "knows its names"), done.stderr
