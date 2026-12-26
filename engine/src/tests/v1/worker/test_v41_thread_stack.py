# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_THREAD_STACK through the worker's own start and the runner's own end of warm-up. Only the driver is played: its limit, its free
memory (163,840 threads times the limit less, as card test cx1 found it on a V100) and what is started after it. That the driver raises the
limit for a program that needs more, and that the words stay: tools/exl3_8card/kernels/test_thread_stack.py."""

import contextlib
import logging
from types import SimpleNamespace as NS

import pytest
import torch

from vllm import envs
from vllm.models.deepseek_v41 import thread_stack
from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import model_runner

pytestmark = pytest.mark.cpu_test
THREADS, OWN, TOTAL = 163_840, 1024, 32_494 << 20


class Reached(Exception):
    """The start went on to NCCL and the process groups."""


@pytest.fixture
def card(monkeypatch):
    """What the driver was asked, in order, and the limit it holds."""
    driver = NS(limit=OWN, asked=[])

    def call(name, *arguments):
        if name == "cuCtxSetLimit":
            which, value = arguments
            driver.asked.append((name, which, value.value))
            driver.limit = value.value
        else:
            into, which = arguments
            assert (name, which) == ("cuCtxGetLimit", 0)
            into._obj.value = driver.limit

    def went_on(*a, **k):
        driver.asked.append("process groups")
        raise Reached

    monkeypatch.setattr(thread_stack, "_cuda", call)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: driver.asked.append("wait"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (TOTAL - (151 << 20) - THREADS * driver.limit, TOTAL))
    monkeypatch.setattr(torch.accelerator, "set_device_index", lambda device: driver.asked.append("card chosen"))
    monkeypatch.setattr(gpu_worker, "init_worker_distributed_environment", went_on)
    monkeypatch.setattr(type(gpu_worker.current_platform), "check_if_supports_dtype", lambda self, dtype: None)
    monkeypatch.setattr(thread_stack.logger, "propagate", True)
    return driver


def start(monkeypatch, stack, board="0", no_nccl=False, places=0):
    said = dict(VLLM_V41_THREAD_STACK=stack, VLLM_V41_BOARD=board, VLLM_V41_PP_NO_NCCL=no_nccl, VLLM_V41_ONE_SPLIT=False, VLLM_V41_RAM_PLACES=places)
    for name, value in said.items():
        monkeypatch.setattr(envs, name, value, raising=False)
    worker = gpu_worker.Worker.__new__(gpu_worker.Worker)
    worker._v41_lean_enabled, worker.local_rank, worker.rank = False, 0, 0
    worker.device_config, worker.model_config, worker.vllm_config = NS(device_type="cuda"), NS(dtype=torch.float16), None
    worker.parallel_config = NS(distributed_executor_backend="external_launcher", data_parallel_backend="mp", nnodes_within_dp=1)
    worker.distributed_init_method = None
    worker.init_device()


def test_unset_asks_the_driver_nothing(monkeypatch, card):
    with pytest.raises(Reached):
        start(monkeypatch, None, "1", True)
    assert card.asked == ["card chosen", "process groups"] and card.limit == OWN


@pytest.mark.parametrize(
    "stack, board, no_nccl, given", [(168, "1", True, 133), (0, "1", True, 160), (832, "0", False, 30), (832, "1", True, 30), (1024, "0", False, 0)]
)
def test_lowered_once_between_the_card_and_the_process_groups(monkeypatch, card, caplog, stack, board, no_nccl, given):
    with caplog.at_level(logging.INFO), pytest.raises(Reached):
        start(monkeypatch, stack, board, no_nccl)
    assert card.asked == ["card chosen", "wait", ("cuCtxSetLimit", 0, stack), "process groups"]
    assert f"stacks of {stack} bytes a thread, {given} MiB given back" in caplog.text


@pytest.mark.parametrize("board", ["0", "check", "1"])
def test_a_single_board_has_nothing_to_hand_on(monkeypatch, card, board):
    """With the experts in host memory there is one stage, so no pair of boards has a communicator: the board's own kernel is enough."""
    with pytest.raises(Reached if board == "1" else ValueError):
        start(monkeypatch, 168, board, places=100)
    assert card.limit == (168 if board == "1" else OWN)


@pytest.mark.parametrize(
    "stack, board, no_nccl",
    [(168, "0", False), (168, "1", False), (168, "0", True), (168, "check", True), (831, "0", True), (-1, "1", True), (1025, "1", True)],
)
def test_refused_where_an_nccl_program_would_take_it_back(monkeypatch, card, stack, board, no_nccl):
    """BOARD=check runs NCCL beside the board's own kernel; the pair of boards has a communicator without PP_NO_NCCL."""
    with pytest.raises(ValueError, match="VLLM_V41_THREAD_STACK"):
        start(monkeypatch, stack, board, no_nccl)
    assert card.asked == ["card chosen"] and card.limit == OWN


@pytest.mark.parametrize("stack", [None, 168])
def test_the_end_of_warm_up_says_what_a_program_made_of_it(monkeypatch, card, caplog, stack):
    """Before the card's limit is worked out from what then lies outside the allocator."""
    from vllm.distributed import utils
    from vllm.models.deepseek_v41 import alloc_grow, card_limit, contract

    monkeypatch.setattr(envs, "VLLM_V41_THREAD_STACK", stack, raising=False)
    monkeypatch.setattr(utils, "get_worker_rank_suffix", lambda: "rank 3")
    monkeypatch.setattr(contract, "worker_seats", lambda stages, cards: [NS(shared=False, share=1)] * 8)
    monkeypatch.setattr(alloc_grow, "apply", lambda *a: None)
    monkeypatch.setattr(card_limit, "apply", lambda *a: thread_stack.logger.info("limit worked out"))
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda *a: None)

    def capture(*a, **k):
        card.limit = 224  # a program of warm-up asked for so much

    runner = NS(
        cudagraph_manager=NS(needs_capture=lambda: True, capture=capture), _check_graph_capture_headroom=lambda free: None, _ple_offload_connector=None,
        maybe_setup_dummy_loras=lambda config: contextlib.nullcontext(), lora_config=None, model=None, input_buffers=None, intermediate_tensors=None,
        block_tables=None, attn_groups=None, kv_cache_config=None, use_aux_hidden_state_outputs=False, v41_multi_seq=None, speculator=None, v41_ram=None,
        model_state=object.__new__(model_runner.DeepseekV41ModelState), device=None, parallel_config=NS(pipeline_parallel_size=2, tensor_parallel_size=4, rank=3),
    )
    with caplog.at_level(logging.INFO):
        model_runner.GPUModelRunner.capture_model(runner)
    said = [r.getMessage() for r in caplog.records if "a thread after warm-up" in r.getMessage() or r.getMessage() == "limit worked out"]
    assert said == (["VLLM_V41_THREAD_STACK: 224 bytes a thread after warm-up (rank 3)"] if stack else []) + ["limit worked out"]
