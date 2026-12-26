# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_PP_IN_PLACE and VLLM_V41_PP_OWN_QUARTER: what of a prompt chunk's hand-off is alive while a board computes.

Two boards of four CPU ranks. Real: both ends of the hand-off with its groups, and on each board GPUModelRunner's execute_model with its
tables and kernels (Triton's interpreter, the runner of test_v41_inputs_ahead.py). Played: the model and the scheduler. The model counts,
in the middle of a chunk, the bytes of every tensor of a hand-off's size that Python still holds; the sizes expected are arithmetic.
With VLLM_V41_HC_QUARTER beside them a chunk of 768 rows or more has only a quarter of its residual, in a place of its own."""

import gc
import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.models.deepseek_v41 import hc_quarter
from vllm.models.deepseek_v41.contract import stage_plans
from vllm.models.deepseek_v41.model import DeepseekV41ForCausalLM
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu import v41_pp_handoff as wire

pytestmark = pytest.mark.cpu_test
WIDTH, CHUNK = 256, 1024
SMALL = 1024  # bytes; what is smaller is not counted
CONFIG = NS(
    num_hidden_layers=40, hidden_size=WIDTH, kv_source_layer_ids=[2, 8, 14, 20], engram_layer_ids=[1, 14],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36], compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
)  # fmt: skip


def beside(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def words(rows: int, stamp: int) -> dict[str, torch.Tensor]:
    def some(n: int) -> torch.Tensor:
        return torch.arange(rows * n, dtype=torch.int32).mul_(65537).add_(stamp).view(torch.float32)

    return {"hidden": some(4 * WIDTH).view(rows, 4, WIDTH), "pre": some(4).view(rows, 4)}


def same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.view(torch.int32))


def alive(but: list[torch.Tensor]) -> int:
    """Bytes of the FP32 storages somebody holds, without those of ``but``."""
    gc.collect()
    known = {t.untyped_storage()._cdata for t in but}
    found = {}
    for t in gc.get_objects():
        if type(t) is torch.Tensor and t.dtype == torch.float32 and t.ndim in (1, 2, 3):
            storage = t.untyped_storage()
            if storage._cdata not in known and storage.nbytes() >= SMALL:
                found[storage._cdata] = storage.nbytes()
    return sum(found.values())


def counted(rows: int, cards: int) -> int:
    """A residual [rows, 4, WIDTH] and its weights [rows, 4], FP32, on so many cards."""
    return sum(n for n in (rows * 4 * WIDTH * 4 // cards, rows * 4 * 4 // cards) if n >= SMALL)


def board(rank: int, store: str, on: bool, by_engine: str, ahead: bool, chunks: list[int], quarter: bool) -> None:
    os.environ |= {
        "VLLM_V41_PP_IN_PLACE": str(int(on)), "VLLM_V41_PP_OWN_QUARTER": str(int(on)), "VLLM_V41_PP_RUN_AHEAD": str(int(ahead)),
        wire.BULK: by_engine, "VLLM_V41_PP_CONTROL_AHEAD": "1",
    }  # fmt: skip
    torch.set_num_threads(1)
    hc_quarter.ON = quarter
    if quarter:
        hc_quarter.lay(torch.zeros(4300 * 4 * WIDTH * 4, dtype=torch.uint8), WIDTH)
    dist.init_process_group("gloo", init_method=store, world_size=8, rank=rank)
    pp = GroupCoordinator([[i, i + 4] for i in range(4)], rank, "gloo", False)
    tp = GroupCoordinator([[0, 1, 2, 3], [4, 5, 6, 7]], rank, "gloo", False)
    tp.use_custom_op_call = False
    tp.device_communicator = DeviceCommunicatorBase(tp.cpu_group, torch.device("cpu"), tp.device_group, tp.unique_name)
    rails, steps = beside("test_v41_pp_wire"), beside("test_v41_inputs_ahead")
    wire.BulkTake = lambda _pp, peer, most: rails.CpuBulk(peer, most)
    wire.BulkSend = lambda _pp, peer: rails.CpuBulk(peer)
    steps.CHUNK, steps.LENGTH = CHUNK, 8192
    patch = pytest.MonkeyPatch()
    steps.host.__wrapped__(patch) if hasattr(steps.host, "__wrapped__") else steps.host.__pytest_wrapped__.obj(patch)

    stage, first = stage_plans(CONFIG, (0, 20))[rank // 4], rank < 4
    handoff = wire.LeanHandoff(pp, tp, stage, torch.device("cpu"), WIDTH, CHUNK, options=wire.handoff_options(True))
    chat = steps.Stage(2, 7, "0")
    runner = chat.runner
    runner.v41_in_place, runner.v41_run_ahead = on, False
    runner.v41_forward_launched = handoff.forward_launched if ahead and first else None
    runner.is_first_pp_rank, runner.is_last_pp_rank, runner.use_aux_hidden_state_outputs = first, not first, False
    runner.intermediate_tensors = (
        None if first
        else DeepseekV41ForCausalLM.make_empty_intermediate_tensors(
            NS(config=CONFIG, model=NS(stage=stage)), CHUNK, torch.float16, torch.device("cpu")
        )
    )  # fmt: skip
    runner.sampler = runner.prompt_logprobs_worker = MagicMock()  # the last board's; a chunk before the last samples nothing
    buffers = [] if first else list(runner.intermediate_tensors.tensors.values())
    if quarter:
        buffers.append(hc_quarter.room().block)

    def own(rows: int, whole: torch.Tensor) -> torch.Tensor:
        """This card's rows, in the room."""
        width = hc_quarter.width(rows)
        mine = whole[rank % 4 * width :][:width]
        return hc_quarter.room().rows(len(mine)).copy_(mine)

    def bytes_of(rows: int, cards: int) -> int:
        """Of a chunk's two tensors: whole on one card, or this card's quarter."""
        if cards == 1 or not hc_quarter.divided(rows):
            return counted(rows, cards)
        return hc_quarter.width(rows) * 4 * WIDTH * 4 + (rows * 4 if rows * 4 >= SMALL else 0)

    seen: list[int] = []
    gathered: list[int] = []
    gather_into = tp.device_communicator.all_gather_into

    def gathering(output, input_):
        gather_into(output, input_)
        gathered.append(alive(buffers))

    tp.device_communicator.all_gather_into = gathering

    def model(input_ids, positions, inputs_embeds, intermediate_tensors=None, **_):
        at = len(seen)
        rows = chunks[at]
        if first:
            seen.append(alive(buffers))  # what the last chunk's send still keeps
            sent = words(rows, at)
            if hc_quarter.divided(rows):
                return hc_quarter.OwnRows({**sent, "hidden": own(rows, sent["hidden"])})
            return IntermediateTensors(sent)
        assert isinstance(intermediate_tensors, hc_quarter.OwnRows) == hc_quarter.divided(rows)
        for name, want in words(rows, at).items():
            got = intermediate_tensors.tensors[name]
            if name == "hidden" and hc_quarter.divided(rows):
                width = hc_quarter.width(rows)
                want = want[rank % 4 * width :][:width]
            assert same(got, want), f"chunk {at}: {name}"
            assert got.data_ptr() == runner.intermediate_tensors.tensors[name].data_ptr()  # where the graphs read
            del got, want
        seen.append(alive(buffers))
        return torch.zeros(rows, 8, dtype=torch.float16)

    runner.model = model

    class Worker:
        """Worker.execute_model's lean way; nothing is sampled, a prompt's chunks need no answer."""

        execute_rows = 0

        def execute_model(self, output) -> None:
            assert handoff.execute(output, runner.execute_model, lambda rows, _: first and rows > 8) is None
            runner.execute_model_state = None

        def sample_tokens(self, _) -> None:
            pass

    prompt = chat.start(sum(chunks))
    chat.runner = Worker()
    for rows in chunks:
        chat.one((prompt, rows))
    handoff.close()

    if first:  # of the chunk before: a quarter, or the whole tensors the quarter lies in
        want = [0] + [bytes_of(rows, 4 if on else 1) for rows in chunks[:-1]]
    else:  # beside the input buffers: nothing, or the same chunk once more; of a divided one its weights, 64 KiB at most
        want = [rows * 4 * 4 if hc_quarter.divided(rows) else 0 if on else counted(rows, 1) for rows in chunks]
    assert seen == want, f"board {rank // 4}: {seen}, expected {want}"
    # Behind the gather of the residual and of its weights: the quarters that came, and without the switch the whole tensors beside
    # the input buffers. A divided residual came into its room and is not gathered: the weights alone, in a tensor of their own.
    want = []
    for rows in [] if first else chunks:
        came = counted(rows, 4)
        if hc_quarter.divided(rows):
            want.append(sum(n for n in (rows * 4, rows * 16) if n >= SMALL))
            continue
        want += [came if on else came + rows * 4 * WIDTH * 4, came if on else came + counted(rows, 1)]
    assert gathered == want, f"board {rank // 4}, gathering: {gathered}, expected {want}"
    patch.undo()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize(("by_engine", "ahead"), [("0", False), ("1", True), ("check", False)])
@pytest.mark.parametrize(("on", "quarter"), [(False, False), (True, False), (True, True)])
def test_what_a_chunk_leaves_alive(tmp_path: Path, on: bool, quarter: bool, by_engine: str, ahead: bool) -> None:
    chunks = [1024, 1023, 9, 1024, 877, 300]
    mp.start_processes(
        board, args=((tmp_path / "store").as_uri(), on, by_engine, ahead, chunks, quarter), nprocs=8, start_method="spawn"
    )


@pytest.mark.parametrize("name", [wire.IN_PLACE, wire.OWN_QUARTER])
def test_neither_without_the_lean_hand_off(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=f"{name} requires {wire.SWITCH}=1"):
        wire.handoff_options(False)


def test_a_buffer_of_another_shape_is_refused() -> None:
    take = object.__new__(wire.PendingReceive)
    field = wire.TensorField("hidden", (4, WIDTH), torch.float32)
    for name, value in dict(
        step=wire.ForwardStep(3, 100, 0), schema=(field,), tp=NS(device_communicator=NS(all_gather_into=None)),
    ).items():  # fmt: skip
        object.__setattr__(take, name, value)
    for place in (torch.zeros(99, 4, WIDTH), torch.zeros(100, 4, WIDTH, dtype=torch.float16)):
        with pytest.raises(RuntimeError, match="input buffer of hidden"):
            take._gather_into({"hidden": torch.zeros(100 * WIDTH)}, {"hidden": place})
