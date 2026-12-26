# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_CHATS without a card: which requests are one chat, and what the keeper reads of it in the file that the workers write."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.test_v41_ram_ask import frame
from vllm.model_executor.layers.fused_moe.experts.v41ram import config
from vllm.model_executor.layers.fused_moe.experts.v41ram.chats import KNOWN, Chats, Numbers
from vllm.sampling_params import SamplingParams
from vllm.v1.core.sched.output import NewRequestData, SchedulerOutput
from vllm.v1.request import Request

ROOT = Path(__file__).parents[2]


def text(seed: int, n: int) -> list[int]:
    return np.random.default_rng(seed).integers(5, 120_000, n).tolist()


def out(step: str | None = None, rows: int = 6, new: dict[str, list[int]] | None = None, done: tuple[str, ...] = (), stopped: tuple[str, ...] = ()) -> SchedulerOutput:
    """A step as the scheduler says it, with its own classes."""
    said = SchedulerOutput.make_empty()
    said.scheduled_new_reqs = [
        NewRequestData.from_request(Request(name, prompt, SamplingParams(max_tokens=9), None), block_ids=([],), prefill_token_ids=prompt) for name, prompt in (new or {}).items()
    ]
    said.finished_req_ids, said.preempted_req_ids = set(done), set(stopped)
    if step is not None:
        said.num_scheduled_tokens = {step: rows}
    return said


def test_a_chat_goes_on_over_its_requests():
    numbers, rules = Numbers(), text(1, 4_000)  # what every chat of a harness begins with
    a, b = rules + text(2, 700), rules + text(3, 900)
    assert numbers.step(out("a1", new={"a1": a})) == 1
    assert numbers.step(out("b1", new={"b1": b})) == 2  # it begins alike, and is another chat
    assert [numbers.step(out(name)) for name in ("a1", "b1", "a1")] == [1, 2, 1]
    # The next request writes the opened answer at the end of the last prompt otherwise, and then the answer and a new question.
    longer = a[:-2] + text(4, 500)
    assert numbers.step(out("b1", done=("a1",))) == 2
    assert numbers.step(out("a2", new={"a2": longer})) == 1
    assert numbers.step(out("a3", new={"a3": longer + text(5, 80)})) == 3  # while a2 writes nothing goes on with it: a second request beside it
    assert numbers.step(out(None, done=("a2", "a3", "b1"))) is None  # nothing runs in such a step
    assert numbers.step(out("a4", new={"a4": longer + text(5, 80) + text(6, 90)})) == 3  # of two that it begins with, the longer one
    assert numbers.step(out("c", new={"c": a[:4_600] + text(7, 900)})) == 4  # part of a chat only: it begins with neither a2's prompt nor a3's


def test_the_starts_measuring_step_is_nobodys():
    """long-3 ended here: the runner measures the card with a step whose request nobody sent."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    class Taken(Exception):
        pass

    def execute_model(output, **kwargs):
        steps.append(output)
        raise Taken

    steps, runner = [], SimpleNamespace(max_num_reqs=3, decode_query_len=6, v41_multi_seq=object(), kv_connector=SimpleNamespace(set_disabled=lambda off: None), is_first_pp_rank=True)
    runner.execute_model = execute_model
    for tokens, rounds in ((4096, False), (6, True)):
        with pytest.raises(Taken):
            GPUModelRunner._dummy_run(runner, tokens, uniform_decode=rounds, is_profile=not rounds)
    numbers = Numbers()
    assert [numbers.step(step) for step in steps] == [None, None]
    assert numbers.step(out("a", new={"a": text(1, 90)})) == 1
    with pytest.raises(KeyError):
        numbers.step(out("b"))  # but a request that the scheduler never brought is a fault


def test_a_request_that_was_put_back_keeps_its_chat():
    numbers = Numbers()
    prompt = text(1, 3_000)
    assert numbers.step(out("a", new={"a": prompt})) == 1
    assert numbers.step(out("b", new={"b": text(2, 3_000)}, stopped=("a",))) == 2
    assert numbers.step(out("a", new={"a": prompt + text(3, 40)})) == 1  # with what it had written


def test_only_so_many_chats_are_remembered():
    numbers = Numbers()
    prompts = [text(i, 500) for i in range(KNOWN + 1)]
    for i, prompt in enumerate(prompts):
        assert numbers.step(out(f"r{i}", new={f"r{i}": prompt}, done=(f"r{i - 1}",) if i else ())) == i + 1
    assert numbers.step(out("again", new={"again": prompts[1]}, done=(f"r{KNOWN}",))) == 2
    assert numbers.step(out("gone", new={"gone": prompts[0]}, done=("again",))) == KNOWN + 2


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    path = tmp_path_factory.mktemp("chats") / "chats_file"
    subprocess.run([shutil.which("g++") or "g++", "-std=c++20", "-O1", "-march=x86-64-v3", "-w", ROOT / "tests/kernels/v41ram/chats_file.cpp", ROOT / "csrc/v41ram/store.cpp", "-pthread", "-o", path], check=True)
    return lambda *words: subprocess.run([path, *map(str, words)], check=True, capture_output=True, text=True).stdout


def test_the_keeper_reads_what_the_workers_write(program, tmp_path):
    program(tmp_path, "make")
    box = torch.from_numpy(np.memmap(tmp_path / "box", np.uint8, "r+"))
    workers = [Chats(tmp_path, card, box) for card in range(4)]
    prompts = {"a": text(1, 900), "b": text(2, 900)}

    def step(name, new=False):
        for w in workers:
            w.step(out(name, new={name: prompts[name]} if new else None))

    def a_round(number, ends=True):
        for w in workers:
            w.round()
        if ends:
            program(tmp_path, "round", number)
        for w in workers:
            w.check()

    step("a", new=True)
    for w in workers:
        w.round()  # of the start: nobody counts yet
    for number in range(250, 263):  # thirteen rounds have run so far, over the ring's end
        program(tmp_path, "round", number)
    assert program(tmp_path, "read", 262, 263) == "1 0 0\n"
    for w in workers:
        w.count()
    a_round(263)
    step("b", new=True)
    assert program(tmp_path, "read", 263, 264) == "2 1 0\n"  # b's prompt is read now, and the last round was a's
    a_round(264)
    a_round(265, ends=False)  # one that ran ahead of its step
    step("a")
    assert program(tmp_path, "read", 263, 264, 265, 266) == "1 1 2 2 0\n"
    program(tmp_path, "round", 265)
    a_round(266)
    for number in range(267, 520):
        for w in workers:
            w.round()
        if number > 516:
            program(tmp_path, "round", number)
    assert program(tmp_path, "read", 263, 264, 519, 520) == "1 0 2 1 0\n"  # the ring has gone round: 263's line holds 519, and 264's still its own


def test_a_round_that_nobody_told_of_is_caught(program, tmp_path):
    program(tmp_path, "make")
    chats = Chats(tmp_path, 0, torch.from_numpy(np.memmap(tmp_path / "box", np.uint8, "r+")))
    chats.step(out("a", new={"a": text(1, 50)}))
    program(tmp_path, "round", 1)
    chats.count()
    chats.round()
    program(tmp_path, "round", 2)
    chats.check()
    program(tmp_path, "round", 3)
    with pytest.raises(RuntimeError, match="more rounds than the 2"):
        chats.check()
    chats.round(), chats.round(), chats.round()  # and two that never ran
    with pytest.raises(RuntimeError, match="round 4 never came"):
        chats.check()


def test_a_file_of_another_version_is_refused(tmp_path):
    (tmp_path / "chats").write_bytes(bytes(2_000))
    with pytest.raises(ValueError, match="same tree"):
        Chats(tmp_path, 0, torch.zeros(0, dtype=torch.uint8))


def test_every_round_is_named_once_and_the_chat_before_the_pool_is_asked_for():
    ram, _ = frame()
    did = []
    ram.chats = SimpleNamespace(step=lambda output: did.append(f"step of {next(iter(output.num_scheduled_tokens))}"), round=lambda: did.append("round"), check=lambda: did.append("check"))
    borrow, give_back = ram.lease.mover.borrow, ram.lease.mover.give_back
    ram.lease.mover.borrow = lambda: did.append("borrows") or borrow()
    ram.lease.mover.give_back = lambda *given: did.append("gives back") or give_back(*given)

    def a_step(name, rows, new=None, ran=False):
        ram.begins(out(name, rows, new=new), ran=ran)
        with ram.step(rows):
            pass
        ram.landed()
        said, did[:] = list(did), []
        return said

    assert a_step("a", 300, {"a": text(1, 300)}) == ["step of a", "borrows", "check"]
    assert a_step("a", 6) == ["step of a", "gives back", "round", "check"]
    ram.begins_ahead()
    with ram.step(6):
        pass
    assert did == ["round"]
    did.clear()
    assert a_step("a", 6, ran=True) == ["step of a", "check"]  # the round was named when it was launched
    ram.begins_ahead()
    with ram.step(6):
        pass
    did.clear()
    assert a_step("b", 6, {"b": text(2, 6)}) == ["step of b", "round", "check"]  # that round is dropped, and another one is launched


def test_the_switch_needs_the_keeper_and_rounds_in_one_go(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    chats, keeper, burst = {"VLLM_V41_RAM_CHATS": "1"}, {"VLLM_V41_RAM_KEEPER": "1"}, "VLLM_V41_RAM_BURST"
    assert not config.parse({**on, **keeper}).chats
    assert config.parse({**on, **keeper, **chats, burst: "400"}).chats
    for wrong, said in (({**chats, burst: "400"}, "needs VLLM_V41_RAM_KEEPER"), ({**keeper, **chats}, "BURST of 200 or more"), ({**keeper, **chats, burst: "64"}, "BURST of 200 or more")):
        with pytest.raises(ValueError, match=said):
            config.parse({**on, **wrong})
