# SPDX-License-Identifier: Apache-2.0
"""A worker without a card for the real server (test_v41_error_ends_engine.py, test_v41_stop.py): --worker-cls errant_worker.Errant.

Two stages of one worker, or any other cut. A step's launch keeps this worker's "card" (a process that works its launches off
in order, goes on while the worker is suspended and is gone with it) busy for CARD seconds; the host of a later stage first
waits for the word of the stage before it, as the engine's hand-off does.
ERRANT=rank:step:how names the worker that errs, the step, and how: raise, die (its process ends in the middle), hang, or after
(the error is found behind the whole step). SLOW=loads or warms makes that part of the start last 20 or 60 s, warms with a launch
of a third of a second always on the card.
LATE=step:seconds: in that step another card of the board comes so late. This worker's card waits for it as the engine's launches do:
after their WAIT_SECONDS it gives up, and the step's word is WRONG. FASTER=20 lets that limit pass twenty times as fast.
SAVES=step:many: in that step worker 0 saves that many chats, worker 1 a third of them, worker 2 a fifth ..., through the engine's own store
(folder store<rank> in SAID) on a disk that takes DISK seconds a save. TO_END=seconds is what a worker without an engine has.
Every worker writes what happens, with the time, to its file in the folder SAID.
"""

import os
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

import vllm.v1.executor.multiproc_executor as executor
from vllm.model_executor.kernels.v41_index_push import WAIT_SECONDS
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import AfterTheStep, CompilationTimes, WorkerBase

CARD = 0.02
WRONG = 13
CARDS = """
import ctypes, signal, sys, time
ctypes.CDLL(None).prctl(1, 9)  # PR_SET_PDEATHSIG: the worker's end is the card's
signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a card hears no signal
said = open(sys.argv[1], "a", buffering=1)
for line in sys.stdin:
    step, seconds = line.split()
    time.sleep(float(seconds))
    print(f"{time.time():.4f} ended {step}", file=said)
    print(step, flush=True)
"""
LONG = 1.2  # what the first stage's last launch before the error takes on its card: it still runs when the error comes


class OneChat(Scheduler):
    """One chat a step, the chats in turn: another chat's step is on the cards behind this one."""

    def schedule(self):
        chats, most = self.running, self.max_num_running_reqs
        ready = [r for r in chats if r.num_tokens_with_spec > r.num_computed_tokens]
        now = ready[:1] if ready and not (self.waiting and len(chats) < most) else []
        self.running, self.max_num_running_reqs = now, 1
        try:
            return super().schedule()
        finally:
            self.running = [r for r in chats if r not in now] + self.running
            self.max_num_running_reqs = most


def slow_store(folder: Path):
    """The engine's store as a worker has it: its writer thread, its files, and its place in the worker's end."""
    sys.path.append(str(Path(__file__).parents[1] / "worker"))
    from test_v41_store_reap import Bed

    from vllm.models.deepseek_v41 import store_io, store_worker

    write, seconds = store_io.write_piece_files, float(os.environ["DISK"])

    def slowly(*args):
        time.sleep(seconds)
        write(*args)

    store_io.write_piece_files = slowly
    folder.mkdir()
    bed, worker = Bed(folder), store_worker.StoreWorker.__new__(store_worker.StoreWorker)
    worker.store = bed.store
    store_worker._ACTIVE.append(worker)
    return bed


class Errant(WorkerBase):
    def init_device(self):
        self.file = open(os.path.join(os.environ["SAID"], str(self.rank)), "a", buffering=1)
        rank, step, self.how = os.environ["ERRANT"].split(":")
        self.errs_in = int(step) if int(rank) == self.rank else -1
        self.long = int(step) - (rank == "0") if self.rank == 0 else -1
        self.device = torch.device("cpu")
        dist.init_process_group(
            "gloo", init_method=self.distributed_init_method, world_size=self.parallel_config.world_size, rank=self.rank,
            timeout=timedelta(minutes=30),
        )  # fmt: skip
        self.across = self.parallel_config.tensor_parallel_size
        self.last = self.rank + self.across >= self.parallel_config.world_size
        self.step, self.done = 0, {}
        self.card = subprocess.Popen(
            [sys.executable, "-ISc", CARDS, self.file.name], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
        threading.Thread(target=self.hears, daemon=True).start()
        self.says(f"pid {os.getpid()}")
        self.saves_in, self.saves = (int(n) for n in os.environ.get("SAVES", "-1:0").split(":"))
        self.bed = slow_store(Path(os.environ["SAID"]) / f"store{self.rank}") if self.saves else None
        late = os.environ.get("LATE", "-1:0").split(":")
        self.late_in, self.late = int(late[0]), float(late[1])
        self.limit = WAIT_SECONDS / float(os.environ.get("FASTER", "1"))
        if seconds := os.environ.get("TO_END"):
            executor.SECONDS_TO_END = float(seconds)

    def says(self, what):
        print(f"{time.time():.4f} {what}", file=self.file)

    def hears(self):
        for step in self.card.stdout:
            self.done[int(step)].set()

    def launch(self, step):
        self.done[step] = threading.Event()
        waits = min(self.late, self.limit) if step == self.late_in else 0
        print(step, 1 / 3 if step < 0 else LONG if step == self.long else CARD + waits, file=self.card.stdin, flush=True)
        self.says(f"launched {step}")
        return self.done[step]

    def finish(self):
        for done in list(self.done.values()):
            done.wait()

    def load_model(self, **_):
        self.says("loads")
        if os.environ.get("SLOW") == "loads":
            time.sleep(20)

    def get_supported_tasks(self):
        return ("generate",)

    def get_kv_cache_spec(self):
        size = self.cache_config.block_size
        spec = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=64, dtype=torch.float16)
        return {f"layers.{self.rank // self.across}.attn": spec}

    def determine_available_memory(self):
        return 1 << 26

    def initialize_from_config(self, _config):
        pass

    def update_max_model_len(self, _n):
        pass

    def compile_or_warm_up_model(self):
        for step in range(-1, -181 if os.environ.get("SLOW") == "warms" else -1, -1):
            self.launch(step).wait()
        return CompilationTimes(0.0, 0.0)

    def execute_model(self, scheduled):
        if not scheduled.total_num_scheduled_tokens:
            return EMPTY_MODEL_RUNNER_OUTPUT
        self.step += 1
        if self.bed is not None:
            self.bed.step()
            for i in range(self.saves // (1 + 2 * self.rank) if self.step == self.saves_in else 0):
                self.bed.save(f"c{i}")
        word = torch.zeros(1)
        if self.rank >= self.across:
            dist.recv(word, self.rank - self.across, tag=self.step)
        if self.step == self.errs_in and self.how != "after":
            self.errs()
            if self.how == "die":
                os._exit(3)
            if self.how == "hang":
                time.sleep(1e6)
            raise torch.OutOfMemoryError(f"no memory in step {self.step} on worker {self.rank}")
        done = self.launch(self.step)
        if not self.last:
            dist.send(word, self.rank + self.across, tag=self.step)
        self.now = self.step, list(scheduled.num_scheduled_tokens), done
        return None

    def errs(self):
        time.sleep(0.3)  # the engine has sent the other chat's step meanwhile
        self.says(f"errs {self.step}")

    def sample_tokens(self, _grammar):
        step, chats, done = self.now
        if not self.last:
            return EMPTY_MODEL_RUNNER_OUTPUT
        done.wait()
        if step == self.errs_in:
            self.errs()
            raise AfterTheStep(f"no answer in step {step} on worker {self.rank}")
        word = WRONG if step == self.late_in and self.late > self.limit else 10_000 + step
        return ModelRunnerOutput(chats, {r: i for i, r in enumerate(chats)}, [[word] for _ in chats])

    def take_draft_token_ids(self):
        return None

    def shutdown(self):  # from here it gives its card's memory back
        from vllm.v1.worker.gpu.shutdown import _join_v41_store

        self.says("leaves")
        _join_v41_store()
        self.says("left")
