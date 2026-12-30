# SPDX-License-Identifier: Apache-2.0
"""An error on any worker ends the whole server, in the order that keeps the cards well.

The server, the engine's process, its executor and the two worker processes are the real ones; only the worker's class is
a stand-in without a card (errant_worker.py). On the first run of two-best-lean-tight the first stage ran
out of memory, nobody told the engine, and it waited for the last stage for ever.
"""

import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from vllm.distributed.device_communicators.shm_broadcast import MessageQueue
from vllm.v1.executor.multiproc_executor import WorkerProc
from vllm.v1.outputs import LateOutput

HERE = Path(__file__).parent
ERRS_IN = 9  # the step
SERVER = [sys.executable, "-B", "-m", "vllm.entrypoints.openai.api_server"]


@dataclass
class Run:
    """What one server did."""

    chats: list[str]  # how each chat ended
    late: str  # how a chat asked for afterwards ended
    told: float  # when the last of them had ended
    code: int | None  # the server's exit code; None: it was still there
    ended: float  # when it ended
    left: list[psutil.Process]  # processes of it that were still there afterwards
    said: list[list[tuple[float, str, int]]]  # by worker: when, what, which step
    gone: list[float] = field(default_factory=list)  # by worker: when its process ended
    log: str = ""

    def when(self, worker: int, what: str) -> dict[int, float]:
        return {step: t for t, w, step in self.said[worker] if w == what}


def ask(url: str, model: str, first: int, most: int = 200, patience: float = 60) -> str:
    body = dict(model=model, prompt=list(range(first, first + 30)), max_tokens=most, ignore_eos=True, stream=True, temperature=0)
    head = {"Content-Type": "application/json"}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), head), timeout=patience) as answer:
            for line in answer:
                if line.startswith(b"data: {") and "error" in json.loads(line[6:]):
                    return "error in the stream"
                if line.strip() == b"data: [DONE]":
                    return "finished"
        return "error: closed"
    except urllib.error.HTTPError as e:
        return f"error: HTTP {e.code}"
    except TimeoutError:
        return "HUNG"
    except OSError as e:
        return f"error: {type(e).__name__}"


def end_of(pid: int) -> float:
    waiter = select.poll()
    waiter.register(os.pidfd_open(pid), select.POLLIN)
    waiter.poll(60_000)
    return time.time()


def session(server: subprocess.Popen) -> list[psutil.Process]:
    """Every process of this server, also one whose parent has gone."""
    there = []
    for pid in psutil.pids():
        with suppress(ProcessLookupError, psutil.NoSuchProcess):
            if os.getsid(pid) == server.pid and (p := psutil.Process(pid)).status() != psutil.STATUS_ZOMBIE:
                there.append(p)
    return there


def lines(folder: Path, worker: int) -> list[tuple[float, str, int]]:
    file = folder / str(worker)
    said = [line.split() for line in file.read_text().splitlines()] if file.exists() else []
    return [(float(w[0]), w[1], int(w[2]) if len(w) > 2 else 0) for w in said]


@contextmanager
def started(folder: Path, errant: str, slow: str = "", cut: tuple[int, int] = (2, 1)) -> Iterator[tuple[subprocess.Popen, Path, str, str]]:
    """The server's process, its log, its address and its model. cut: stages, and workers in each."""
    model = folder / "model"
    model.mkdir()
    sizes = dict(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=cut[0])
    kind = dict(architectures=["LlamaForCausalLM"], model_type="llama", torch_dtype="float32", hidden_act="silu")
    ends = dict(vocab_size=20000, max_position_embeddings=4096, rms_norm_eps=1e-5, bos_token_id=0, eos_token_id=1)
    (model / "config.json").write_text(json.dumps(sizes | kind | ends))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    options = {
        "model": model, "load-format": "dummy", "host": "127.0.0.1", "port": port,
        "pipeline-parallel-size": cut[0], "tensor-parallel-size": cut[1],
        "distributed-executor-backend": "mp", "max-model-len": 2048, "max-num-seqs": 4, "kv-cache-memory-bytes": 1 << 26,
        "worker-cls": "errant_worker.Errant", "scheduler-cls": "errant_worker.OneChat",
    }  # fmt: skip
    words = [w for k, v in options.items() for w in (f"--{k}", str(v))]
    env = os.environ | {
        "SAID": str(folder), "ERRANT": errant, "SLOW": slow, "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "PYTHONPATH": f"{HERE}:{os.environ.get('PYTHONPATH', '')}",
    }  # fmt: skip
    log, url = folder / "log", f"http://127.0.0.1:{port}/v1/completions"
    with log.open("w") as out:
        flags = ["--skip-tokenizer-init", "--no-async-scheduling", "--enforce-eager"]
        server = subprocess.Popen([*SERVER, *words, *flags], env=env, stdout=out, stderr=out, start_new_session=True)
    try:
        yield server, log, url, str(model)
    finally:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def wait_until(server: subprocess.Popen, log: Path, sign: Callable[[], bool]) -> None:
    until = time.time() + 900  # a busy machine: at load 270 a start took five minutes
    while not sign():
        assert server.poll() is None and time.time() < until, log.read_text()[-3000:]
        time.sleep(0.02)


def serve(folder: Path, errant: str, stop: bool = False) -> Run:
    """One server until it ends, or 40 s after its chats did. With stop it is asked to end when worker 0 has launched step 9."""
    with started(folder, errant) as (server, log, url, model), ThreadPoolExecutor(5) as pool:
        wait_until(server, log, lambda: "Application startup complete" in log.read_text())
        gone = [pool.submit(end_of, lines(folder, r)[0][2]) for r in range(2)]
        chats = [pool.submit(ask, url, model, 100 * i + 3) for i in (1, 2)]
        if stop:
            wait_until(server, log, lambda: (ERRS_IN in [step for _, w, step in lines(folder, 0) if w == "launched"]))
            server.send_signal(signal.SIGTERM)
        how = [c.result() for c in chats]
        late = ask(url, model, 903)
        told = time.time()
        try:
            code = server.wait(40)
        except subprocess.TimeoutExpired:
            code = None
        ended = time.time()
        time.sleep(1)
        left = session(server)
        for p in left:
            p.kill()
        return Run(how, late, told, code, ended, left, [lines(folder, r) for r in range(2)], [g.result() for g in gone], log.read_text())


@pytest.mark.parametrize("errant", ["0:9:raise", "1:9:raise", "1:9:after", "0:9:die"])
def test_the_server_ends(tmp_path, errant):
    run = serve(tmp_path, errant)
    who, how = int(errant[0]), errant.split(":")[2]
    erred = run.when(who, "errs")[ERRS_IN]
    # every chat hears of it, also one that comes later
    assert all(c.startswith("error") for c in [*run.chats, run.late]), (run.chats, run.late)
    assert run.told - erred < 15
    # the server ends by itself, not as if all were well, and leaves nothing behind
    assert run.code == 1 and "The engine ended by an error" in run.log, run.code
    assert run.ended - erred < 30
    assert not run.left
    if how == "die":
        assert f"VllmWorker-{who} (rank {who}, pid " in run.log
        return
    # nobody launches any more, then the cards finish what they hold, then all workers go at one stroke
    launched = [run.when(r, "launched") for r in range(2)]
    ended = [run.when(r, "ended") for r in range(2)]
    first = min(run.gone)
    if how == "raise":
        assert max(launched[who]) < ERRS_IN, "the worker that failed took another step"
    else:
        assert max(launched[who]) == max(launched[1 - who]) > ERRS_IN, "the other board waits for a step already sent"
    assert max(t for r in launched for t in r.values()) < first - 1.5
    assert erred + 0.5 < max(ended[0].values()) < first, "a card still ran when the error came; it had to finish first"
    assert all(a.keys() <= b.keys() for a, b in zip(launched, ended)), "a launch was cut off"
    assert max(run.gone) - first < 0.5
    assert f" in step {ERRS_IN} on worker {who}" in run.log


def words(url: str, model: str, most: int) -> list[int]:
    """The answer to one chat, by number. Raises where the server answers with an error."""
    body = dict(model=model, prompt=list(range(3, 33)), max_tokens=most, ignore_eos=True, temperature=0, return_token_ids=True)
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as answer:
        return json.load(answer)["choices"][0]["token_ids"]


def test_a_card_that_comes_late(tmp_path, monkeypatch):
    """One of two cards stands still for 200 s, here at twenty times the speed, and goes on. The other one waits for it: the
    answer comes late, every word of it is right, and the server serves on."""
    monkeypatch.setenv("LATE", f"{ERRS_IN}:10")
    monkeypatch.setenv("FASTER", "20")
    with started(tmp_path, "2:0:none", cut=(1, 2)) as (server, log, url, model):
        wait_until(server, log, lambda: "Application startup complete" in log.read_text())
        began = time.time()
        assert words(url, model, 20) == [10_000 + step for step in range(1, 21)]
        assert time.time() - began > 10
        assert words(url, model, 5) == [10_000 + step for step in range(21, 26)]


def test_a_card_that_does_not_come(tmp_path, monkeypatch):
    """The server ends by itself once the step has had no answer for its limit, before the other card gives up."""
    monkeypatch.setenv("LATE", f"{ERRS_IN}:1000000")
    monkeypatch.setenv("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", "10")
    with started(tmp_path, "2:0:none", cut=(1, 2)) as (server, log, url, model):
        wait_until(server, log, lambda: "Application startup complete" in log.read_text())
        with pytest.raises(OSError):  # HTTP 500, or the connection is gone
            words(url, model, 20)
        assert server.wait(40) == 1 and "The engine ended by an error" in log.read_text()
        assert "timed out waiting for a reply from rank 0" in log.read_text()


def test_a_stop_lets_the_cards_finish(tmp_path):
    """The server is stopped by SIGTERM. The step's answer is there long before the first board's card has finished."""
    run = serve(tmp_path, f"2:{ERRS_IN}:none", stop=True)
    assert "HUNG" not in run.chats, run.chats
    assert run.code in (0, -signal.SIGTERM)
    assert not run.left
    launched = [run.when(r, "launched") for r in range(2)]
    ended = [run.when(r, "ended") for r in range(2)]
    assert all(a.keys() <= b.keys() for a, b in zip(launched, ended)), "a launch was cut off"
    leaves = [t for r in range(2) for t in run.when(r, "leaves").values()]
    assert max(t for r in ended for t in r.values()) < min([*run.gone, *leaves]), "a worker left while a card still ran"
    assert run.ended - launched[0][ERRS_IN] < 15
    assert "engine ended by an error" not in run.log


STARTS = {
    "the engine's process begins": ("", "log", "Initializing a V1 LLM engine"),
    "the workers load": ("loads", "0", "loads"),
    "the cards warm up": ("warms", "0", "launched -3"),
    "the web server is built": ("", "log", "Supported tasks"),
}


@pytest.mark.parametrize("place", STARTS)
def test_a_stop_during_the_start_leaves_nothing(tmp_path, place):
    slow, file, sign = STARTS[place]
    with started(tmp_path, "2:9:none", slow) as (server, log, _, _):
        wait_until(server, log, lambda: (tmp_path / file).exists() and sign in (tmp_path / file).read_text())
        server.send_signal(signal.SIGTERM)
        asked, there = time.time(), session(server)
        first = 0.0  # when the first worker was seen to be gone
        while (now := session(server)) and time.time() < asked + 40:
            workers = {pid for r in range(2) for _, w, pid in lines(tmp_path, r) if w == "pid"}
            if not first and workers - {p.pid for p in now}:
                first = time.time()
            time.sleep(0.02)
        first = first or time.time()
        took, stood = time.time() - asked, [(p.pid, p.name()) for p in now]
        if server.poll() is None:
            server.send_signal(signal.SIGABRT)  # where it stands goes to the log
            time.sleep(3)
    said = [lines(tmp_path, r) for r in range(2)]
    print(place, f"{took:.1f} s", len(there), "processes,", stood, server.returncode, log.read_text()[-6000:])
    assert not stood and took < 30, (took, stood)
    launched = [{step for _, w, step in r if w == "launched"} for r in said]
    ended = [{step for _, w, step in r if w == "ended"} for r in said]
    assert launched[0] <= ended[0] and launched[1] <= ended[1], "a launch was cut off"
    first = min([first, *(t for r in said for t, w, _ in r if w == "leaves")])
    assert max((t for r in said for t, w, _ in r if w == "ended"), default=0.0) <= first, "a worker left while a card still ran"


def test_an_engine_that_waits_for_room_in_the_queue_is_let_go():
    """The workers have ended; none of them reads the next step any more."""
    steps = MessageQueue(1, 1, max_chunks=2)
    steps.enqueue(1)
    steps.enqueue(2)
    said = []

    def third():
        try:
            steps.enqueue(3)
        except RuntimeError as e:
            said.append(str(e))

    engine = threading.Thread(target=third, daemon=True)
    engine.start()
    engine.join(0.3)
    assert engine.is_alive()
    steps.shutdown()
    engine.join(5)
    assert said == ["cancelled"]


def test_an_error_in_a_late_answer_is_an_answer():
    """VLLM_V41_READ_SLICES: a thread of its own sends it. An error there ended the thread, and the engine waited on."""

    class Late(LateOutput):
        def get_output(self):
            raise RuntimeError("the card's event says no")

    said = []
    worker = WorkerProc.__new__(WorkerProc)
    worker.worker_response_mq = SimpleNamespace(enqueue=said.append)
    worker.enqueue_output(Late())
    assert said == [(WorkerProc.ResponseStatus.FAILURE, "the card's event says no")]
