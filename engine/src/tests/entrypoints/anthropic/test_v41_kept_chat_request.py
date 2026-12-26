# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_KEPT_CHAT on the whole way of a request: what reaches the engine, or the refusal, is the same with the switch on.

The switch is read at import, so the two ways run in two processes over one drawn sequence (kept_chat_requests.py), and every
build broken on purpose in one more. Needs the checkpoint's tokenizer: V41_STORE_MODEL_BASE."""

import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

BASE = os.environ.get("V41_STORE_MODEL_BASE", "")
pytestmark = pytest.mark.skipif(not (BASE and Path(BASE, "tokenizer.json").exists()), reason="needs V41_STORE_MODEL_BASE")
PROGRAM = Path(__file__).with_name("kept_chat_requests.py")
COUNT = 1500
HOST = {  # the host's switches of the standing arm
    "VLLM_V41_ENCODING_1214": "1", "VLLM_V41_FRONT_LEAN": "1", "VLLM_V41_TOKEN_I32": "1", "VLLM_V41_PREFIX_TOKEN_CACHE": "1",
    "VLLM_V41_PREFIX_RAM": "1", "VLLM_V41_ENCODE_THREADS": "4", "VLLM_V41_SYSTEM_IN_PLACE": "1", "VLLM_V41_DETOK_TAIL": "1",
}  # fmt: skip
BROKEN = {
    "a call without an id is kept with its first hour": (
        "anthropic/serving.py", "if isinstance(msg.content, str) or all(", "if True or all("),
    "the words of a kept message are lost": (
        "anthropic/serving.py", "            openai_messages.extend(made)", "            openai_messages.extend(made if kept_chat.KEPT.made(msg) is None else made[:1])"),
    "a new message is looked at by nobody": (
        "renderers/deepseek_v41.py", "cls._kept.made(message) is not None", "True"),
    "the token cache takes the whole old prompt": (
        "renderers/span_token_cache.py", "                j = bisect_right(e.ends, n, 0, m) - 1\n                if j >= 0 and",
        "                j = len(e.spans) - 1\n                if j >= 0 and"),
}  # fmt: skip


def start(out: Path, on: bool, broken=()):
    env = {**os.environ, **HOST, "VLLM_V41_KEPT_CHAT": str(int(on)), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.Popen([sys.executable, "-B", str(PROGRAM), str(out), str(COUNT), *broken], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def lines(process, out: Path):
    said, _ = process.communicate()
    assert process.returncode == 0, said.decode(errors="replace")[-3000:]
    stats, *rest = out.read_text().splitlines()
    return json.loads(stats), rest


def test_the_engine_gets_the_same_request(tmp_path):
    runs = {"off": (start(tmp_path / "off", False), tmp_path / "off"), "on": (start(tmp_path / "on", True), tmp_path / "on")}
    for i, broken in enumerate(BROKEN.values()):
        runs[broken] = (start(tmp_path / str(i), True, broken), tmp_path / str(i))
    said = {name: lines(*run) for name, run in runs.items()}
    (_, off), (stats, on) = said["off"], said["on"]
    codes = Counter(line[:3] for line in off)
    assert len(off) >= COUNT and codes["200"] > 0.8 * COUNT and codes["400"] > 50, codes
    assert [pair for pair in zip(off, on) if pair[0] != pair[1]] == [] and len(on) == len(off)
    assert stats["hits"] > COUNT // 4 and stats["different"] == 0  # the chats did go on from kept ones
    missed = [name for name, broken in BROKEN.items() if said[broken][1] == off]
    assert missed == []
