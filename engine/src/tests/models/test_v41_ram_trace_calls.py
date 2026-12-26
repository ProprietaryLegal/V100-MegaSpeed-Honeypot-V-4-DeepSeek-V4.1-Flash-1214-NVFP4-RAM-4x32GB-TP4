# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_TRACE: the list of what the cards of a board send each other. Every call is written once, with the bytes this card gives, and still does its work."""

import time

import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import trace


def test_every_call_is_written_and_done(tmp_path, monkeypatch):
    done = []

    class Link:
        """PyNcclCommunicator's calls, with its order of arguments; Board has these four only."""

        def all_gather(self, output_tensor, input_tensor, stream=None):
            done.append("gather")

        def all_reduce(self, in_tensor, out_tensor=None, op=None, stream=None):
            done.append("sum")
            return in_tensor

        def send(self, tensor, dst, stream=None):
            done.append(f"to {dst}")

        def recv(self, tensor, src, stream=None):
            done.append(f"from {src}")

    class Rows:
        """RowsExchange's two."""

        def scatter(self, x):
            done.append("own rows")
            return x

        def gather(self, local, rows, nccl_gather):
            done.append(f"{rows} rows")

    recording = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: recording[0])
    monkeypatch.setattr(trace.Calls, "EVERY", 0.01)
    trace.Calls(tmp_path / "links.txt", [Link, Rows])
    link, own = Link(), torch.zeros(100, 3, dtype=torch.float16)
    link.all_gather(torch.zeros(400, 3, dtype=torch.float16), own)
    link.all_gather(output_tensor=torch.zeros(400, 3, dtype=torch.float16), input_tensor=own)
    recording[0] = True
    assert link.all_reduce(own) is own
    link.send(own[:10], 2)
    link.recv(tensor=own[:5], src=1)
    Rows().scatter(own)
    Rows().gather(own[:25], 100, None)
    assert done == ["gather", "gather", "sum", "to 2", "from 1", "own rows", "100 rows"]
    until = time.time() + 10
    while time.time() < until and len(lines := (tmp_path / "links.txt").read_text().splitlines() if (tmp_path / "links.txt").exists() else []) < 7:
        time.sleep(0.01)
    assert [line.split()[1:] for line in lines] == [
        ["Link.all_gather", "600", "0"], ["Link.all_gather", "600", "0"], ["Link.all_reduce", "600", "1"], ["Link.send", "60", "1"], ["Link.recv", "30", "1"],
        ["Rows.scatter", "600", "1"], ["Rows.gather", "150", "1"],
    ]  # fmt: skip


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
