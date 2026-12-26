# SPDX-License-Identifier: Apache-2.0
"""Prompt scores are asked for a few rows at a time, in the head's own groups of eight, with the same bytes as in one piece."""

import pytest
import torch

from vllm.v1.worker.gpu.sample.logprob import compute_topk_logprobs
from vllm.v1.worker.gpu.sample.prompt_logprob import compute_prompt_logprobs_with_chunking

VOCAB, HIDDEN, TOP = 300, 16, 5


class Head:
    """As the V4.1 head (gguf.py, v41_small_m_chunked): eight rows a multiply, and a row's rounding is its place among the eight."""

    def __init__(self):
        self.weight = torch.randn(HIDDEN, VOCAB, generator=torch.Generator().manual_seed(1))
        self.asked: list[int] = []

    def __call__(self, x):
        self.asked.append(len(x))
        eights = [x[i : i + 8] @ self.weight * (1 + 1e-3 * torch.arange(len(x[i : i + 8]))[:, None]) for i in range(0, len(x), 8)]
        return torch.cat(eights).half()


@pytest.mark.parametrize("rows", [1, 8, 9, 127, 128, 129, 1025])
def test_few_rows_at_a_time_and_the_same_bytes(rows):
    x = torch.randn(rows, HIDDEN, generator=torch.Generator().manual_seed(rows))
    following = torch.arange(rows, dtype=torch.int32) % VOCAB
    whole = compute_topk_logprobs(Head()(x), TOP, following.long())
    head = Head()
    ids, scores, ranks = compute_prompt_logprobs_with_chunking(following, x, head, TOP)
    assert torch.equal(ids, whole.logprob_token_ids)
    assert torch.equal(scores.view(torch.int32), whole.logprobs.view(torch.int32))
    assert torch.equal(ranks, whole.selected_token_ranks)
    assert max(head.asked) <= 128 and sum(head.asked) == rows
