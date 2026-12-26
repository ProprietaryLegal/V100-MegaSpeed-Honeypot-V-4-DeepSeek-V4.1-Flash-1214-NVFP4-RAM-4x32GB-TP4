# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_ONE_CHOICE (KN-46): a round that reports log-probabilities, on the four cards of the last stage, through the runner's own
``sample``. One card's gathered copy of the scores is spoiled. On 2026-12-24 one card of four handed on another token than the rest and the
first stage's Engram reader stopped the server; why its token differed is not known. The rejection sampler, its kernels and the report are
the real ones (TRITON_INTERPRET=1); only the exchanged kernel is a stand-in: it needs four cards. It chooses from the four shards."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.spec_decode import coupled_draw
from vllm.v1.worker.gpu.model_runner import GPUModelRunner
from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
from vllm.v1.worker.gpu.spec_decode.dspark.v41 import V41DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

CARDS, SHARD, ROWS = 4, 8, 6
DRAFTS = [3, 9, 17, 30, 12]
BEST = [3, 9, 20, 30, 12, 5]  # the target agrees with two drafts and says 20 at the third place


def scores() -> torch.Tensor:
    s = torch.zeros(ROWS, CARDS * SHARD)
    s[torch.arange(ROWS), torch.tensor(BEST)] = 4.0
    return s


def kept_of(tokens: list[int]) -> int:
    n = 0
    while n < len(DRAFTS) and tokens[n] == DRAFTS[n]:
        n += 1
    return n + 1


def chosen_from(full: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = full.argmax(-1)
    wide = torch.full((1, 6), 987654321, dtype=torch.int64)  # as the exchanged kernel: six places, rubbish after the round's own
    wide[0, : len(tokens)] = tokens
    return wide, torch.tensor([kept_of(tokens.tolist())], dtype=torch.int32)


def hand_on(card: int, copies: list[torch.Tensor], logprobs: int, report: list) -> tuple[int, int]:
    """What this card gives its partner on the first stage: the last kept token and how many were kept."""
    full, off = scores(), np.zeros(1, bool)
    sampling = SimpleNamespace(temperature=SimpleNamespace(np=np.zeros(1, np.float32), gpu=torch.zeros(1)), max_num_logprobs=lambda i: logprobs,
                               seeds=SimpleNamespace(gpu=torch.zeros(1, dtype=torch.int64)))
    sampler = SimpleNamespace(
        compute_nans=False, logprobs_mode="raw_logprobs", sampling_states=sampling, can_use_sm70_greedy_token_fastpath=lambda batch: False,
        use_fp64_gumbel=False, apply_sampling_params=lambda logits, *a: logits,
        logprob_token_ids_state=SimpleNamespace(max_num_token_ids=lambda i: 0), logit_bias_state=SimpleNamespace(use_logit_bias=off),
        penalties_state=SimpleNamespace(use_penalty=off), bad_words_state=SimpleNamespace(num_bad_words=SimpleNamespace(np=np.zeros(1, int))),
    )

    rejection = RejectionSampler.__new__(RejectionSampler)
    rejection.sampler, rejection.num_speculative_steps, rejection.synthetic_conditional_rates = sampler, 5, None

    class Accept:  # the four cards together, each from its own shard
        count = SHARD

        def __call__(self, local, *rest):
            assert torch.equal(local, full[:, card * SHARD : (card + 1) * SHARD])
            return chosen_from(full)

    speculator = V41DSparkSpeculator.__new__(V41DSparkSpeculator)
    speculator.model, speculator.draft_logits, speculator._shard_accept = SimpleNamespace(max_coupling=None), None, Accept()
    speculator._shard_round, speculator._paths_logged = False, set()
    speculator._model_state = SimpleNamespace(keys_gpu=torch.zeros(1, dtype=torch.int64))
    speculator.trace_target_logits = speculator.trace_target_output = lambda *a: None
    batch = SimpleNamespace(
        num_reqs=1, num_tokens=ROWS, num_draft_tokens=ROWS - 1, idx_mapping_np=np.zeros(1, np.int32), idx_mapping=torch.zeros(1, dtype=torch.int32), logits_indices=torch.arange(ROWS),
        positions=torch.arange(100, 100 + ROWS), input_ids=torch.tensor([1, *DRAFTS]), seq_lens=torch.tensor([100 + ROWS], dtype=torch.int32),
        cu_num_logits=torch.tensor([0, ROWS], dtype=torch.int32), cu_num_logits_np=np.array([0, ROWS], np.int32), has_structured_output_reqs=False,
        expanded_idx_mapping=torch.zeros(ROWS, dtype=torch.int32), expanded_local_pos=torch.arange(ROWS, dtype=torch.int32), is_prefilling_np=np.zeros(1, bool),
        copied=False,  # the drafts are the drafter's own (VLLM_V41_SHADOW copies them from the text)
    )
    runner = SimpleNamespace(
        speculator=speculator, rejection_sampler=rejection, sampler=sampler, lora_config=None, _sm70_greedy_capability=False,
        vllm_config=SimpleNamespace(kernel_config=SimpleNamespace(sm70_greedy_verify=False)), structured_outputs_worker=None,
        req_states=SimpleNamespace(prefill_len=SimpleNamespace(gpu=torch.tensor([50], dtype=torch.int32))),
        model=SimpleNamespace(compute_logits=lambda hidden: copies[card], local_logits=lambda hidden, n: full[:, card * SHARD : card * SHARD + n]),
    )
    out, kept, rejected = GPUModelRunner.sample(runner, torch.zeros(ROWS, 2), batch, None)
    assert int(kept) + int(rejected) == ROWS
    if out.logprobs_tensors is not None:
        report.append(out.logprobs_tensors)
    return int(out.sampled_token_ids[0, int(kept) - 1]), int(kept)


@pytest.fixture(autouse=True)
def setting(monkeypatch):
    monkeypatch.setattr(coupled_draw, "ENABLED", True)
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")


def round_on_four_cards(logprobs: int) -> tuple[list[tuple[int, int]], list]:
    copies, report = [scores() for _ in range(CARDS)], []
    copies[1][2, 27] = 9.0  # card 1's copy names another token at the place where the drafts end
    return [hand_on(card, copies, logprobs, report) for card in range(CARDS)], report


def test_the_old_road_hands_on_two_different_tokens(monkeypatch):
    monkeypatch.setenv("VLLM_V41_ONE_CHOICE", "0")
    given, _ = round_on_four_cards(5)
    assert given == [(20, 3), (27, 3), (20, 3), (20, 3)]  # as the print of 16:10:34Z: card 1 alone, only the last kept token


def test_with_the_switch_the_four_cards_hand_on_one_token(monkeypatch):
    monkeypatch.setenv("VLLM_V41_ONE_CHOICE", "1")
    given, report = round_on_four_cards(5)
    assert given == [(20, 3)] * CARDS
    # The report is of the three kept tokens: the chosen one first, then the five likeliest; its chance is worked out here from the scores.
    chance = 4.0 - np.log(np.exp(4.0) + CARDS * SHARD - 1)
    for r in (report[0], report[2], report[3]):
        assert r.logprob_token_ids[:3, 0].tolist() == [3, 9, 20] == r.logprob_token_ids[:3, 1].tolist()
        assert r.logprobs[:3, 0].tolist() == pytest.approx([chance] * 3, abs=1e-5) and r.selected_token_ranks[:3].tolist() == [1, 1, 1]
    assert report[1].logprob_token_ids[2, 0] == 20 and report[1].logprob_token_ids[2, 1] == 27  # a spoiled copy spoils a number, not a word


@pytest.mark.parametrize("switch", ["0", "1"])
def test_without_log_probabilities_nothing_is_gathered(monkeypatch, switch):
    monkeypatch.setenv("VLLM_V41_ONE_CHOICE", switch)
    given, report = round_on_four_cards(NO_LOGPROBS)
    assert given == [(20, 3)] * CARDS and report == []


@pytest.mark.parametrize("asked", [0, 5])
@pytest.mark.parametrize("right", [0, 1, 99])
@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6])
def test_a_round_of_any_length_reports_the_same_on_both_roads(monkeypatch, rows, right, asked):
    """rows - 1 drafts, the first ``right`` of them right (99: all). No copy is spoiled. Cases of lane BATCH's review of 99d1461."""
    drafts, best = [3, 9, 17, 30, 12][: rows - 1], [3, 9, 17, 30, 12, 5][:rows]
    if right < rows - 1:
        best[right] = 20
    kept = min(right, rows - 1) + 1
    for name, value in (("ROWS", rows), ("DRAFTS", drafts), ("BEST", best)):
        monkeypatch.setattr(sys.modules[__name__], name, value)
    got = {}
    for switch in "01":
        monkeypatch.setenv("VLLM_V41_ONE_CHOICE", switch)
        copies, report = [scores() for _ in range(CARDS)], []
        assert [hand_on(card, copies, asked, report) for card in range(CARDS)] == [(best[kept - 1], kept)] * CARDS
        r = report[0].tolists().slice_request(0, kept)
        assert report[0].cu_num_generated_tokens == [0, rows] and len(report[0].logprobs) == rows
        assert r.logprob_token_ids.shape == (kept, 1 + asked) and r.logprob_token_ids[:, 0].tolist() == best[:kept]
        got[switch] = [r.logprob_token_ids.tolist(), r.logprobs.tolist(), r.sampled_token_ranks.tolist()]
    assert got["0"] == got["1"]
