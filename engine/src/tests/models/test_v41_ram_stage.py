# SPDX-License-Identifier: Apache-2.0
"""One stage of four cards holds the whole model: what it owns, and that a prompt's rows are split over the cards as in the two-board layouts.
Written by hand from the model; the config is that of test_deepseek_v41_five_stages.py."""

import importlib.util
from pathlib import Path

from vllm.models.deepseek_v41 import contract
from vllm.models.deepseek_v41.model import _PrefillRows

spec = importlib.util.spec_from_file_location("five", Path(__file__).with_name("test_deepseek_v41_five_stages.py"))
five = importlib.util.module_from_spec(spec)
spec.loader.exec_module(five)
config = five.config


def test_one_stage(config):
    (plan,) = contract.stage_plans(config, (0,))
    assert (plan.first, plan.stop, plan.own_sources) == (0, 40, (2, 8, 14, 20))
    assert (plan.mirror_source, plan.export_source, plan.upstream_engram, plan.tail_engram, plan.sends_engram) == (None,) * 5
    assert plan.is_first and plan.is_last and plan.commits and plan.holds_embedding
    assert (plan.receives, plan.sends) == ((), ())
    assert contract.prefill_skip_stage(plan, 20, False)


def test_its_prompt_rows_are_split():
    assert _PrefillRows.supports(0, 40)
    assert not _PrefillRows.supports(0, 39) and not _PrefillRows.supports(1, 40)


def test_seats_are_a_card_each(monkeypatch):
    monkeypatch.delenv(contract.DIAGNOSTIC_KNOB, raising=False)
    seats = contract.worker_seats(1, 4)
    assert [s.card for s in seats] == [0, 1, 2, 3] and not any(s.shared for s in seats)
