# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_DRAFT_CONTEXT_ROWS: every drafter row that can be read is written."""

import inspect
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41 import dspark
from vllm.models.deepseek_v41.draft_context import (
    DRAFT_WINDOW,
    MIN_SHARE_ROWS,
    MIN_SPLIT_ROWS,
    RANKS,
    ContextShare,
    LastRows,
    keep_rows,
    last_rows,
)
from vllm.v1.core.sched.v41_store import saved_pages

REACH, WINDOW = 124, 134  # the scheduler's default and sliding_window + 6


def written(chunks, keep):
    """Positions the drafter writes over a prompt read in ``chunks``."""
    rows, start = set(), 0
    for tokens in chunks:
        shares = [ContextShare.plan(tokens, keep, rank) for rank in range(RANKS)]
        if shares[0] is None:
            assert shares == [None] * RANKS
            part = range(tokens)
        else:
            part = [r for s in shares for r in range(s.begin, s.end)]
            assert part == list(range(shares[0].first, tokens))
        rows.update(start + r for r in part)
        start += tokens
    return rows, start


def test_no_share_is_shorter_than_the_measured_limit():
    # 16 is a measurement on one card, not a value of the code.
    assert MIN_SHARE_ROWS == 16
    for keep in (MIN_SPLIT_ROWS, 256, 320, 448):
        for tokens in range(1, 4097):
            shares = [ContextShare.plan(tokens, keep, r) for r in range(RANKS)]
            if shares[0] is not None:
                assert min(s.end - s.begin for s in shares) >= 16, (tokens, keep)


@pytest.mark.parametrize("block", [16, 32, 64])
def test_every_reachable_row_is_written_from_any_chunk_end(block):
    keep = keep_rows(REACH, WINDOW, block, block)
    draw = random.Random(1223)
    cases = [
        [4092] * 3 + [2168, 1024, 1024, 1024],
        [893],
        [4092, 1],
        [4092, 63, 64, 65],
        [4092, 79, 80, 81],
        [1024, 5, 5, 5],
        [keep],
        [keep + 1],
    ]
    cases += [
        [draw.choice([1, 7, 63, 65, 79, 80, 300, 893, 4092]) for _ in range(6)]
        for _ in range(200)
    ]
    for chunks in cases:
        for stop in range(1, len(chunks) + 1):  # an abort leaves any chunk last
            rows, end = written(chunks[:stop], keep)
            # A hit at h in [end - REACH, end] reads the window before h.
            low = max(0, end - REACH - DRAFT_WINDOW)
            assert set(range(low, end)) <= rows, (chunks[:stop], low)
        begin = end - chunks[-1]
        pages = saved_pages(end, block, WINDOW, block, begin)
        saved = range(pages.start * block, end)
        assert set(saved) <= rows, (chunks, saved)


def test_a_smaller_keep_would_miss_a_reachable_row():
    rows, end = written([4092], REACH + DRAFT_WINDOW - 4)
    assert not set(range(end - REACH - DRAFT_WINDOW, end)) <= rows


@pytest.mark.parametrize("tokens", range(1, 700))
def test_each_rank_stays_on_the_long_kernels(tokens):
    shares = [ContextShare.plan(tokens, 320, rank) for rank in range(RANKS)]
    if tokens < MIN_SPLIT_ROWS:
        assert shares == [None] * RANKS
        return
    assert all(s.end - s.begin > 8 for s in shares)
    assert all(s.end - s.begin == s.width for s in shares[:-1])


@pytest.mark.parametrize("bad", [(0, 134, 16, 16), (124, 127, 16, 16)])
def test_keep_rows_refuses_an_impossible_geometry(bad):
    with pytest.raises(ValueError):
        keep_rows(*bad)


@pytest.mark.parametrize("tokens", [80, 81, 321, 893, 4092])
def test_the_divided_chunk_stores_the_bytes_of_the_whole_one(monkeypatch, tokens):
    """The real store_prompt_context and the real per-row order of operations;
    the CUDA-only row kernels are replaced by per-row CPU arithmetic."""
    torch.manual_seed(0)
    weight = torch.randn(3 * 32, 512)
    names = [f"layers.{i}" for i in range(3)]
    monkeypatch.setattr(dspark, "attention_qdq", lambda x: (x * 8).round() / 8)
    monkeypatch.setattr(dspark, "apply_rope", lambda x, p, t: x * (p[:, None] % 7 + 1))

    def insert(cache, values, slots):
        assert values.is_contiguous() and values.shape == (slots.numel(), 512)
        keep = slots >= 0
        cache.view(-1, 512)[slots[keep]] = values[keep]

    monkeypatch.setattr(dspark, "insert_context_slots", insert)

    def model():
        layers = [
            SimpleNamespace(
                attn=SimpleNamespace(
                    wkv=lambda s, i=i: s * (i + 1),
                    kv_norm=lambda s: s + 0.5,
                    window_cache=SimpleNamespace(
                        kv_cache=torch.full((300, 16, 512), float("nan")), prefix=n
                    ),
                )
            )
            for i, n in enumerate(names)
        ]
        return SimpleNamespace(
            layers=layers,
            rope=None,
            keys=None,
            combine_hidden_states=lambda x: torch.stack([r @ weight for r in x]),
        )

    taps = [torch.randn(tokens, 32) for _ in range(3)]
    positions = torch.arange(tokens) + 128000
    slots = {n: torch.randperm(4800)[:tokens] for n in names}
    slots[names[1]][-1] = -1  # an unwritable row stays unwritten

    whole = model()
    dspark.V41DraftModel.precompute_and_store_context_kv(
        whole, whole.combine_hidden_states(torch.cat(taps, -1)), positions, slots
    )
    shares = [ContextShare.plan(tokens, 320, rank) for rank in range(RANKS)]
    parts = []
    monkeypatch.setattr(
        dspark,
        "tensor_model_parallel_all_gather",
        lambda x, dim: parts.append(x) or x.new_zeros(4 * len(x), x.shape[1]),
    )
    for share in shares:
        dspark.V41DraftModel.store_prompt_context(model(), taps, positions, slots, share)
    assert len({p.shape for p in parts}) == 1  # equal transfers on every rank
    monkeypatch.setattr(
        dspark, "tensor_model_parallel_all_gather", lambda x, dim: torch.cat(parts)
    )
    first = shares[0].first
    for share in shares:
        divided = model()
        dspark.V41DraftModel.store_prompt_context(
            divided, taps, positions, slots, share
        )
        for a, b, name in zip(whole.layers, divided.layers, names):
            want = a.attn.window_cache.kv_cache.view(-1, 512)
            have = b.attn.window_cache.kv_cache.view(-1, 512)
            at = slots[name][first:]
            assert torch.equal(want[at[at >= 0]], have[at[at >= 0]])
            dropped = slots[name][:first]
            assert have[dropped[dropped >= 0]].isnan().all()  # really not computed


# -- VLLM_V41_DRAFT_WINDOW_FIRST ---------------------------------------------------------------

KEEP = 896  # what a server of two stages computes: reach, window, grain and block of its boot


def _late_faults(split, keep=KEEP, lengths=range(80, 4097)):
    """What is wrong with a split of a prompt end's rows in two parts, or None."""
    for tokens in lengths:
        today = [ContextShare.plan(tokens, keep, rank) for rank in range(RANKS)]
        parts = [split(tokens, keep, rank) for rank in range(RANKS)]
        if any(p is None for p in parts):
            if not all(p is None for p in parts):
                return f"{tokens}: the four cards do not agree"
            if tokens >= 208 and keep >= 208:
                return f"{tokens}: not divided"
            continue
        for shares in zip(*parts):  # the window's four, then the late four
            if len({(s.first, s.tokens, s.width) for s in shares}) != 1 or min(s.end - s.begin for s in shares) < MIN_SHARE_ROWS:
                return f"{tokens}: unequal or short shares"
        rows = [r for window, late in parts for s in (window, late) for r in range(s.begin, s.end)]
        if sorted(rows) != [r for s in today for r in range(s.begin, s.end)]:
            return f"{tokens}: not each row of today once"
        window = parts[0][0]
        if window.first > tokens - DRAFT_WINDOW or window.tokens != tokens:
            return f"{tokens}: the first drafts read a row that is not there yet"
    return None


def test_the_two_parts_hold_each_row_once_and_the_window_first():
    assert _late_faults(ContextShare.window_first) is None
    assert ContextShare.window_first(207, KEEP, 0) is None and ContextShare.window_first(4092, 207, 0) is None


@pytest.mark.parametrize("window, early", [(127, 127), (128, 127), (128, 129), (127, 128)])
def test_a_wrong_split_is_seen(window, early):
    def split(tokens, keep, rank):
        return ContextShare.plan(tokens, window, rank), ContextShare.plan(tokens - early, keep - early, rank)

    assert _late_faults(split, lengths=range(300, 4097)) is not None


class _Step:
    """One prompt end through the speculator's own hooks; what the drafter's cache holds when the drafts are made and at the end."""

    def __init__(self, monkeypatch, tokens, window_first, ends=True):
        from vllm.v1.worker.gpu.spec_decode.dspark import v41

        torch.manual_seed(1)
        self.rank, self.calls, self.cache = 0, [], torch.full((tokens,), float("nan"))
        self.taps, self.positions = [torch.arange(tokens).float()[:, None] for _ in range(3)], torch.arange(tokens) + 5000
        self.slots = torch.randperm(tokens)
        monkeypatch.setattr(v41, "get_tensor_model_parallel_rank", lambda: self.rank)
        step = self

        class Dflash:  # DFlashSpeculator.propose as far as the context goes (dflash/speculator.py: combine, then store, then draft)
            def propose(s, batch):
                s.hidden_states = torch.zeros(1, 4)
                s._combine_aux_hidden_states(step.taps)
                s._precompute_context_kv(None, step.positions, [step.slots])
                step.at_drafts = step.cache.clone()
                return "drafts"

        self.s = s = v41.V41DSparkSpeculator.__new__(v41.V41DSparkSpeculator)
        s._paths_logged, s._context_keep, s._model_state, s._round = set(), KEEP, None, None
        s._prompt_rows = s._prompt_context = s._round_taps = None
        s._window_first_on = window_first
        s._require_model_state = lambda: SimpleNamespace(temperature_np=np.zeros(4))
        s._group = lambda: None
        s.model = SimpleNamespace(rounds_have_a_tail=False, prompts_have_one_matrix=False, store_prompt_context=self.store, get_draft_kv_cache_layer_names=lambda: ["layers.0"])
        monkeypatch.setattr(v41.DSparkSpeculator, "propose", Dflash.propose)
        self.batch = SimpleNamespace(num_reqs=1, num_tokens=tokens, idx_mapping_np=np.array([0]), idx_mapping=torch.zeros(1), is_incomplete_prefilling_np=np.array([not ends]))

    def store(self, taps, positions, slots, share):
        """All four cards' part of the call, as the gather brings them."""
        self.calls.append(share)
        rows = torch.arange(share.first, share.tokens)
        assert torch.equal(positions[rows], rows + 5000)
        self.cache[slots["layers.0"][rows]] = taps[0][share.first : share.tokens][:, 0]

    def complete(self, rows):
        return torch.equal(self.cache[self.slots[rows]], rows.float())


@pytest.mark.parametrize("tokens", [80, 207, 208, 893, 4092])
def test_the_speculator_drafts_between_the_two_parts(monkeypatch, tokens):
    step = _Step(monkeypatch, tokens, window_first=True)
    assert step.s.propose(step.batch) == "drafts"
    seen = step.at_drafts[step.slots[max(0, tokens - DRAFT_WINDOW) :]]
    assert not seen.isnan().any()  # the first drafts find their window
    assert len(step.calls) == 1 and (step.s._late_context is None) == (tokens < 208)
    if tokens >= 208:
        assert step.calls[0].rows == DRAFT_WINDOW
        with pytest.raises(RuntimeError, match="never computed"):  # the runner forgot the late part
            step.s.propose(step.batch)
    step.s.store_late_context()
    assert step.complete(torch.arange(max(0, tokens - KEEP), tokens)) and step.s._late_context is None
    before = len(step.calls)
    step.s.store_late_context()  # a second call, or a step without a late part
    assert len(step.calls) == before


@pytest.mark.parametrize("fault", ["left out", "slots one off", "the window again"])
def test_a_wrong_late_part_is_seen(monkeypatch, fault):
    step = _Step(monkeypatch, 893, window_first=True)
    step.s.propose(step.batch)
    taps, positions, slots, share = step.s._late_context
    if fault == "left out":
        step.s._late_context = None
    elif fault == "slots one off":
        step.s._late_context = (taps, positions, {"layers.0": step.slots.roll(1)}, share)
    else:
        step.s._late_context = (taps, positions, slots, step.calls[0])
    step.s.store_late_context()
    assert not step.complete(torch.arange(893))


@pytest.mark.parametrize("window_first, ends", [(False, True), (True, False)])
def test_off_or_inside_a_prompt_the_calls_are_todays(monkeypatch, window_first, ends):
    step = _Step(monkeypatch, 893, window_first, ends)
    step.s.propose(step.batch)
    assert step.calls == [ContextShare.plan(893, KEEP, 0)] and step.s._late_context is None


def test_the_runner_sends_the_drafts_then_the_late_rows_then_copies_the_pages():
    from vllm.v1.worker.gpu import model_runner

    text = inspect.getsource(model_runner)
    at = [text.index(call) for call in ("self.speculator.propose(\n                input_batch,\n                attn_metadata", "self.pp_handler.broadcast(", "self.draft_tokens_handler.set_draft_tokens(", "self.speculator.store_late_context()", "self.v41_multi_seq.after_draft()")]
    assert at == sorted(at) and text.count("store_late_context()") == 1


# -- VLLM_V41_TAP_ROWS: of a tap only the rows the drafter reads --------------------------------
def _four_cards(tap, keep, make=last_rows):
    """``last_rows`` on every card; the gather is their four parts one behind the other."""
    tokens, width, parts = len(tap), -(-len(tap) // 4), []

    class Sent(Exception):
        pass

    def send(part):
        parts.append(part.clone())
        raise Sent

    quarters = [tap[r * width : (r + 1) * width] for r in range(4)]
    for rank, own in enumerate(quarters):
        with pytest.raises(Sent):
            make(own, tokens, rank, keep, send)
    assert len({p.shape for p in parts}) == 1  # one size for the transfer
    return [make(own, tokens, rank, keep, lambda part: torch.cat(parts)) for rank, own in enumerate(quarters)]


# by hand: 320 rows lie in the last card's quarter from 1,280 rows on, in two before; a last card one to three rows short
LENGTHS = [768, 769, 770, 771, 893, 1277, 1278, 1279, 1280, 1281, 1283, 1284, 2168, 3069, 4089, 4090, 4091, 4092]


def _tap(tokens):
    return torch.arange(tokens * 3).view(tokens, 3).float()


@pytest.mark.parametrize("keep", [80, 320, 448])
def test_every_card_keeps_the_last_rows_of_the_chunk(keep):
    for tokens in LENGTHS:
        tap = _tap(tokens)
        for kept in _four_cards(tap, keep):
            assert len(kept) == tokens and torch.equal(kept.kept, tap[-keep:])
            assert kept.kept.untyped_storage().nbytes() == keep * 3 * 4  # and holds nothing else
            for rank in range(RANKS):
                shares = [ContextShare.plan(tokens, keep, rank), *(ContextShare.window_first(tokens, keep, rank) or ())]
                for share in shares:
                    part = slice(share.begin, share.end)
                    assert torch.equal(kept[part], tap[part])


def _wrong_block(local, tokens, rank, keep, gather):
    return last_rows(local, tokens, rank, keep, lambda part: gather(part).roll(len(part), 0))


def _padded_behind(local, tokens, rank, keep, gather):
    width = -(-tokens // 4)
    if len(local) == width:
        return last_rows(local, tokens, rank, keep, gather)
    mine = torch.cat((local, local[: width - len(local)]))[-min(width, keep) :]
    return last_rows(local, tokens, rank, keep, lambda part: gather(mine))


def _one_off(local, tokens, rank, keep, gather):
    return last_rows(local.roll(1, 0), tokens, rank, keep, gather)


@pytest.mark.parametrize("make", [_wrong_block, _padded_behind, _one_off])
def test_a_wrong_exchange_is_seen(make):
    bad = [n for n in LENGTHS if any(not torch.equal(k.kept, _tap(n)[-320:]) for k in _four_cards(_tap(n), 320, make))]
    # filled up behind: wrong wherever the last card has fewer rows than the others
    assert bad == (LENGTHS if make is not _padded_behind else [n for n in LENGTHS if n % 4])


def test_a_row_that_was_not_kept_cannot_be_read():
    tap = LastRows(torch.ones(320, 3), 893)
    for part in (slice(572, 893), slice(0, 893), slice(573, 894), slice(None, 893), slice(600, 600), slice(573, 893, 2), 892, slice(-320, None)):
        with pytest.raises((IndexError, TypeError)):
            tap[part]
    with pytest.raises(ValueError):
        LastRows(torch.ones(320, 3), 320)
    with pytest.raises(ValueError, match="not rank 1's"):
        last_rows(torch.ones(100, 3), 893, 1, 320, lambda part: part)


@pytest.mark.parametrize("window_first", [False, True])
@pytest.mark.parametrize("tokens", [768, 893, 4092])
def test_the_speculator_finds_all_it_reads_in_the_kept_rows(monkeypatch, tokens, window_first):
    step = _Step(monkeypatch, tokens, window_first)
    step.s._context_keep = 320  # as every start of such a server said (reach 124, window 134, grain and block 16)
    step.taps = [LastRows(tap[-320:].clone(), tokens) for tap in step.taps]
    assert step.s.propose(step.batch) == "drafts"
    step.s.store_late_context()
    assert step.complete(torch.arange(tokens - 320, tokens))


def test_only_a_trial_run_may_ask_for_every_row(monkeypatch):
    step = _Step(monkeypatch, 893, window_first=False)
    tap = LastRows(torch.ones(320, 3), 893)
    (whole,) = step.s._whole_taps([tap])
    assert whole.shape == (893, 3) and whole[:573].eq(0).all() and whole[573:].eq(1).all()
    step.s._round = (True, None, None)  # a real step
    with pytest.raises(RuntimeError, match="not kept"):
        step.s._whole_taps([tap])


@pytest.mark.parametrize("on", [False, True])
def test_the_switch_decides_and_short_chunks_keep_all(monkeypatch, on):
    from vllm.models.deepseek_v41 import draft_context as d

    monkeypatch.setenv(d.TAPS, str(int(on)))
    monkeypatch.setattr(d, "_kept", None)
    assert d.kept_taps(4092) is None  # before the speculator's word, as in the first trial run
    d.keep_taps(320)
    assert (d.kept_taps(4092), d.kept_taps(320)) == ((320, None) if on else (None, None))
