# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LAST_ROWS, its arithmetic: which rows each layer runs near a prompt's end.

A slot's life is played on positions alone. A layer's row is good when its input row and the 127
rows before it are good, where the kernels look for them: among the rows of the same call, or in
the layer's ring under position mod 256. What anything reads later must be good."""

import importlib.util
import random
import sys
import types
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.models.deepseek_v41 import last_rows, prefill_skip
from vllm.models.deepseek_v41.last_rows import Both, Cone, Cut, Replay, parse, plan
from vllm.v1.core.sched.v41_multi_seq import RingPath, RingTrack

LAYERS = range(20, 40)


@pytest.fixture(scope="module", autouse=True)
def modules_of_a_built_package():
    """A worktree with no built package behind it lacks these. The engine's imports alone ask for them; no test here uses one."""
    with pytest.MonkeyPatch.context() as patch:
        for name, has in {"vllm._C": {}, "vllm.assets": {"__path__": []}, "vllm.assets.base": {"get_cache_dir": None}}.items():
            if name not in sys.modules and importlib.util.find_spec(name) is None:
                absent = types.ModuleType(name)
                vars(absent).update(has)
                patch.setitem(sys.modules, name, absent)
        yield


class Slot:
    """Rings of layers 20 to 39 and the drafter's rows, as positions with a good / not good mark."""

    def __init__(self, rule, skip_rows=3072):
        self.rule, self.track = rule, RingTrack(skip_rows, rule)
        self.at = np.full((20, 256), -1)  # the position a ring's row was written at
        self.good = np.zeros((20, 256), bool)
        self.draft = np.zeros(40_000, bool)
        self.saved = None
        self.read = 10**9  # the lowest window position a layer behind the source read since a chunk began

    def put(self, layer, positions, good):
        positions, good = positions[-256:], good[-256:]
        self.at[layer - 20, positions % 256], self.good[layer - 20, positions % 256] = positions, good

    def layer(self, i, first, good, floor):
        """Rows [first, first + len(good)) of a call: which of them come out good."""
        before = np.arange(first - 127, first)
        slot = before % 256
        old = (self.at[i - 20, slot] == before) & self.good[i - 20, slot]
        old |= before < max(floor, 0)  # no such row, or one that is left out
        live = np.concatenate((old, good))
        bad = np.concatenate(([0], np.cumsum(~live)))
        return good & (bad[128:] == bad[:-128])

    def forward(self, start, rows, prompt_len):
        cut = plan(self.rule, start, rows, prompt_len, self.track.lo) if self.rule else None
        skip = (cut is not None and cut.skips) or prefill_skip.skip_step([start], [rows], [prompt_len], 3072)
        end, good, tap = start + rows, np.ones(rows, bool), np.ones(rows, bool)
        for i in LAYERS:
            first = end - len(good)
            here = np.arange(first, end)
            if skip and i > 20:
                self.at[i - 20], self.good[i - 20] = -1, False
                tap[:] &= i < 37
                continue
            if i >= 37:
                tap[: rows - len(good)] = False
                tap[rows - len(good) :] &= good
            gives = rows if cut is None else cut.of(i)
            if skip:
                gives = 0
            floor = cut.floor if cut is not None and i > 20 else 0
            lead = len(good) - gives
            if lead:
                self.put(i, here[:lead], good[:lead])
            out = np.zeros(0, bool)
            if gives:
                out = self.layer(i, first + lead, good[lead:], floor)
                self.put(i, here[lead:], good[lead:])
                if i > 20:
                    self.read = min(self.read, max(first + lead - 127, floor, 0))
            if gives == 0 and i > 20:
                skip = True  # the layers behind it have no row
            good = out
        self.draft[start:end] = tap
        ended = self.track.forward(start, rows, prompt_len)
        if ended:
            self.saved = self.at.copy(), self.good.copy()
        return good

    def start(self, at):
        path = self.track.start(at)
        if path is RingPath.RESTORE:
            self.at, self.good = self.saved[0].copy(), self.saved[1].copy()

    def rings_good(self, first, end):
        rows = np.arange(max(first, 0), end)
        return bool(((self.at[:, rows % 256] == rows) & self.good[:, rows % 256]).all())

    def check_rings(self, end, what):
        assert self.rings_good(self.track.lo, end), (what, "rings", self.track.lo, end)

    def check(self, end, what):
        """What is read behind this place: the rings where the record says they are good, and the drafter's
        128 rows before any place from which the slot can go on."""
        self.check_rings(end, what)
        first = next((a for a in range(max(end - 124, 1), end + 1) if self.track.live_clean(a)), None)
        assert first is not None, (what, "no place to go on from")
        assert self.draft[max(first - 127, 0) : end].all(), (what, "drafter", first, end)


def read(slot, start, prompt_len, budget, what):
    """A request's prompt in chunks; the row that is sampled must be good."""
    at = start
    while at < prompt_len:
        rows = min(budget, prompt_len - at)
        out = slot.forward(at, rows, prompt_len)
        at += rows
    assert len(out) and out[-1], (what, "the sampled row")
    slot.check(prompt_len, what)


def life(rule, seed, turns=12):
    """One slot's chats: cold reads, turns of any size, rounds of the answer, rewinds, forks, reads that end early."""
    dice, slot = random.Random(seed), Slot(rule)
    end = prompt = 0
    for turn in range(turns):
        kind = dice.choice(["cold", "turn", "turn", "turn", "rewind", "fork", "one", "left"])
        budget = dice.choice([4092, 4092, 4092, 2048, 1024])
        size = dice.choice([dice.randint(1, 20), dice.randint(21, 300), dice.randint(301, 3000), dice.randint(3001, 9500)])
        what = (seed, turn, kind, end, size, budget)
        if not end or end > 25_000 or kind in ("cold", "left"):
            start = 0
        elif kind == "fork":
            start = prompt // 16 * 16 - 16  # the cache gives back one block less than it holds
        elif kind == "rewind":
            start = (end - dice.randint(0, 124)) // 16 * 16
        else:
            start = end
        if start and slot.track.path(start) is RingPath.STALE:
            assert kind != "turn" and kind != "one"
            start = 0  # no hit: the chat is read from its beginning
        slot.start(start)
        if start:
            assert slot.rings_good(start - 127, start), (what, "before the start")
        prompt = start + (1 if kind == "one" else size)
        if kind == "left" and prompt > 2 * budget:
            slot.forward(0, budget, prompt)
            if slot.track.live_clean(budget):
                assert slot.rings_good(budget - 127, budget), (what, "a read left early")
            assert not prefill_skip.session_record_ok(budget, prompt, 3072, True)
            end = 0
            continue
        read(slot, start, prompt, budget, what)
        end = prompt
        for _ in range(dice.randint(0, 40)):
            out = slot.forward(end, 6, prompt)
            assert out.all(), (what, "a round")
            end += dice.randint(1, 6)
        slot.start(end)  # the rejected rows are not of the chat
        slot.check(end, what)
        if dice.random() < 0.2:
            # stopped for want of room and read again: its prompt and its answer, in chunks
            slot.start(0)
            for at in range(0, end, budget):
                out = slot.forward(at, min(budget, end - at), prompt)
            assert out[-1], (what, "the sampled row, read again")
            slot.check(end, (what, "read again"))


@pytest.mark.parametrize("rule", [None, Cone(), Replay(128), Replay(512), Both(128), Both(512)], ids=str)
def test_every_row_that_is_read_later_is_good(rule):
    for seed in range(40):
        life(rule, seed)


def test_every_length_of_a_read_s_end():
    for rule in (Cone(), Replay(128), Both(512)):
        for prompt in [*range(4092 - 3, 4092 + 260), *range(8184 - 70, 8184 + 5), *range(1, 200), 2542, 2543, 6634, 6635, 7164]:
            slot = Slot(rule)
            slot.start(0)
            read(slot, 0, prompt, 4092, (rule, prompt))
            assert slot.track.live_clean(max(prompt - 31, 1)), (rule, prompt, "a hit is floored to 16 rows, less 16")


def left_early(rule):
    """A read that ends behind its next to last chunk, however few rows were left: the record may call only good rows good."""
    for behind in range(1, 700):
        slot = Slot(rule)
        slot.start(0)
        slot.forward(0, 4092, 4092 + behind)
        slot.check_rings(4092, (rule, behind))


@pytest.mark.parametrize("rule", [Cone(), Replay(128), Replay(512), Both(128), Both(512)], ids=str)
def test_a_read_left_before_its_last_rows(rule):
    left_early(rule)


@pytest.mark.parametrize(("rule", "refuses"), [(None, False), (Cone(), False), (Replay(512), False), (Both(512), True)], ids=str)
def test_a_short_chunk_inside_a_prompt_is_right_or_refused(rule, refuses):
    """No scheduler of ours makes one today. With the cone a number takes it for granted that the chunk before gave as many rows as a whole one."""
    refused = right = 0
    for short in (17, 20, 34, 63, 64, 100, 300, 600):
        for rest in (*range(1, 700, 23), 3100, 4092):
            slot, at, prompt = Slot(rule), 0, 4092 + short + rest
            slot.start(0)
            try:
                for rows in (4092, short, rest):
                    out = slot.forward(at, rows, prompt)
                    at += rows
            except RuntimeError as said:
                assert "so short a one" in str(said), (rule, short, rest, said)
                refused += 1
                continue
            assert out[-1], (rule, short, rest, "the sampled row")
            slot.check(prompt, (rule, short, rest))
            right += 1
    assert right > 100 and (refused > 0) == refuses, (right, refused)


@pytest.mark.parametrize("rule", [Cone(), Replay(128), Replay(512), Both(128), Both(512)], ids=str)
def test_a_prompt_s_end_in_sixes(rule):
    """VLLM_V41_RAM_KNOWN, up to its largest value: behind a chat and behind a long chunk no row reads one that was never made, and nothing is refused."""
    for left in range(2, 130):
        for before, rounds in ((4092, 0), (4092, 3), (300, 25), (9000, 60)):
            slot, end = Slot(rule), before
            slot.start(0)
            read(slot, 0, before, 4092, (rule, left, before))
            for _ in range(rounds):
                slot.forward(end, 6, before)
                end += 2
            slot.start(end)
            read(slot, end, end + left, 6, (rule, left, before, rounds))


def test_a_short_chunk_too_far_from_the_end_is_still_refused():
    """The guard as it was, where the rows behind the chunk reach back to rows that it did not give: 129 rows behind it are the last that do not."""
    for rows in (6, 17, 100):
        assert plan(Both(512), 8000, rows, 8000 + rows + 129, 7873) is None or rows >= last_rows.FUSED
        with pytest.raises(RuntimeError, match="so short a one"):
            plan(Both(512), 8000, rows, 8000 + rows + 130, 7873)


def test_with_the_cone_a_number_looks_back_as_far_as_alone():
    """Any prompt behind any chat, in chunks: the first window row and the rows of the layers down to 35 are the number's own."""
    dice = random.Random(4)
    for _ in range(3000):
        rows = dice.choice([128, 512])
        alone, both = RingTrack(3072, Replay(rows)), RingTrack(3072, Both(rows))
        end = 0
        for _ in range(dice.randint(1, 3)):
            budget = dice.choice([1024, 4086, 4092])
            prompt = end + dice.choice([dice.randint(17, 700), dice.randint(1, 9500)])
            while end < prompt:
                n = min(budget, prompt - end)
                if n < 17 and prompt - end == n and end and rows + 32 < budget:
                    break  # so short a step says itself that it cannot leave rows out
                a, b = plan(Replay(rows), end, n, prompt, alone.lo), plan(Both(rows), end, n, prompt, both.lo)
                given, floor = (a.given, a.floor) if a else ((n,) * 20, 0)
                got = (b.given, b.floor) if b else ((n,) * 20, 0)
                assert got[1] == floor, (rows, end, n, prompt)
                assert got[0] == tuple(min(x, last_rows.gives(Cone(), i, end, n, prompt)) for i, x in zip(LAYERS, given)), (rows, end, n, prompt)
                alone.forward(end, n, prompt), both.forward(end, n, prompt)
                end += n
            if end < prompt:
                break
            assert alone.lo == both.lo  # behind a prompt both say the same


# -- with the engine's own prefix cache and slot table ----------------------------------------
def next_turn(rule, n, answer, kept, monkeypatch):
    """A chat of ``n`` prompt tokens is read and answered; its next turn brings the first text back, with the answer or
    without. How many rows before that text's end the turn starts; None where the whole chat is read again."""
    import torch

    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core import kv_cache_manager as cache
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.v41_multi_seq import V41SlotTable
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, SlidingWindowMLASpec
    from vllm.v1.request import Request

    init_none_hash(sha256)
    for name, value in dict(_V41_SESSION_PREFIX=True, _V41_PREFILL_SKIP_ROWS=3072, _V41_LAST_ROWS=rule is not None).items():
        monkeypatch.setattr(cache, name, value)
    spec = SlidingWindowMLASpec(
        block_size=16, num_kv_heads=1, head_size=512, dtype=torch.float16, alignment=16 * 1024, sliding_window=134
    )
    manager = cache.KVCacheManager(
        KVCacheConfig(num_blocks=1500, kv_cache_tensors=[], kv_cache_groups=[KVCacheGroupSpec(["l"], spec)]),
        max_model_len=16384, max_in_flight_tokens=16384, enable_caching=True, use_eagle=True, log_stats=False, hash_block_size=16,
    )  # fmt: skip
    table = manager.v41_multi_seq_slots = V41SlotTable(2, 124, True, snapshot_hits=True, skip_rows=3072, last=rule)

    def serve(name, words, answer):
        request = Request(
            request_id=name, prompt_token_ids=words, sampling_params=SamplingParams(max_tokens=900), pooling_params=None,
            block_hasher=get_request_block_hasher(16, sha256),
        )  # fmt: skip
        _, start = manager.get_computed_blocks(request)
        request.num_computed_tokens = start
        slot = table.assign(request)

        def forward(rows):
            assert manager.allocate_slots(request, rows) is not None
            plan(rule, request.num_computed_tokens, rows, len(words), table.rings[slot].lo)
            table.forward(name, rows)
            request.num_computed_tokens += rows

        while request.num_computed_tokens < len(words):
            forward(min(4092, len(words) - request.num_computed_tokens))
        request.append_output_token_ids([100_000 + k for k in range(answer)])
        for k in range(0, answer, 6):
            forward(min(6, answer - k))
        text = list(request.all_token_ids)
        table.release(request)
        manager.free(request)
        return start, text

    _, text = serve("a", list(range(1, n + 1)), answer)
    text = text if kept else text[:n]
    start, _ = serve("b", text + [7] * 877, 0)
    return len(text) - start if start else None


# the last chunk's rows: about every pass of 64, where a number's kept rows are fewest
ENDS = [4092 + k for k in (1, 15, 16, 17, 19, 20, 63, 64, 65, 80, 83, 84, 127, 144, 147, 148, 160, 192, 260)] + [2000, 8184 + 17]


@pytest.mark.parametrize("rule", [Cone(), Replay(128), Replay(512), Both(512)], ids=str)
def test_the_next_turn_finds_its_chat(rule, monkeypatch):
    for n in ENDS:
        back = next_turn(rule, n, 200, False, monkeypatch)
        assert back is not None and 16 <= back <= 31, (rule, n, back)  # what GRAIN stands for
        for answer in (4, 40):
            assert next_turn(rule, n, answer, True, monkeypatch) is not None, (rule, n, answer)


def test_a_grain_of_one_block_reads_a_chat_again(monkeypatch):
    monkeypatch.setattr(last_rows, "GRAIN", 16)
    cold = [n - 4092 for n in ENDS if next_turn(Replay(128), n, 200, False, monkeypatch) is None]
    assert {16, 17, 19, 80, 83, 144, 147} <= set(cold)


def broken_need(monkeypatch):
    monkeypatch.setattr(last_rows, "PASS", 1)
    real = Cone.need
    monkeypatch.setattr(Cone, "need", lambda self, i: real(self, i) - (21 < i < 39))


def broken_record(monkeypatch):
    monkeypatch.setattr(Cone, "good_from", lambda self, lo, start, rows, prompt_len: lo)


def broken_replay_record(monkeypatch):
    monkeypatch.setattr(Replay, "good_from", lambda self, lo, start, rows, prompt_len: lo)


def broken_both(monkeypatch):
    """The record of the number alone: it says 544 rows of layer 39's ring are good, 256 are."""
    monkeypatch.setattr(Both, "good_from", Replay.good_from)


def broken_look(monkeypatch):
    monkeypatch.setattr(Both, "looks_from", Replay.looks_from)


def test_a_number_that_looks_back_by_the_cone_is_caught(monkeypatch):
    """As first written: 256 rows before a long prompt's end every layer lost sight of the rows before."""
    broken_look(monkeypatch)
    with pytest.raises(AssertionError):
        test_with_the_cone_a_number_looks_back_as_far_as_alone()


def broken_grain(monkeypatch):
    monkeypatch.setattr(last_rows, "GRAIN", -16)


@pytest.mark.parametrize(
    ("spoil", "rule"),
    [(broken_need, Cone()), (broken_record, Cone()), (broken_replay_record, Replay(128)), (broken_grain, Replay(128)), (broken_need, Both(512)), (broken_record, Both(512))],
    ids=lambda x: getattr(x, "__name__", str(x)),
)
def test_a_broken_count_or_record_is_caught(monkeypatch, spoil, rule):
    spoil(monkeypatch)
    with pytest.raises((AssertionError, RuntimeError)):
        left_early(rule)
        for seed in range(40):
            life(rule, seed)
        for prompt in range(4092, 4092 + 260):
            slot = Slot(rule)
            slot.start(0)
            read(slot, 0, prompt, 4092, prompt)


def test_the_counts_by_hand():
    # layer 38 fills the last ring: 256. One layer further up a row needs 127 rows more.
    # 893 rows: layer 34 needs 256 + 4 x 127 = 764, in passes of 64: 768; layer 33 891: all 893.
    cut = plan(Cone(), 128_000, 893, 128_893, 127_900)
    assert cut.given == (893,) * 14 + (768, 640, 512, 384, 256, 64) and not cut.floor and not cut.skips
    # the end of a long read, 4,092 rows: layer 20 gives 256 + 18 x 127 = 2,542, so 2,560
    cut = plan(Cone(), 40_920, 4092, 45_012, 0)
    assert cut.given == tuple(range(2560, 255, -128)) + (64,)
    # the chunk before the last, 816 rows behind it: 2,542 - 816 = 1,726; layer 34 needs 764, none of them here
    cut = plan(Cone(), 4092, 4092, 9000, 0)
    assert cut.given[0] == 1728 and cut.given[13] == 128 and cut.given[14:] == (0,) * 6
    assert plan(Cone(), 0, 4092, 4092 + 2542, 0).skips and not plan(Cone(), 0, 4092, 4092 + 2541, 0).skips
    # 128: 160 rows, in passes of 64 192, and nothing before them
    cut = plan(Replay(128), 128_000, 893, 128_893, 127_900)
    assert cut.given == (192,) * 20 and cut.floor == 128_893 - 192
    assert plan(Replay(128), 128_000, 150, 128_150, 127_800) is None  # a short turn reads the chat's rows before it
    # 100 rows behind the chunk: 60 of the 160 are its own, so 64, and the last chunk reads no row before them
    cut = plan(Replay(128), 0, 4092, 4192, 0)
    assert cut.given == (64,) * 20 and cut.floor == 4028
    cut = plan(Replay(128), 4092, 100, 4192, 4028)
    assert cut.given == (100,) * 20 and cut.floor == 4028
    # the chunk before was left out whole: the first rows run have nothing before them
    assert plan(Replay(128), 0, 4092, 4262, 0).skips
    cut = plan(Replay(128), 4092, 170, 4262, 4092)
    assert cut.given == (170,) * 20 and cut.floor == 4092
    with pytest.raises(RuntimeError, match="so short a step"):
        plan(Replay(128), 4092, 9, 4101, 4092)
    # 512 and the cone: 544 rows in passes of 64 are 576; layer 36 needs 256 + 2 x 127 = 510, layer 37 383, layer 38 256
    cut = plan(Both(512), 128_000, 893, 128_893, 127_900)
    assert cut.given == (576,) * 16 + (512, 384, 256, 64) and cut.floor == 128_893 - 576
    assert plan(Replay(512), 128_000, 893, 128_893, 127_900).given == (576,) * 20
    # the end of a prompt of 9,000: the record of the chunks before says 8,744, layer 39's ring; layer 21 looks back to 8,424
    assert plan(Both(512), 8184, 816, 9000, 8744).floor == plan(Replay(512), 8184, 816, 9000, 8184).floor == 9000 - 576
    # 500 rows behind the chunk before, which gave 64
    assert plan(Both(512), 8184, 500, 8684, 8428).floor == plan(Replay(512), 8184, 500, 8684, 8120).floor == 8120
    # 300 rows: every layer runs the turn whole but the last ones, and all of them read the chat's rows before it
    cut = plan(Both(512), 128_000, 300, 128_300, 127_744)
    assert cut.given == (300,) * 18 + (256, 64) and not cut.floor
    for rule in (Cone(), Replay(128)):
        assert plan(rule, 5000, 6, 5000, 4744) is None  # a round of the answer


def test_the_switch_s_values():
    assert parse("0") is None and parse("cone") == Cone() and parse("256") == Replay(256) and parse("512+cone") == Both(512)
    assert parse("512") != parse("512+cone")
    for text in ("", "1", "127", "-128", "Cone", "12.8", "on", "+cone", "127+cone", "cone+cone", "512+", "512cone"):
        with pytest.raises(ValueError, match="VLLM_V41_LAST_ROWS"):
            parse(text)


def test_today_s_record_is_untouched():
    for seed in range(20):
        dice, a, b = random.Random(seed), RingTrack(3072), RingTrack(3072, None)
        at, prompt = 0, dice.randint(1, 20_000)
        while at < prompt:
            rows = min(4092, prompt - at)
            assert a.forward(at, rows, prompt) == b.forward(at, rows, prompt) and (a.lo, a.end) == (b.lo, b.end)
            want = max(0, at + rows - 256, *((at + rows + 2286,) if at + rows <= prompt - 3072 else ()))
            assert a.lo >= want
            at += rows


@pytest.mark.parametrize("rows, keep", [(4092, 2560), (2560, 2432), (893, 768), (893, 192), (770, 64), (4090, 4032)])
@pytest.mark.parametrize("split", [True, False])
def test_every_card_gets_its_rows_once(rows, keep, split):
    for rank in range(4):
        first, last = last_rows.wanted(rows, keep, rank, split)
        got = np.zeros(rows, int)
        for peer in range(4):
            both = last_rows.common(last_rows.held(rows, peer), (first, last))
            if both:
                got[slice(*both)] += 1
        assert got[first:last].all() and got.sum() == last - first == (keep // 4 if split else keep)


# -- the worker around one forward -----------------------------------------------------------
@pytest.fixture
def worker(monkeypatch):
    """The model state's own binding over a model that notes what it is bound to."""
    from vllm.models.deepseek_v41 import prefill_skip
    from vllm.v1.worker.gpu.model_states import deepseek_v41 as state

    bound = []
    me = NS(
        _prefill_skip=state._PrefillSkip(
            rows=3072, bind=lambda on: bound.append(("skip", on)), helpers=prefill_skip, pooling=False,
            spec_method=None, report=False, counter=prefill_skip.SkipCounter(),
        ),
        device=NS(type="cpu"), v41_multi_seq=True, _prompt_logprobs=np.zeros(4, bool),
        model_config=NS(enable_return_routed_experts=False), _bind_last_rows=lambda cut: bound.append(("rows", cut)),
        _v41_inner=NS(tail_side=None, v41_slots=NS(current=2, num_slots=4), _v41_skip_rows=3072), _ring_tracks=None,
    )  # fmt: skip
    own = state.DeepseekV41ModelState
    me._ring_slots = lambda: own._ring_slots(me)
    me._last_rows_cut = lambda *batch: own._last_rows_cut(me, *batch)

    def forward(rule, start, rows, prompt_len, mode="NONE", fail=False, **changes):
        me._last_rows = rule
        me._ring_slots()
        me._ring_tracks[2] = RingTrack(3072, rule)
        me._ring_tracks[2].lo, me._ring_tracks[2].end = changes.pop("lo", 0), start
        batch = NS(
            num_reqs=1, num_scheduled_tokens=np.array([rows]), num_computed_tokens_np=np.array([start]),
            idx_mapping_np=np.array([3]), req_ids=["a"], is_dummy_batch=changes.pop("dummy", False),
        )  # fmt: skip
        requests = NS(prompt_len=NS(np=np.array([0, 0, 0, prompt_len])), req_id_to_index={"a": 3})
        bound.clear()
        me._prompt_logprobs[3] = changes.pop("logprobs", False)
        me.model_config.enable_return_routed_experts = changes.pop("experts", False)
        inside = None
        with own._prefill_skip_bound(me, batch, requests, state.CUDAGraphMode[mode], **changes):
            inside = list(bound)
            if fail:
                raise KeyError("the forward")
        return inside, list(bound)[len(inside) :]

    forward.bound = bound
    return forward


def test_a_cut_is_bound_for_one_forward(worker):
    cut = plan(Cone(), 128_000, 893, 128_893, 0)
    off = [("skip", False), ("rows", None)]
    assert worker(Cone(), 128_000, 893, 128_893) == ([("skip", False), ("rows", cut)], off)
    with pytest.raises(KeyError):
        worker(Cone(), 128_000, 893, 128_893, fail=True)
    assert worker.bound[-2:] == off
    # 2,542 rows behind it: today's rule would run it whole, the cone stops behind layer 20
    assert worker(Cone(), 0, 4092, 6634)[0] == [("skip", True)]
    assert worker(None, 0, 4092, 6634)[0] == [("skip", False)]
    assert worker(None, 0, 4092, 7164)[0] == [("skip", True)]
    # the slot's own record: the rows before 4,028 are not to be read
    assert worker(Replay(128), 4092, 100, 4192, lo=4028)[0][1] == ("rows", Cut(100, (100,) * 20, 4028))
    assert worker(Cone(), 5000, 6, 5000, mode="FULL")[0] == [("skip", False)]


def test_what_needs_every_row_gets_every_row(worker):
    for asked in ("logprobs", "experts"):
        assert worker(Cone(), 128_000, 893, 128_893, **{asked: True})[0] == [("skip", False)]
        assert worker(Cone(), 0, 4092, 6634, **{asked: True})[0] == [("skip", False)]
    for quiet in ("dummy", "for_capture"):
        assert worker(Cone(), 128_000, 893, 128_893, **{quiet: True}) == ([], [])
    with pytest.raises(ValueError, match="eager"):
        worker(Cone(), 128_000, 893, 128_893, mode="FULL")


def test_a_step_a_graph_may_run_is_never_cut(worker):
    for rule in (Cone(), Replay(128)):
        for rows in range(1, 17):
            for behind in (0, 1, 7, 200, 3000):
                assert plan(rule, 1000, rows, 1000 + rows + behind, 0) is None
        assert worker(rule, 1000, 6, 1007, mode="FULL")[0] == [("skip", False)]


# -- what the model refuses -------------------------------------------------------------------
def test_only_the_build_it_is_made_for(monkeypatch):
    from vllm.models.deepseek_v41 import model

    monkeypatch.setenv("VLLM_V41_LAST_ROWS", "cone")
    monkeypatch.setenv("VLLM_V41_PREFILL_FUSED_ATTN", "1")
    for name in ("_PACKED_KV", "_WINDOW_RINGS", "_HC_FUSED"):
        monkeypatch.setattr(model, name, True)
    monkeypatch.setattr(model, "get_tensor_model_parallel_world_size", lambda: 4)
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: 0)

    def check(**changes):
        stage = dict(stage=NS(stages=2, rank=1), _v41_skip_after=20, start_layer=20, end_layer=40, _v41_skip_rows=3072, tail_side=None)
        c = NS(num_hidden_layers=changes.pop("num_hidden_layers", 40))
        model.DeepseekV41Model._check_last_rows(NS(**{**stage, **changes}), c)

    check()
    check(start_layer=0, end_layer=20)
    check(stage=NS(stages=1, rank=0), start_layer=0, end_layer=40)
    for changes, said in [
        (dict(stage=NS(stages=3, rank=1)), "two stages"), (dict(start_layer=14, end_layer=28), "two stages"),
        (dict(num_hidden_layers=41), "40 layers"), (dict(_v41_skip_rows=0), "PREFILL_SKIP_ROWS"),
        (dict(tail_side=object()), "PROMPT_TAIL"),
    ]:  # fmt: skip
        with pytest.raises(ValueError, match=said):
            check(**changes)
    for name in ("_PACKED_KV", "_WINDOW_RINGS", "_HC_FUSED"):
        with monkeypatch.context() as m, pytest.raises(ValueError, match="VLLM_V41_LAST_ROWS needs"):
            m.setattr(model, name, False)
            check()
    with monkeypatch.context() as m:  # what a chat's windows hold behind a cut is the store's own rule: test_deepseek_v41_store_marks.py
        m.setenv("VLLM_V41_STORE", "1")
        check()
    for name, value in [("VLLM_V41_PREFILL_FUSED_ATTN", "2"), ("VLLM_V41_READ_SLICES", "1")]:
        with monkeypatch.context() as m, pytest.raises(ValueError, match=name):
            m.setenv(name, value)
            check()


def test_a_chat_is_recorded_only_behind_its_prompt():
    from vllm.models.deepseek_v41.prefill_skip import session_record_ok

    assert session_record_ok(9000, 9000, 3072) and session_record_ok(8500, 9000, 3072)
    assert session_record_ok(9000, 9000, 3072, True) and not session_record_ok(8999, 9000, 3072, True)


# -- the kept rows on their way to all four cards -----------------------------------------------------------------------
def _carried(monkeypatch, rows, keep, carry=None):
    """_PrefillRows._carry_to_all on four played cards: what each of them goes on with, and the rows of every gather."""
    model = pytest.importorskip("vllm.models.deepseek_v41.model")
    carry = carry or model._PrefillRows._carry_to_all
    whole = torch.arange(rows * 3, dtype=torch.float32).view(rows, 3)
    given, got = [[], [], [], []], [None] * 4
    for turn in range(2):  # first every card says what it gives, then each hears all
        for card in range(4):
            monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda card=card: card)
            calls = iter(range(99))

            def gather(local, dim, card=card, calls=calls):
                n = next(calls)
                if not turn:
                    given[card].append(local.clone())
                    return local.repeat(4, 1)
                return torch.cat([one[n] for one in given])

            monkeypatch.setattr(model, "tensor_model_parallel_all_gather", gather)
            first, last = last_rows.held(rows, card)
            got[card] = torch.full((keep, 3), float("nan"))
            carry(model._PrefillRows(rows, (rows + 3) // 4, slice(first, last)), whole[first:last].clone(), got[card], keep)
    return whole[rows - keep :], got, [[len(x) for x in one] for one in given]


@pytest.mark.parametrize("rows", [768, 769, 770, 771, 893, 1024, 4090, 4091, 4092])
@pytest.mark.parametrize("keep", [64, 192, 576, 704, 767])
def test_every_card_gets_the_kept_rows(monkeypatch, rows, keep):
    want, got, sizes = _carried(monkeypatch, rows, keep)
    assert all(torch.equal(one, want) for one in got)
    assert sizes[0] == sizes[1] == sizes[2] == sizes[3] and max(sizes[0]) <= last_rows.PASS  # a gather wants the same of all


def test_a_card_that_gives_its_first_rows_is_caught(monkeypatch):
    import inspect
    import textwrap

    from vllm.models.deepseek_v41 import model

    source = textwrap.dedent(inspect.getsource(model._PrefillRows._carry_to_all))
    right = "mine = mine[len(mine) - (kept[rank][1] - kept[rank][0]) :]"
    assert source.count(right) == 1
    space = vars(model).copy()
    exec(source.replace(right, "pass"), space)  # noqa: S102 - our own source with one line left out

    def wrong(self, *args):
        space["get_tensor_model_parallel_rank"], space["tensor_model_parallel_all_gather"] = model.get_tensor_model_parallel_rank, model.tensor_model_parallel_all_gather
        return space["_carry_to_all"](self, *args)

    want, got, _ = _carried(monkeypatch, 4092, 192, wrong)
    assert not any(torch.equal(one, want) for one in got)


@pytest.mark.parametrize(("text", "links"), [("cone", True), ("128", False), ("512", False), ("1000", False)])
def test_only_the_cone_wants_links_of_its_own(text, links):
    """Its rows move by sends (model._connect_cards); a number's by the group's gather, whether they stay divided or not."""
    assert last_rows.by_links(last_rows.parse(text)) is links
