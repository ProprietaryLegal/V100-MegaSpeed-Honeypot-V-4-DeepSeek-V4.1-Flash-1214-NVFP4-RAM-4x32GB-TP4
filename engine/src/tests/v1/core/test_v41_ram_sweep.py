# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_SWEEP in the scheduler: when a step takes several chunks of a read, and that nothing else changes.

The real scheduler of one stage, one step in flight. Expected values are arithmetic from the rule: a prompt is cut where it was cut before,
into chunks of 4,092 rows and a rest. While one request is open and nobody waits a step takes up to K of them. It ends 3,072 rows or more before
the prompt's end or at the prompt's end; a rest of one to eight rows goes alone."""

import pytest
import torch

from vllm.config import SpeculativeConfig
from vllm.models.deepseek_v41 import last_rows, read_half, sweep
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_manager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched import v41_multi_seq as m
from vllm.v1.kv_cache_interface import SlidingWindowMLASpec
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, DraftTokenIds, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

from .utils import EOS_TOKEN_ID, create_requests, create_scheduler

CHUNK, DRAFTS, BLOCK = 4092, 5, 16
WINDOW = SlidingWindowMLASpec(block_size=BLOCK, num_kv_heads=1, head_size=512, dtype=torch.float16, sliding_window=134)  # as it is served


def switch(monkeypatch, lanes):
    monkeypatch.setattr(read_half, "ON", False)
    for name, value in (("LANES", lanes), ("ON", lanes > 0), ("STEP", lanes * CHUNK)):
        monkeypatch.setattr(sweep, name, value)


def scheduler_of(monkeypatch, lanes, **options):
    """The scheduler of one stage as it is served (tools/four)."""
    switch(monkeypatch, lanes)
    for knob, value in {
        m.KNOB: "1", m.DECODE_TURNS_KNOB: "16", m.PREFILL_BURST_KNOB: "2", m.PREFILL_CHUNK_KNOB: "0", m.SNAPSHOT_HIT_KNOB: "1",
        m.PROMPT_END_HOLD_KNOB: "128", "VLLM_V41_PREFILL_SKIP_ROWS": "3072", m.READ_FEWEST_KNOB: "1",
    }.items():  # fmt: skip
        monkeypatch.setenv(knob, value)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap, device_id=0: cap == (7, 0))
    monkeypatch.setattr(current_platform, "device_type", "cuda")  # also where no driver is seen
    monkeypatch.setattr("vllm.v1.core.sched.scheduler.multi_seq_decision", lambda config: (True, "test"))
    monkeypatch.setattr(kv_cache_manager, "_V41_SESSION_PREFIX", True)
    monkeypatch.setattr(SpeculativeConfig, "use_dspark", lambda self: True)
    scheduler = create_scheduler(
        async_scheduling=False, max_num_seqs=3, num_speculative_tokens=DRAFTS, max_num_batched_tokens=CHUNK, **{"num_blocks": 60000, **options}
    )
    scheduler.use_v2_model_runner = True
    scheduler.scheduler_config.mixed_prefill_step_latency_ms = 0  # as served: a prompt beside a writer is not cut to 512 rows (tools/four/serve.yaml)
    scheduler.max_model_len = scheduler.kv_cache_manager.max_model_len = 1 << 20
    return scheduler


def serve(scheduler, waiting):
    """waiting: (steps sent before it arrives, request). Every step sent: (chat, first row, rows)."""
    sent = []
    while waiting or scheduler.has_requests():
        while waiting and (len(sent) >= waiting[0][0] or not scheduler.has_requests()):
            at, request = waiting.pop(0)
            request.arrival_time = float(at)
            scheduler.add_request(request)
        before = {r.request_id: r.num_computed_tokens for r in scheduler.running}
        out = scheduler.schedule()
        if not out.total_num_scheduled_tokens:
            scheduler.update_from_output(out, EMPTY_MODEL_RUNNER_OUTPUT)
            continue
        ((chat, rows),) = out.num_scheduled_tokens.items()
        at = before[chat] if chat in before else out.scheduled_new_reqs[0].num_computed_tokens
        sent.append((int(chat[5:-2]), at, rows))
        samples = at + rows >= scheduler.requests[chat].num_prompt_tokens
        scheduler.update_from_output(out, ModelRunnerOutput(
            req_ids=[chat], req_id_to_index={chat: 0}, sampled_token_ids=[[7] if samples else []], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
        ))  # fmt: skip
        if samples:
            scheduler.update_draft_token_ids(DraftTokenIds([chat], [list(range(1, DRAFTS + 1))]))
        assert len(sent) < 20000
    return sent


def play(monkeypatch, chats, lanes, tool=None):
    """chats: (steps sent before it arrives, prompt rows, rounds of its answer)."""
    scheduler = scheduler_of(monkeypatch, lanes)
    if tool:
        tool(scheduler)
    waiting = []
    for i, (after, rows, rounds) in enumerate(chats):
        (request,) = create_requests(num_requests=1, num_tokens=rows, max_tokens=rounds)
        request.request_id = f"cell:{i}-0"
        waiting.append((after, request))
    return serve(scheduler, waiting)


def apart(sent):
    return [(chat, at + k, min(CHUNK, rows - k)) for chat, at, rows in sent for k in range(0, rows, CHUNK)]


def read(sent, chats, chat=0):
    return [rows for c, at, rows in sent if c == chat and at < chats[chat][1]]


C = CHUNK


@pytest.mark.parametrize(("lanes", "prompt", "steps"), [
    (8, 877, [877]), (8, C, [C]), (8, C + 8, [C, 8]), (8, C + 9, [C + 9]), (8, 5396, [5396]), (8, 2 * C, [2 * C]), (8, 15000, [15000]),
    (8, 8 * C, [8 * C]), (8, 8 * C + 5, [7 * C, C, 5]), (8, 8 * C + 500, [7 * C, C + 500]), (8, 8 * C + 3071, [7 * C, C + 3071]),
    (8, 8 * C + 3072, [8 * C, 3072]), (8, 40000, [8 * C, C + 3172]), (8, 9 * C, [8 * C, C]), (8, 128000, [8 * C] * 3 + [7 * C + 1148]),
    (2, 15000, [2 * C, C + 2724]), (2, 13276, [2 * C, C + 1000]), (2, 8684, [C, C + 500]), (2, 3 * C, [2 * C, C]), (2, 4 * C + 9, [2 * C, C, C + 9]),
    (4, 15000, [15000]), (4, 5 * C + 100, [4 * C, C + 100]), (4, 4 * C + 100, [3 * C, C + 100]),
])  # fmt: skip
def test_a_lone_read(monkeypatch, lanes, prompt, steps):
    chats = [(0, prompt, 12)]
    off, on = (play(monkeypatch, chats, n) for n in (0, lanes))
    assert max(rows for *_, rows in off) <= C
    assert read(on, chats) == steps
    assert apart(on) == off


def talk(monkeypatch, prompts, lanes, answer=12):
    """One chat's requests, one after the other; a later one begins with all that stands."""
    scheduler = scheduler_of(monkeypatch, lanes, enable_prefix_caching=True, kv_cache_spec=WINDOW, num_blocks=2303)
    init_none_hash(sha256)
    hasher = get_request_block_hasher(BLOCK, sha256)
    params = SamplingParams(max_tokens=answer, ignore_eos=True)
    params.update_from_generation_config({}, EOS_TOKEN_ID)
    waiting, stands = [], []
    for number, rows in enumerate(prompts):
        stands = stands + [10 + (number * 7919 + k * 31) % 90000 for k in range(rows - len(stands))]
        waiting.append((1 << 30, Request(request_id=f"cell:{number}-0", prompt_token_ids=list(stands), sampling_params=params, pooling_params=None, block_hasher=hasher)))
        stands += [7] * answer
    sent = serve(scheduler, waiting)
    return [[(at, rows) for chat, at, rows in sent if chat == number and at < prompt] for number, prompt in enumerate(prompts)]


@pytest.mark.parametrize("more", [600, 5396, 8184, 15000, 34000])
def test_a_follow_up_begins_wide_where_it_goes_on(monkeypatch, more):
    prompts = [20001, 20013 + more]
    off, on = (talk(monkeypatch, prompts, n) for n in (0, 8))
    assert [(0, *s) for s in off[1]] == apart([(0, *s) for s in on[1]])
    begins = on[1][0][0]
    assert begins == off[1][0][0] == 20013 // BLOCK * BLOCK - BLOCK
    left = prompts[1] - begins
    assert len(on[1]) == (1 if left <= 8 * C else 2) and len(off[1]) == -(-left // C)


def test_two_that_read_do_so_in_wide_steps(monkeypatch):
    chats = [(0, 40 * C + 300, 12), (2, 5 * C + 300, 12)]
    off, on = (play(monkeypatch, chats, n) for n in (0, 4))
    for chat in (0, 1):
        assert [s for s in apart(on) if s[0] == chat] == [s for s in off if s[0] == chat]  # its chunks and rounds are those of single steps
    assert read(on, chats) == [4 * C] * 9 + [3 * C, C + 300] and read(on, chats, 1) == [4 * C, C + 300]
    came = next(i for i, (chat, *_) in enumerate(on) if chat == 1)
    assert came == 2 and read(on[came:], chats, 1) == read(on, chats, 1)  # the shorter one goes first, as without the switch


@pytest.mark.parametrize(("burst", "rounds"), [("1", [126, 64, 64, 64, 48]), ("2", [126, 0, 128, 0, 112])])
def test_a_writer_has_its_rounds_for_every_row_that_is_read(monkeypatch, burst, rounds):
    """16 rounds a chunk of 4,092 rows, as ever, and no step of more than four chunks while the writer is there. Behind a chat's own prompt come 128
    rounds before anybody reads. VLLM_V41_MULTI_SEQ_PREFILL_BURST=2, the default, is made for two boards that overlap; on one it doubles the wait."""

    def with_burst(scheduler):
        multi = scheduler.v41_multi_seq
        multi.policy = multi.policy._replace(prefill_burst=int(burst))

    chats = [(0, 16, 700), (3, 20 * C + 300, 20)]
    off, on = (play(monkeypatch, chats, n, with_burst) for n in (0, 8))
    assert [s for s in apart(on) if s[0] == 1] == [s for s in off if s[0] == 1]
    assert read(on, chats, 1) == [4 * C] * 4 + [3 * C, C + 300]
    where = [i for i, (chat, at, _) in enumerate(on) if chat == 1 and at < chats[1][1]]
    assert [b - a - 1 for a, b in zip(where, where[1:])] == rounds
    assert sum(chat == 0 for chat, *_ in on) == sum(chat == 0 for chat, *_ in off)


def test_a_read_goes_on_by_eight_chunks_once_the_writer_has_ended(monkeypatch):
    chats = [(0, 16, 40), (3, 24 * C + 300, 20)]
    off, on = (play(monkeypatch, chats, n) for n in (0, 8))
    assert sorted(apart(on)) == sorted(off)
    assert read(on, chats, 1) == [4 * C, 8 * C, 8 * C, 4 * C + 300]


@pytest.mark.parametrize("under_way", [False, True], ids=["between two steps", "while a step runs"])
@pytest.mark.parametrize("behind", [1, 2])
@pytest.mark.parametrize("lanes", [0, 8])
def test_a_read_that_is_cancelled_leaves_nothing_behind(monkeypatch, lanes, behind, under_way):
    """Chat 0 reads 20 chunks and is cancelled behind its first or second step. A cancel comes between two steps or while one runs: the engine
    takes them in before it hands the step's output over. The next chat reads as in a server that has just started, and every block is free again."""
    scheduler = scheduler_of(monkeypatch, lanes)
    free = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    (gone, stays) = create_requests(num_requests=2, num_tokens=20 * C, max_tokens=12)
    gone.request_id, stays.request_id = "cell:0-0", "cell:1-0"
    scheduler.add_request(gone)
    for step in range(1, behind + 1):
        out = scheduler.schedule()
        assert out.num_scheduled_tokens == {"cell:0-0": 8 * C if lanes else C}
        if under_way and step == behind:
            scheduler.finish_requests("cell:0-0", RequestStatus.FINISHED_ABORTED)
        scheduler.update_from_output(out, ModelRunnerOutput(
            req_ids=["cell:0-0"], req_id_to_index={"cell:0-0": 0}, sampled_token_ids=[[]], logprobs=None, prompt_logprobs_dict={}, pooler_output=[]
        ))  # fmt: skip
    if not under_way:
        scheduler.finish_requests("cell:0-0", RequestStatus.FINISHED_ABORTED)
    sent = serve(scheduler, [(0, stays)])
    alone = play(monkeypatch, [(0, 20 * C, 12)], lanes)
    assert [s[1:] for s in sent] == [s[1:] for s in alone] and {chat for chat, *_ in sent} == {1}
    assert [rows for _, _, rows in sent[: 3 if lanes else 20]] == ([8 * C, 8 * C, 4 * C] if lanes else [C] * 20)
    assert not scheduler.has_unfinished_requests() and scheduler.v41_multi_seq.wide == 0
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free


def test_read_half_still_wants_to_be_alone(monkeypatch):
    chats = [(0, 16, 700), (3, 9 * C + 300, 20)]
    monkeypatch.setattr(sweep, "BESIDE", 0)
    assert not read_half.BESIDE
    off, on = (play(monkeypatch, chats, n) for n in (0, 8))
    assert on == off


def test_no_free_blocks_no_wide_steps(monkeypatch):
    asked = []

    def full(scheduler):
        def has_room(request, rows, *where):
            asked.append(rows)
            return False

        scheduler.kv_cache_manager.has_room = has_room

    chats = [(0, 20 * C, 5)]
    assert play(monkeypatch, chats, 8, full) == play(monkeypatch, chats, 0)
    assert set(asked) == {k * C for k in range(2, 9)}


def test_a_read_that_wants_every_row_goes_as_ever(monkeypatch):
    def with_logprobs(scheduler):
        add = scheduler.add_request

        def adds(request):
            request.sampling_params.prompt_logprobs = 1
            add(request)

        scheduler.add_request = adds

    assert max(rows for *_, rows in play(monkeypatch, [(0, 5 * C, 5)], 8, with_logprobs)) == C


@pytest.mark.parametrize("last", ["0", "cone", "128", "448", "512+cone"])
@pytest.mark.parametrize("prompt", [15000, 7 * C + 500, 8 * C, 40000])
def test_the_rings_stand_as_after_single_steps(monkeypatch, last, prompt):
    monkeypatch.setenv(last_rows.KNOB, last)
    switch(monkeypatch, 8)
    one, single = (m.RingTrack(3072, last_rows.rule()) for _ in range(2))
    for track in (one, single):
        track.start(0)
    at = 0
    while at < prompt:
        left = prompt - at
        rows = sweep.joined(at, left, [C] * (left // C) + [left % C] * (left % C > 0)) or min(left, C)
        cuts, alone = one.cuts(at, rows, prompt), []
        ended = one.step(at, rows, prompt)
        for _, start, some in apart([(0, at, rows)]):
            alone.append(None if single.last is None else last_rows.plan(single.last, start, some, prompt, single.lo))
            again = single.forward(start, some, prompt)
        assert list(cuts) == alone  # a lane is cut as its chunk would be
        assert ended == again == (at + rows == prompt)
        held = [a for a in m.RingTrack.__slots__ if a != "begins"]
        assert [getattr(one, a) for a in held] == [getattr(single, a) for a in held]
        assert one.begins == at  # the window's pages before the step's first row are gone, however many chunks it takes
        at += rows


def test_behind_layer_20_the_last_rows_alone_run(monkeypatch):
    """512+cone by hand: 544 rows before the prompt's end, in passes of 64, and where the cone is narrower (layers 36 to 39) 510, 383, 256 and 1."""
    monkeypatch.setenv(last_rows.KNOB, "512+cone")
    switch(monkeypatch, 8)

    def rows(prompt):
        track = m.RingTrack(3072, last_rows.rule())
        track.start(0)
        step = sweep.Step(0, 0, prompt, prompt, track.cuts(0, prompt, prompt))
        return [step.experts(layer) for layer in (19, 20, 35, 36, 37, 38, 39)]

    assert rows(3 * C + 2000) == [(C, C, C, 2000), (576,), (576,), (512,), (384,), (256,), (64,)]
    # the last chunk has 300 rows: 244 more come from the one before it, but only as far as the cone goes
    assert rows(3 * C + 300) == [(C, C, C, 300), (256, 300), (256, 300), (256, 300), (128, 300), (256,), (64,)]


def test_the_plan_refuses_what_it_would_not_have_made(monkeypatch):
    switch(monkeypatch, 4)
    step = sweep.Step(0, 0, 3 * C + 500, 3 * C + 500, (None,) * 4)
    assert [step.skips(k) for k in range(4)] == [True, True, False, False]
    assert [step.experts(layer) for layer in (0, 19, 20, 39)] == [(C, C, C, 500)] * 2 + [(C, 500)] * 2
    assert sweep.Step(0, C, 9 * C, 4 * C, (None,) * 4).experts(20) == ()
    cut = last_rows.Cut(500, (500,) * 20)
    for cuts in ((None,) * 3, (None, None, cut, None)):  # not a cut for every chunk; one of another chunk's length
        with pytest.raises(ValueError, match="are not those of the chunks"):
            sweep.Step(0, 0, 3 * C + 500, 3 * C + 500, cuts)
    for start, prompt, rows in ((0, C, C), (0, 5 * C, 5 * C), (0, 2 * C + 100, 2 * C), (0, C + 5, C + 5), (0, 2 * C, 3 * C), (-1, 3 * C, 2 * C)):
        with pytest.raises(ValueError, match=sweep.KNOB):
            sweep.Step(0, start, prompt, rows, (None,) * -(-rows // C))
    assert not sweep.is_step(4096) and sweep.is_step(C + 9) and sweep.most_rows(4096) == 4 * C
    assert [sweep.parse(t) for t in ("", "0", "2", "8")] == [0, 0, 2, 8]
    for wrong in ("1", "9", "-2", "all", "2.5"):
        with pytest.raises(ValueError, match=sweep.KNOB):
            sweep.parse(wrong)


def test_refusals(monkeypatch):
    switch(monkeypatch, 8)
    monkeypatch.setenv(m.KNOB, "1")
    make = lambda **kw: m.V41SchedulerMultiSeq(3, 160, True, **{"token_budget": C, "pipeline_depth": 1, **kw})  # noqa: E731
    make()
    for wrong in (dict(token_budget=8184), dict(pipeline_depth=2), dict(group_decode=2)):
        with pytest.raises(ValueError, match=sweep.KNOB):
            make(**wrong)
    monkeypatch.setattr(read_half, "ON", True)
    with pytest.raises(ValueError, match=sweep.KNOB):
        make()
