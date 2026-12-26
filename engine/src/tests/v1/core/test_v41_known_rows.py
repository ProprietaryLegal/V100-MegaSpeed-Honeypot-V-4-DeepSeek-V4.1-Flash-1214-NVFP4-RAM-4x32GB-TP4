# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_KNOWN: a short prompt is read six rows a step, and nothing else changes.

The real scheduler of one stage. Expected values are arithmetic: ``left`` rows of a chat that goes on give ceil(left / 6) steps of six rows each. Where
``left`` is no multiple of six the first step counts for left % 6 rows, so the next one begins so far behind it and the last one ends the prompt."""

import pytest

from vllm.models.deepseek_v41 import known_rows, last_rows
from vllm.v1.core.sched import v41_multi_seq as m

from .test_v41_ram_sweep import C, play, read, talk

FIRST = 20001  # a chat's first prompt; the next request finds 20,013 tokens and starts at 19,984
BEGINS = 19984


def sixes(at, left):
    """(first row, rows) of each step for ``left`` rows from ``at`` on."""
    ends = at + left
    if left < 6:  # what a wide chunk leaves runs as ever: nothing before it was six known rows
        return [(at, left)]
    return [(at, 6)] + [(first, 6) for first in range(at + (left % 6 or 6), ends, 6)]


@pytest.fixture
def known(monkeypatch):
    monkeypatch.setenv("VLLM_V41_LAST_ROWS", "512+cone")
    return lambda rows: monkeypatch.setenv(known_rows.KNOB, str(rows))


@pytest.mark.parametrize("lanes", [0, 8])
@pytest.mark.parametrize("left", [30, 31, 35, 36, 47, 48, 49, 70, 877])
def test_a_follow_up(monkeypatch, known, left, lanes):
    known(48)
    steps = talk(monkeypatch, [FIRST, BEGINS + left], lanes)[1]
    assert steps == (sixes(BEGINS, left) if left <= 48 else [(BEGINS, left)])
    assert steps[-1][0] + steps[-1][1] == BEGINS + left


def test_who_asks_for_the_prompts_own_probabilities_is_read_as_ever(monkeypatch, known):
    """They are counted from every row of a step, and of a known step only some count (CHECK-6)."""

    def with_them(scheduler):
        add = scheduler.add_request

        def adds(request):
            request.sampling_params.prompt_logprobs = 1
            add(request)

        scheduler.add_request = adds

    chats = [(0, 3 * C + 35, 12)]
    known(48)
    assert read(play(monkeypatch, chats, 8, with_them), chats) == [C, C, C, 35]
    assert read(play(monkeypatch, chats, 0), chats) == [C, C, C, *[6] * 6]  # the same text without them, chunk by chunk


def test_off_nothing_is_cut(monkeypatch, known):
    known(0)
    assert [rows for _, rows in talk(monkeypatch, [FIRST, BEGINS + 35], 8)[1]] == [35]


@pytest.mark.parametrize("prompt", [19, 48, 49, C, C + 8, C + 40, 3 * C + 500, 8 * C + 5])
def test_every_row_is_read_and_rounds_stay(monkeypatch, known, prompt):
    chats = [(0, prompt, 12)]
    known(0)
    off = play(monkeypatch, chats, 8)
    known(48)
    on = play(monkeypatch, chats, 8)
    steps = [(first, rows) for _, first, rows in on if first < prompt]
    wide = [s for s in steps if prompt - s[0] > 48]
    at = sum(rows for _, rows in wide)
    assert wide == [(first, rows) for _, first, rows in off][: len(wide)] and all(rows > 6 for _, rows in wide)
    if at == 0:  # a text's first step has no graph, so a short new one is read whole, as ever
        assert steps == [(0, prompt)]
    else:
        assert steps[len(wide) :] == (sixes(at, prompt - at) if at < prompt else [])
    assert [s for s in on if s[1] >= prompt] == [s for s in off if s[1] >= prompt]  # its rounds


def test_a_writer_beside_it_loses_no_row(monkeypatch, known):
    prompt = C + 8  # the last eight rows of such a text run by themselves (test_a_lone_read)
    chats = [(0, 5000, 40), (6, prompt, 12)]
    known(48)
    sent = play(monkeypatch, chats, 8)
    assert [(at, rows) for chat, at, rows in sent if chat == 1 and at < prompt] == [(0, C), (C, 6), (C + 2, 6)] == [(0, C), *sixes(C, 8)]
    assert sum(read(sent, chats, 0)) == 5000


@pytest.mark.parametrize("text", ["6", "1", "130", "-7", "six", "", "4\u0668"])
def test_refused(monkeypatch, text):
    monkeypatch.setenv(known_rows.KNOB, text)
    with pytest.raises(ValueError, match=known_rows.KNOB):
        known_rows.most()


def test_the_farthest_chunk_looks_no_farther_than_the_ring():
    assert known_rows.MOST == 129 and m.RING_ROWS == 256
    assert all(known_rows.chunk(left, left, 129) == (min(left, 6) if left > 1 else left) for left in range(130))


def test_what_counts():
    assert [known_rows.counts(100, 6, left, 48) for left in range(5, 20)] == [6, 6, 1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6, 1]
    assert known_rows.counts(0, 6, 19, 48) == 6 and known_rows.counts(100, 6, 49, 48) == 6  # a text's first step; not among the known rows
    assert all(known_rows.counts(100, rows, 19, 48) == rows for rows in range(1, 20) if rows != 6)


@pytest.mark.parametrize("most", [48, 129])
@pytest.mark.parametrize("rule", ["512+cone", "512", "cone"])
def test_the_window_rows_a_step_looks_for_are_good(rule, most):
    """The worker's own plan (last_rows.plan) before every step, behind a read prompt and an answer: no step is refused and none is cut."""
    rule = last_rows.parse(rule)
    for prompt in (5000, 5001, 9217):
        for left in range(7, most + 1):
            track = m.RingTrack(3072, rule)
            for at in range(0, prompt, C):
                track.forward(at, min(C, prompt - at), prompt)
            hit = prompt // 16 * 16 - 16
            assert track.start(hit) is not m.RingPath.STALE
            at, ends, steps = hit, hit + left, 0
            while at < ends:
                rows = known_rows.chunk(ends - at, ends - at, most)
                assert last_rows.plan(rule, at, rows, ends, track.lo) is None
                over = track.forward(at, rows, ends)
                assert over == (at + rows == ends)
                at, steps = at + known_rows.counts(at, rows, ends - at, most), steps + 1
            assert (at, steps) == (ends, -(-left // 6)) and track.live_clean(ends // 16 * 16 - 16)
