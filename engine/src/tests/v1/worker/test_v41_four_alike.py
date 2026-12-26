# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_FOUR_ALIKE: four cards that are alike say nothing; one word spoiled on one card, at every place, is found and named.

The four cards are played one after the other through the runner's own ``sample`` (test_deepseek_v41_one_choice) or through the class
itself, and meet in four threads or four processes over the real board. What is expected is the place where the test did the spoiling."""

import json
import os
import queue
import threading
import time
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models import test_deepseek_v41_one_choice as choice
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1 import v41_four_alike as four
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreRequestType, FinishReason
from vllm.v1.engine.core import EngineCoreProc, EngineShutdownState
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.spec_decode import coupled_draw
from vllm.v1.worker.gpu.pp_utils import PendingRecv, PPHandler
from vllm.v1.worker.gpu.v41_hop import _PAGE, BACK_BYTES, SLOTS, BackTake

VOCAB, WIDTH, ROWS = 4 * 96, 128, 6


def at_once(words):
    held = words.numpy().copy()
    return lambda: held


def together(parts):
    """The four cards' host parts at the same time; the first fault of one is the fault of all."""
    out, faults = [None] * 4, []

    def run(card):
        try:
            out[card] = parts[card]()
        except Exception as fault:
            faults.append(fault)

    threads = [threading.Thread(target=run, args=(c,)) for c in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    if faults:
        raise faults[0]
    return out


@pytest.fixture
def boards():
    memory = np.zeros(four.Board.TURNS * 4 * (four.ROOM + 2), dtype=np.int64)
    return [four.Board(memory, card) for card in range(4)]


@pytest.fixture
def cards(boards, tmp_path):
    box, door = [None] * 4, threading.Barrier(4, timeout=20)

    def gather(card, mine):
        box[card] = mine
        door.wait()
        return list(box) if card == 0 else None

    return [four.LastStage(boards[c], four.Record(tmp_path, "stage2"), lambda mine, c=c: gather(c, mine), at_once) for c in range(4)]


def one_round(cards, spoil=None, card=None, kept=3, scores=True, seed=0):
    """spoil(tokens, kept, inputs, rows, scores) changes one card's copies in place."""
    draw = torch.Generator().manual_seed(seed)
    base = dict(
        tokens=torch.randint(1000, 9000, (1, ROWS), generator=draw), kept=torch.tensor([kept], dtype=torch.int32),
        inputs=torch.randint(1000, 9000, (ROWS,), generator=draw, dtype=torch.int32), rows=torch.randn(ROWS, WIDTH, generator=draw).half(),
        scores=torch.randn(ROWS, VOCAB, generator=draw).half(),
    )
    for c in range(4):
        mine = {k: v.clone() for k, v in base.items()}
        if c == card:
            spoil(**mine)
        if scores:
            cards[c].scores(mine["scores"])
            mine["scores"].fill_(0)  # the sampler may write into them afterwards
        cards[c].chosen([5], mine["rows"], mine["tokens"], mine["kept"], ROWS - mine["kept"], {"input_ids": mine["inputs"]}, {"seeds": torch.tensor([7])})
    together([c.settle for c in cards])
    return base


def records(path):
    return [json.loads(p.read_text()) for p in sorted(path.glob("four-alike-*.json"), key=lambda p: p.stat().st_mtime_ns)]


def nudge(tensor, *at):
    """The last bit of one 16- or 32-bit word."""
    whole = tensor.view(torch.int16) if tensor.element_size() == 2 else tensor
    whole[at] ^= 1


def test_rounds_that_are_alike_say_nothing(cards, tmp_path):
    for k in range(9):
        one_round(cards, seed=k, scores=k % 2 == 0, kept=k % 7)
    assert not list(tmp_path.iterdir()) and [c.number for c in cards] == [9] * 4 and cards[0].gathered == 5


SPOILED = {
    "token": (lambda tokens, **_: nudge(tokens, 0, 2), "token", 0, 2, True),
    "count": (lambda kept, **_: kept.fill_(2), "count", 0, 0, True),
    "guess": (lambda inputs, **_: nudge(inputs, 4), "started from", 0, 0, True),
    "hidden": (lambda rows, **_: nudge(rows, 5, 77), "hidden rows", 5, 0, False),
    "score": (lambda scores, **_: nudge(scores, 3, 2 * 96 + 41), "scores", 3, 2, False),
}


@pytest.mark.parametrize("card", range(4))
@pytest.mark.parametrize("what", SPOILED)
def test_one_word_on_one_card_is_found_and_named(cards, tmp_path, what, card):
    spoil, kind, row, place, halts = SPOILED[what]
    one_round(cards, seed=1)
    base = one_round(cards, spoil, card, seed=2)
    (said,) = records(tmp_path)
    assert (said["round"], said["slots"], said["cards"], said["halts"]) == (2, [5], [card], halts)
    assert (kind, row, place, [card]) in [(o["kind"], o["row"], o["place"], o["cards"]) for o in said["odds"]]
    assert set(said["kinds"]) == ({kind, "token"} if what == "count" else {kind})  # with another count another token is the last
    assert (tmp_path / "HALT").exists() == halts
    if what in ("hidden", "score"):
        (shape,) = said["shapes"]
        assert (shape["card"], shape["row"], shape["words"], shape["lines"], shape["zero"]) == (card, row, 1, 1, 0)
        assert shape["first"] == (77 if what == "hidden" else 41) and shape.get("sent by card") == (2 if what == "score" else None)
    text = next(tmp_path.glob("four-alike-*.json")).read_text()
    assert not [t for t in (*base["tokens"][0].tolist(), *base["inputs"].tolist()) if str(t) in text]  # which token it was is nobody's business


def test_an_old_copy_is_called_old(cards, tmp_path):
    """The kind of fault a late arrival makes: 128-byte lines of the round before."""
    before = one_round(cards, seed=1)["scores"]

    def late(scores, **_):
        scores[4, 96 + 32 : 96 + 96] = before[4, 96 + 32 : 96 + 96]

    one_round(cards, late, 1, seed=2)
    (shape,) = records(tmp_path)[0]["shapes"]
    assert (shape["card"], shape["row"], shape["sent by card"], shape["of"]) == (1, 4, 1, 96)
    assert shape["words"] == shape["as_the_round_before"] > 60 and (shape["first"], shape["last"]) == (32, 95)


def test_what_lies_behind_the_kept_tokens_is_nobodys(cards, tmp_path):
    one_round(cards, lambda tokens, **_: nudge(tokens, 0, 3), 2, kept=3)
    assert not list(tmp_path.iterdir())


def test_a_prompt_that_goes_on_is_not_judged_by_what_it_leaves_out(cards, tmp_path):
    one_round(cards, lambda rows, scores, **_: (nudge(rows, 0, 0), nudge(scores, 0, 0)), 2, kept=0)
    assert not list(tmp_path.iterdir())


def test_harmless_differences_do_not_fill_the_disk(cards, tmp_path, monkeypatch):
    monkeypatch.setattr(four, "RECORDS", 3)
    for k in range(6):
        one_round(cards, SPOILED["score"][0], 1, seed=k)
    assert len(records(tmp_path)) == 3 and not (tmp_path / "HALT").exists()
    one_round(cards, SPOILED["token"][0], 1, seed=9)
    assert len(records(tmp_path)) == 4 and (tmp_path / "HALT").exists()


def test_two_against_two_names_both_groups():
    said = np.array([[1, 5], [1, 6], [1, 5], [1, 6]])
    (odd,) = four.unlike(said, [four.Part("token", 1, 2)])
    assert odd.groups == (0, 1, 0, 1) and odd.cards == (1, 3)


def test_every_single_bit_changes_the_sum():
    rows = torch.randn(1, 64, generator=torch.Generator().manual_seed(3)).half()
    right = int(four.row_sums(rows))
    for word in range(64):
        for bit in range(16):
            other = rows.clone()
            other.view(torch.int16)[0, word] ^= torch.tensor(-(2**15) if bit == 15 else 2**bit, dtype=torch.int16)
            assert int(four.row_sums(other)) != right


# -- through the runner ----------------------------------------------------------------
@pytest.mark.parametrize("one_choice", ["0", "1"])
def test_through_the_runners_own_sample(cards, tmp_path, monkeypatch, one_choice):
    """Card 1's gathered copy names another token at the third place. Alone it chooses that one and the server ends; with ONE_CHOICE the
    four choose together, the token is the same, and the spoiled copy is still seen."""
    monkeypatch.setattr(coupled_draw, "ENABLED", True)
    monkeypatch.setenv("VLLM_V41_ACCEPT_SHARD", "1")
    monkeypatch.setenv("VLLM_V41_ONE_CHOICE", one_choice)
    copies = [choice.scores() for _ in range(4)]
    copies[1][2, 27] = 9.0
    given = []
    for card in range(4):
        monkeypatch.setattr(four, "_last_stage", cards[card])
        given.append(choice.hand_on(card, copies, 5, []))
    together([c.settle for c in cards])
    (said,) = records(tmp_path)
    assert said["cards"] == [1] and said["scores gathered"] and {"scores"} <= set(said["kinds"])
    assert ("scores", 2, 3) in [(o["kind"], o["row"], o["place"]) for o in said["odds"]]
    assert ("token" in said["kinds"]) == (len(set(given)) > 1) == (one_choice == "0") == (tmp_path / "HALT").exists()
    assert "count" not in said["kinds"] and "started from" not in said["kinds"]


def test_off_nothing_is_there(monkeypatch):
    monkeypatch.delenv("VLLM_V41_FOUR_ALIKE", raising=False)
    assert four.folder() is None and four.for_worker(None, None, waits_for_output=True) is None and four.last_stage() is None
    logits = torch.ones(2)
    assert four.see_scores(logits) is logits


@pytest.mark.parametrize("name", ["records", "/nowhere/at/all"])
def test_a_folder_that_is_not_one_is_refused(monkeypatch, name):
    monkeypatch.setenv("VLLM_V41_FOUR_ALIKE", name)
    with pytest.raises(ValueError, match="FOUR_ALIKE"):
        four.folder()


# -- the board -------------------------------------------------------------------------
def test_four_processes_meet(tmp_path):
    """Real processes over the real shared memory, in step for 2,000 rounds, one of them slow now and then."""
    pipes = [os.pipe() for _ in range(4)]
    children = []
    for card in range(4):
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                def tell(mine):
                    if card == 0:
                        for k in (1, 2, 3):
                            os.write(pipes[k][1], json.dumps(mine).encode())
                        return mine
                    return json.loads(os.read(pipes[card][0], 100))

                board = four.Board.shared(card, tell)
                for number in range(1, 2001):
                    if number % 500 == 0 and card == number // 500 % 4:
                        time.sleep(0.02)
                    mine = np.arange(number % 7 + 1) * number + (card == 2 and number == 1500)
                    said = board.meet(number, mine)
                    others = np.tile(np.arange(number % 7 + 1) * number, (4, 1))
                    others[2] += number == 1500
                    assert (said == others).all()
                if card == 0:
                    time.sleep(0.2)  # the memory is its own; the others have it open already
                code = 0
            finally:
                os._exit(code)
        children.append(pid)
    assert [os.waitpid(pid, 0)[1] for pid in children] == [0] * 4


def test_a_card_that_does_not_come_is_said(boards, monkeypatch):
    monkeypatch.setattr(four, "WAIT_SECONDS", 0.2)
    with pytest.raises(RuntimeError, match=r"not every card came to round 1: \[1, 1, 1, 0\]"):
        together([lambda b=b: b.meet(1, np.zeros(3, dtype=np.int64)) if b.card < 3 else None for b in boards])


def test_cards_in_different_steps_are_a_fault(boards):
    with pytest.raises(RuntimeError, match="different steps"):
        together([lambda b=b: b.meet(1, np.zeros(3 + (b.card == 2), dtype=np.int64)) for b in boards])


# -- an earlier stage ------------------------------------------------------------------
class Handler(PPHandler):
    """The real ring and its use of a result; launches, streams and groups are played."""

    def __init__(self, card, block, watch, late):
        self.max_sample_len, self.max_draft_len, self.packet_width = 6, 5, 11
        self.queue, self.req_idx_gen_np, self.device = four.deque([None] * 3), np.zeros(8, np.int32), torch.device("cpu")
        self.main_stream = SimpleNamespace(wait_event=lambda event: None)
        self.back = BackTake.__new__(BackTake)
        self.back.block, self.back.turns = SimpleNamespace(view=block), SimpleNamespace(number=0)
        self.card, self.late, self.spoil = card, late, None
        self.watch_results(watch)

    def send(self, words):
        """A step's end on this board: the partner has written `words` for the next turn."""
        turn = self.back.turns.number + 1 + sum(s is not None and s.take is not None for s in self.queue)
        self.back.block.view[(_PAGE + turn % SLOTS * BACK_BYTES) // 4 :][:24] = words
        packet, counts = torch.empty(1, 11, dtype=torch.int64), torch.empty(2, 1, dtype=torch.int32)

        def take():
            self.back.turns.number += 1
            got = self.back.left(self.back.turns.number)[:24].copy()
            if self.spoil is not None:
                got[self.spoil] ^= 1
            packet.view(-1).view(torch.int32).copy_(torch.from_numpy(got[:22]))
            counts.view(-1).copy_(torch.from_numpy(got[22:]))

        if not self.late:
            take()
        self.queue[-1] = PendingRecv(
            event=None if self.late else object(), sampled_tokens=packet[:, :6], draft_tokens=packet[:, 6:], num_sampled=counts[0], num_rejected=counts[1],
            idx_mapping=torch.tensor([4]), idx_mapping_np=np.array([4]), need_sampled_mask=np.array([True]), gen_at_receive_np=np.array([0]),
            take=take if self.late else None, turn=0 if self.late else self.back.turns.number,
        )


def board_of_an_earlier_stage(boards, tmp_path, late):
    blocks = [torch.zeros((_PAGE + SLOTS * BACK_BYTES) // 4, dtype=torch.int32) for _ in range(4)]
    return [Handler(c, blocks[c], four.EarlierStage(boards[c], four.Record(tmp_path, "stage0"), at_once), late) for c in range(4)]


def result(seed, kept=3):
    words = torch.randint(100000, 900000, (24,), generator=torch.Generator().manual_seed(seed), dtype=torch.int32)
    words[1:22:2] = 0  # the upper halves of eleven tokens
    words[22], words[23] = kept, 6 - kept
    return words


@pytest.mark.parametrize("late", [True, False], ids=["two workers a card", "alone on its card"])
@pytest.mark.parametrize("place", [None, 4, 14, 22])
@pytest.mark.parametrize("fault", ["handed on", "taken"])
def test_a_result_that_differs_on_its_way_back(boards, tmp_path, late, place, fault):
    handlers = board_of_an_earlier_stage(boards, tmp_path, late)
    for k in range(20):
        for h in handlers:
            words = result(k)
            h.spoil = None
            if h.card == 1 and place is not None and k == 11:
                if fault == "taken":
                    h.spoil = place
                else:
                    words[place] ^= 1
            if h.card == 3:
                words[2 * 5] ^= 1  # behind the kept tokens
            h.send(words)
        together([h.get_prev_sampled_outputs for h in handlers])
    together([h.results_watch.settle for h in handlers])
    if place is None:
        assert not list(tmp_path.iterdir())
        return
    said = records(tmp_path)
    assert said and (tmp_path / "HALT").exists()
    assert said[0]["cards"] == [1] and said[0]["kinds"] == [fault] and said[0]["slots"] == [4]
    assert place in [o["place"] for o in said[0]["odds"]]


# -- the engine ends cleanly -----------------------------------------------------------
class Stages:
    """Three stages: a step's answer is there when the engine waits for it. Notes which chat has tokens in which call."""

    def __init__(self):
        self.calls, self.at_answer = [], None

    def execute_model(self, out, non_block):
        self.calls.append(dict(out.num_scheduled_tokens))
        done = Future()
        if not out.total_num_scheduled_tokens:
            done.set_result(ModelRunnerOutput(req_ids=[], req_id_to_index={}))
        return done

    def sample_tokens(self, grammar, non_block):
        ids, call = list(self.calls[-1]), len(self.calls)
        stages = self

        class Answer(Future):
            def result(self, timeout=None):
                if stages.at_answer is not None:
                    stages.at_answer(call, ids)
                return ModelRunnerOutput(req_ids=ids, req_id_to_index={r: k for k, r in enumerate(ids)}, sampled_token_ids=[[7]] * len(ids), logprobs=None, prompt_logprobs_dict={}, pooler_output=[])

        return Answer()


def engine(tmp_path, monkeypatch, halt=True):
    one = create_scheduler(max_num_seqs=8)
    config = one.vllm_config
    config.parallel_config.pipeline_parallel_size = 3  # there are no three cards here to ask for
    scheduler = Scheduler(vllm_config=config, kv_cache_config=one.kv_cache_config, block_size=16, log_stats=False, structured_output_manager=one.structured_output_manager)
    core = EngineCoreProc.__new__(EngineCoreProc)
    core.scheduler, core.model_executor = scheduler, Stages()
    core.vllm_config, core._sm70_async_cpu_trace_step = core.scheduler.vllm_config, 0
    core.batch_queue, core.batch_queue_size, core.step_fn = four.deque(maxlen=3), 3, core.step_with_batch_queue
    core.is_ec_consumer, core.is_pooling_model, core.use_spec_decode, core.async_scheduling = True, False, False, False
    core.input_queue, core.output_queue, core.aborts_queue = queue.Queue(), queue.Queue(), queue.Queue()
    core.shutdown_state, core.engines_running = EngineShutdownState.RUNNING, False
    if halt:
        core._v41_halt = four.HaltWatch(tmp_path)
    return core


def answers(core):
    out = []
    while not core.output_queue.empty():
        out += core.output_queue.get()[1].outputs
    return out


def test_the_engine_ends_every_chat_before_the_next_round(tmp_path, monkeypatch):
    core = engine(tmp_path, monkeypatch)
    chats = create_requests(4, num_tokens=16, max_tokens=50, ignore_eos=True)
    for chat in chats[:3]:
        core.scheduler.add_request(chat)
    stages, bad = core.model_executor, []

    def spoiled(call, ids):
        if call > 12 and not bad:
            bad.append((len(stages.calls), ids))
            four.halt(tmp_path, "stage2 round 9: token")

    stages.at_answer = spoiled
    for _ in range(400):
        if not core.has_work():
            break
        core._process_engine_step()
    assert bad and not core.has_work() and not core.batch_queue
    known, _ = bad[0]
    assert not any(stages.calls[known:])  # from then on no call carries a token of any chat
    ends = [o for o in answers(core) if o.finish_reason is not None]
    assert sorted(o.request_id for o in ends) == sorted(c.request_id for c in chats[:3])
    assert {o.finish_reason for o in ends} == {FinishReason.ERROR}
    core._handle_client_request(EngineCoreRequestType.ADD, (chats[3], 0))  # a new one is refused, the engine stays up
    (refused,) = answers(core)
    assert (refused.request_id, refused.finish_reason) == (chats[3].request_id, FinishReason.ERROR) and not core.has_work() and core.is_running()


def test_the_engine_without_a_halt_goes_on(tmp_path, monkeypatch):
    for halt in (False, True):
        core = engine(tmp_path, monkeypatch, halt)
        for chat in create_requests(3, num_tokens=16, max_tokens=5, ignore_eos=True):
            core.scheduler.add_request(chat)
        for _ in range(400):
            if not core.has_work():
                break
            core._process_engine_step()
        ends = [o.finish_reason for o in answers(core) if o.finish_reason is not None]
        assert ends == [FinishReason.LENGTH] * 3


def test_a_halt_of_an_earlier_launch_is_not_overlooked(tmp_path):
    four.halt(tmp_path, "old")
    with pytest.raises(RuntimeError, match="earlier launch"):
        four.HaltWatch(tmp_path)
