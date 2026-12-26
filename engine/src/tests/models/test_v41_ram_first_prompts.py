# SPDX-License-Identifier: Apache-2.0
"""The end of the start (experts/v41ram/shared.grow, first_prompts.py), without a card: what a prompt makes once and keeps lies outside the
pool, and the card holds it before the pool takes the rest.

The runner here is a stand-in; everything between it and the memory is the server's: steps as SchedulerOutput, Asking, Lease, Stock, the
chats' pages. Its programs behave as a server's did: a work space of 32 MiB is made at the first step of more than
128 rows and stays. Two more come at other kinds of steps, and each kind loads programs, which torch does not see.
"""

import functools
import os
import random
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.models.test_v41_ram_stock import BUFFERS, COUNT, LONGEST, SOURCES, Board, Card, Moves, memory, room_of
from vllm.model_executor.layers.fused_moe.experts.v41ram import first_prompts, lent, shared
from vllm.model_executor.layers.fused_moe.experts.v41ram.ask import Asking
from vllm.model_executor.layers.fused_moe.experts.v41ram.config import MORE_MIB
from vllm.model_executor.layers.fused_moe.experts.v41ram.lease import Lease
from vllm.model_executor.layers.fused_moe.experts.v41ram.stock import PIECE, RECORD, Stock
from vllm.models.deepseek_v41 import kv_pages
from vllm.models.deepseek_v41.kv_pages import SlotPages
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker.gpu import warmup

MIB = 1 << 20
MOST = 4_092  # tokens of one step
LIMIT, SPARE = 1_500, 32  # MiB
OTHERS = 90 * MIB + 77  # what the card holds beside the pool, the chats and torch


class Torch:
    """PyTorch's memory on the card, and the desk that lends it the pool's last places (lent.Lent)."""

    def __init__(self, board: Board) -> None:
        self.board, self.kept, self.lent, self.live, self.idle, self.selection = board, 0, None, 0, 0, 0
        self.most, self.sizes = 0, set()  # the bytes of a step's tensors, and of every room so far

    def begin(self, base: int, size: int) -> None:
        assert self.lent is None
        self.lent, self.most = (base, size), 0
        self.sizes.add(size)

    def end(self) -> int:
        if self.live + self.selection:
            raise RuntimeError(f"a prompt is through, but {self.live + self.selection} bytes live on")
        self.lent = None
        return self.most

    def keep(self, size: int) -> None:
        """A tensor that nobody frees."""
        if self.lent is not None:
            self.live += size
        else:
            self.kept += size

    def select(self, rows: int) -> None:
        """What the last index chose for each row, 512 numbers of 4 bytes: the model holds it until its next forward, or until it is told to let go.
        Up to 1 MiB it lies in torch's small pages and in nobody's way."""
        self.selection = size if self.lent is not None and (size := rows * 2_048) > MIB else 0

    def forget(self) -> None:
        self.selection = 0

    def pass_by(self, size: int) -> None:
        """A step's tensors, freed at its end: torch holds on to the memory it once had from the driver. What does not fit into the room comes from there."""
        if self.lent is not None:
            self.most = max(self.most, size)
            size -= self.lent[1] - lent.SIDE
        self.idle = max(self.idle, size)


class Used:
    def __init__(self, board: Board, torchs: Torch) -> None:
        self.board, self.torch, self.programs, self.holes = board, torchs, 0, 0

    def bytes(self) -> int:
        return self.board.used + OTHERS + self.torch.kept + self.torch.idle + self.programs + self.holes

    def settle(self) -> int:
        """LoadPool.settle: the pages between the weights are the card's again."""
        back, self.holes = self.holes, 0
        return back

    def let_go(self) -> None:
        self.torch.idle = 0

    def steps(self):
        return lambda: "said"

    def smallest(self, mine: int) -> int:
        return mine - 3 * MIB  # another card has less


class Runner:
    """The model runner as the start and the engine call it."""

    num_speculative_steps, is_pooling_model, is_last_pp_rank, max_model_len = 5, False, True, LONGEST

    def __init__(self, slots, card: Used, table: Card) -> None:
        self.slots, self.card, self.table = slots, card, table
        self.scheduler_config = SimpleNamespace(max_num_scheduled_tokens=MOST, max_num_batched_tokens=4_096, max_num_seqs=len(slots))
        spec = SimpleNamespace(block_size=256)
        self.kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec)], num_blocks=1_000)
        self.vllm_config = SimpleNamespace(num_lookahead_tokens=0)
        self.compilation_config = SimpleNamespace(static_forward_context={})
        self.model_config = SimpleNamespace(get_vocab_size=lambda: 129_280)
        self.model_state = SimpleNamespace()
        self.kv_connector = SimpleNamespace(set_disabled=lambda off: None)
        self.v41_multi_seq = object()
        self.made: set[str] = set()
        self.at: dict[str, int] = {}  # tokens that each request has behind it
        self.length: dict[str, int] = {}
        self.blocks: dict[str, int] = {}
        self.open = False  # a step waits for its sampling
        self.most = MOST
        self.ram: Asking | None = None

    def once(self, name: str, size: int, programs: int) -> None:
        if name not in self.made:
            self.made.add(name)
            self.card.torch.keep(size)
            self.card.programs += programs

    def execute_model(self, out: SchedulerOutput) -> None:
        assert self.ram is not None and not self.open
        self.ram.begins(out)
        for name in out.finished_req_ids:
            del self.at[name], self.length[name], self.blocks[name]
        if not out.total_num_scheduled_tokens:
            return
        (name, rows), = out.num_scheduled_tokens.items()
        slot = self.slots[out.v41_slots[name]]
        cached = out.scheduled_cached_reqs
        if out.scheduled_new_reqs:
            (new,) = out.scheduled_new_reqs
            assert new.req_id == name and not cached.req_ids and new.prefill_token_ids[0] == 0
            self.at[name], self.length[name], self.blocks[name] = 0, len(new.prefill_token_ids), len(new.block_ids[0])
            slot.start(self.length[name])
        else:
            assert cached.req_ids == [name] and cached.num_computed_tokens == [self.at[name]]
            assert (cached.num_output_tokens == [0]) == (self.at[name] < self.length[name])
            self.blocks[name] += len(cached.new_block_ids[0][0]) if cached.new_block_ids[0] else 0
        slot.ensure(self.at[name] + rows)
        assert rows <= self.most and self.at[name] + rows <= self.blocks[name] * 256
        assert rows <= 6 or self.at[name] + rows <= self.length[name]
        with self.ram.step(rows):
            self.card.torch.select(rows)
            if rows > 6:
                self.card.torch.pass_by(8 * MIB + rows * 16_384)
                self.once("prompt", 0, 2 * MIB)
            if rows > 128:
                self.once("turbomind", 32 * MIB, 3 * MIB)
            if rows > 512:
                self.once("unpacked", 20 * MIB, MIB)
            if rows > 6 and self.at[name]:
                self.once("behind", 8 * MIB, MIB)
            self.table.round()
        self.at[name] += rows
        self.open = True

    def sample_tokens(self, grammar) -> None:
        assert self.open
        self.open = False


class Prompts:
    """Of prompt.Prompts the borrowing."""

    def __init__(self, lease: Lease, table: Card) -> None:
        self.lease, self.table = lease, table

    @contextmanager
    def step(self, rows):
        loan = self.lease.borrow(rows)
        memory(self.lease.stock.pool.base + loan.places * RECORD, (BUFFERS,))[::4096] = 0xFD
        self.table.write(loan.place)
        yield
        self.lease.give_back(loan.place, loan.score)


@pytest.fixture
def make(monkeypatch):
    monkeypatch.setattr(kv_pages, "_DeviceView", memory)
    monkeypatch.setattr(shared, "tensors_of", room_of)
    monkeypatch.setattr(torch.accelerator, "synchronize", lambda: None)
    monkeypatch.setenv("VLLM_V41_CARD_LIMIT_MIB", str(LIMIT))

    boards = []

    def frame(room: bool = True, spare: int | None = SPARE, holes: bool = False, forgets: bool = True, more: int = MORE_MIB, wide: int = 0):
        board = Board(4 << 30)
        boards.append(board)
        torchs = Torch(board)
        stock = Stock(board, torchs)
        slots = [SlotPages(SOURCES, LONGEST, torch.device("cpu"), stock) for _ in range(3)]
        stock.add(90 * RECORD)
        table = Card(stock)
        lease = Lease(stock, table, Moves(table, 0), lambda rows: BUFFERS)
        used = Used(board, torchs)
        runner = Runner(slots, used, table)
        runner.most = max(MOST, wide)
        cfg = SimpleNamespace(prompt_room=room, spare_mib=spare, more_mib=more)
        done: Future[None] = Future()
        done.set_result(None)
        runner.ram = Asking(SimpleNamespace(registered=done), SimpleNamespace(check=lambda: None), Prompts(lease, table), lease, functools.partial(shared.grow, cfg, stock, lease, None, used, used.settle if holes else None, wide=wide), torchs.forget if forgets else lambda: None)
        return runner, stock, used

    yield frame
    for board in boards:  # more than a GB each
        os.ftruncate(board.file, 0)


def serve(runner: Runner, seed: int) -> int:
    """Chats come and go; the most that the card held."""
    r, most = random.Random(seed), 0
    for k in range(12):
        first_prompts.read(runner, f"chat{k}", r.choice((9, 47, 140, 297, 600, 877, 5_396, 13_000)), MOST)
        most = max(most, runner.card.bytes())
    runner.ram.begins(SchedulerOutput.make_empty())
    return most


@pytest.mark.parametrize("seed", range(2))
def test_what_a_prompt_keeps_lies_outside_the_pool(make, seed):
    runner, stock, used = make()
    before = stock.usable
    runner.ram.captured(runner)
    assert runner.made == {"prompt", "turbomind", "unpacked", "behind"} and used.torch.kept == 60 * MIB
    at_start = used.bytes()
    line = (LIMIT - SPARE) * MIB
    assert used.torch.idle == 0  # torch keeps nothing for later: the pool would be the smaller for it
    assert line - 3 * MIB - 2 * PIECE < at_start <= line - 3 * MIB  # nothing is left lying idle, and the least of the four cards decides
    assert stock.usable > before + 100 and stock.opened and stock.room is None and not runner.at
    assert serve(runner, seed) == at_start  # nobody makes anything any more
    assert stock.shares()["the pool of experts"] + stock.shares()["the chats' pages"] == used.board.used


def test_a_prompts_room_is_what_the_first_ones_took(make):
    """A step here takes 8 MiB and 16 KiB a row, on the card that takes most 3 MiB more."""
    runner, stock, used = make()
    runner.ram.captured(runner)
    lease, more = runner.ram.lease, MORE_MIB * MIB
    assert set(lease.took) == {7, 18, 100, 297, 877, 1_300, MOST}  # 7: the engine's own warm-up
    at_start = used.bytes()
    used.torch.sizes.clear()
    assert serve(runner, 0) == at_start
    for rows in (9, 600, 877, 1_300, 2_000, MOST):
        need = 11 * MIB + rows * 16_384
        assert need + more - MIB <= stock.plan(BUFFERS, lease._tensors(rows)).size <= need + more + MIB + PIECE
    assert used.torch.sizes and max(used.torch.sizes) <= 11 * MIB + MOST * 16_384 + more + MIB + PIECE
    # a room that is too small: the tensors come on top of what the card holds
    runner, stock, used = make(more=0)
    runner.ram.captured(runner)
    at_start = used.bytes()
    used.torch.sizes.clear()
    assert serve(runner, 0) > at_start
    assert min(used.torch.sizes) >= 2 * lent.SIDE  # and never less than the desk takes


def test_a_step_of_several_chunks_is_a_kind_of_its_own(make):
    """VLLM_V41_RAM_SWEEP: two chunks in one step take twice as much here, and a step of a chunk and a half lies between them."""
    runner, stock, used = make(wide=2 * MOST)
    runner.ram.captured(runner)
    lease = runner.ram.lease
    assert max(lease.took) == 2 * MOST and MOST in lease.took
    at_start, begun = used.bytes(), len(used.torch.sizes)
    for k, tokens in enumerate((2 * MOST, 6_138, 5_000)):
        first_prompts.read(runner, f"wide{k}", tokens, 2 * MOST)
    assert len(used.torch.sizes) > begun and used.bytes() == at_start
    unread, _, _ = make()  # without the switch no such step is read
    unread.ram.captured(unread)
    assert max(unread.ram.lease.took) == MOST


def test_without_a_prompts_room_too(make):
    runner, stock, used = make(room=False)
    runner.ram.captured(runner)
    at_start = used.bytes()
    assert at_start <= (LIMIT - SPARE) * MIB and used.torch.idle >= MOST * 16_384  # torch keeps a long step's memory, so it is counted
    assert serve(runner, 0) == at_start


def test_the_holes_between_the_weights_become_places(make):
    (without, whole, used), (runner, stock, freed) = make(), make(holes=True)
    used.holes = freed.holes = 230 * MIB
    without.ram.captured(without)
    runner.ram.captured(runner)
    assert abs(freed.bytes() - used.bytes()) <= PIECE  # the card holds the same, up to one piece
    assert abs((stock.usable - whole.usable) * RECORD - 230 * MIB) <= RECORD + PIECE
    assert sum(stock.shares().values()) == freed.board.used - 230 * MIB  # torch still counts them, so the account takes them off
    assert serve(runner, 0) == freed.bytes()


def test_without_the_switches_no_prompt_is_read(make, monkeypatch):
    monkeypatch.setattr(shared, "read_all", lambda *_, **__: pytest.fail("a first prompt"))
    runner, stock, used = make(room=False, spare=None)
    held = used.bytes()
    runner.ram.captured(runner)
    assert used.bytes() == held and stock.opened


def test_broken_starts_are_noticed(make, monkeypatch):
    whole = shared.read_all
    # the pool takes the rest and no prompt was ever read
    monkeypatch.setattr(shared, "read_all", lambda *_, **__: None)
    runner, _, _ = make()
    with pytest.raises(RuntimeError, match="no first prompt"):
        runner.ram.captured(runner)
    with monkeypatch.context() as as_then:
        as_then.setattr(shared, "as_measured", lambda took, more: room_of)
        runner, _, _ = make()
        runner.ram.captured(runner)
    with pytest.raises(RuntimeError, match="live on"):
        serve(runner, 0)
    # the same with torch's own memory: over the line instead
    runner, _, used = make(room=False)
    runner.ram.captured(runner)
    assert serve(runner, 0) > LIMIT * MIB
    # the first prompts lie in the pool at once: the start ends
    monkeypatch.setattr(shared, "read_all", lambda runner, memory, used, left=None, wide=0: whole(runner, memory, used) if memory == "lent" else None)
    runner, _, _ = make()
    with pytest.raises(RuntimeError, match="live on"):
        runner.ram.captured(runner)
    # seen in a server: the model keeps the last selection until its next forward
    monkeypatch.setattr(shared, "read_all", whole)
    runner, _, _ = make(forgets=False)
    with pytest.raises(RuntimeError, match=f"{877 * 2_048} bytes live on"):  # 1,796,096, as there
        runner.ram.captured(runner)
    # only the kinds that the start knew before
    monkeypatch.setattr(shared, "read_all", lambda runner, memory, used, left=None, wide=0: warmup.warmup_kernels(runner, runner.execute_model, runner.sample_tokens))
    monkeypatch.setattr(shared, "as_measured", lambda took, more: room_of)
    runner, _, _ = make()
    runner.ram.captured(runner)
    with pytest.raises(RuntimeError, match="live on"):
        serve(runner, 0)


def test_a_first_prompt_takes_the_steps_of_the_scheduler():
    """Rows and blocks by hand: 5,392 tokens in steps of 4,092, blocks of 256."""
    seen = []

    class Quiet:
        num_speculative_steps, max_model_len, v41_multi_seq, model_state = 5, LONGEST, object(), SimpleNamespace()
        kv_cache_config = SimpleNamespace(kv_cache_groups=[SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=256))])
        vllm_config = SimpleNamespace(num_lookahead_tokens=0)

        def execute_model(self, out):
            seen.append(out)

        def sample_tokens(self, grammar):
            seen.append("sampled")

    first_prompts.read(Quiet(), "p", first_prompts.kinds(MOST)[-1], MOST)
    one, _, two, _, turn, _, gone = seen
    assert [s == "sampled" for s in seen] == [False, True] * 3 + [False]
    assert [o.num_scheduled_tokens for o in (one, two, turn, gone)] == [{"p": 4_092}, {"p": 1_300}, {"p": 6}, {}]
    assert len(one.scheduled_new_reqs[0].prefill_token_ids) == 5_392 and one.scheduled_new_reqs[0].num_computed_tokens == 0
    assert [len(one.scheduled_new_reqs[0].block_ids[0]), len(two.scheduled_cached_reqs.new_block_ids[0][0])] == [16, 6]
    assert two.scheduled_cached_reqs.num_computed_tokens == [4_092] and two.scheduled_cached_reqs.num_output_tokens == [0]
    assert turn.scheduled_cached_reqs.num_computed_tokens == [5_392] and turn.scheduled_spec_decode_tokens == {"p": [0] * 5}
    assert gone.finished_req_ids == {"p"} and np.array_equal(sorted(one.scheduled_new_reqs[0].block_ids[0]), np.arange(1, 17))
    assert COUNT == 7_296
