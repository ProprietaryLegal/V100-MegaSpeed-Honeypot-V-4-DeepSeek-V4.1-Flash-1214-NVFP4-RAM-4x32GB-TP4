# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_BOARD without cards: four threads play the four cards. The class under test is the real one;
the library under it is played by plain copies, with the refusals v41board.cu has. On cards the kernel itself
was compared with NCCL."""

import ctypes as ct
import threading
from collections.abc import Callable
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.kernels import v41_board as vb

pytestmark = pytest.mark.cpu_test
CARDS = 4
# What NCCL 2.27.5 did on a board of four V100-SXM2: where another order begins, and the order: 12.3.0 is ((1 + 2) + 3) + 0.
SEEN = {
    4097: "0:12.3.0 1032:23.0.1 2064:03.1.2 3096:01.2.3",
    16001: "0:12.3.0 4008:23.0.1 8016:03.1.2 12024:01.2.3",
    24001: "0:12.3.0 3072:23.0.1 6144:03.1.2 9216:01.2.3 12288:13.2.0 15224:23.0.1 18160:02.1.3 21096:01.3.2",
    32003: "0:12.3.0 2816:23.0.1 5632:03.1.2 8448:01.2.3 11264:13.2.0 14080:23.0.1 16896:02.1.3 19712:01.3.2 22528:23.1.0 24904:13.0.2 27280:01.2.3 29656:02.3.1",
    48001: "0:12.3.0 2560:23.0.1 5120:03.1.2 7680:01.2.3 10240:13.2.0 12800:23.0.1 15360:02.1.3 17920:01.3.2 20480:23.1.0 23040:13.0.2 25600:01.2.3 28160:02.3.1 30720:12.3.0 33280:13.0.2 35840:03.2.1 38400:02.1.3 40960:13.2.0 42728:12.0.3 44496:02.3.1 46264:03.1.2",
    49153: "0:12.3.0 2304:23.0.1 4608:03.1.2 6912:01.2.3 9216:13.2.0 11520:23.0.1 13824:02.1.3 16128:01.3.2 18432:23.1.0 20736:13.0.2 23040:01.2.3 25344:02.3.1 27648:12.3.0 29952:13.0.2 32256:03.2.1 34560:02.1.3 36864:13.2.0 39168:12.0.3 41472:02.3.1 43776:03.1.2 46080:23.1.0 46856:12.0.3 47632:01.3.2 48408:03.2.1",
}


class Library:
    """v41board.cu's four calls. A call waits for the other cards' and refuses what the kernel refuses."""

    def __init__(self) -> None:
        self.wall = threading.Barrier(CARDS, timeout=20)
        self.said: list = [None] * CARDS
        self.calls: list[str] = []

    def together(self, card: int, name: str, what: tuple) -> list[tuple]:
        self.said[card] = (name, what)
        self.wall.wait()
        all_ = list(self.said)
        self.wall.wait()
        assert len({n for n, _ in all_}) == 1, "the cards make different calls"
        if card == 0:
            self.calls.append(name)
        return [w for _, w in all_]

    def gather(self, card: int, own: int, out: int, size: int, *_: object) -> int:
        for k, (theirs, _, n) in enumerate(self.together(card, "gather", (own, out, size))):
            assert n == size
            ct.memmove(out + k * size, theirs, size)
        self.wall.wait()
        return 0

    def trade(self, card: int, src: ct.Array, send: ct.Array, dst: ct.Array, take: ct.Array, most: int, *_: object) -> int:
        everyone = self.together(card, "trade", (list(src), list(send), most))
        assert {m for _, _, m in everyone} == {most}, "the cards do not agree on the number of pieces"
        assert max(max(s) for _, s, _ in everyone) == most
        for k, (theirs, sizes, _) in enumerate(everyone):
            assert sizes[card] == take[k]
            if take[k]:
                ct.memmove(dst[k], theirs[card], take[k])
        self.wall.wait()
        return 0

    def scatter(self, card: int, x: int, own: int, size: int, part: int, numbers: int, channel: int, channels: int, orders: ct.Array, *_: object) -> int:
        if x % 16 or own % 16 or part % 8 or size % 8 or not 3 * part < size <= 4 * part or not 0 < numbers <= size:
            return 1
        everyone = self.together(card, "scatter", (x,))
        count = (size - 3 * part) if card == 3 else part
        a, b, c, d = (torch.frombuffer((ct.c_char * (2 * count)).from_address(p + 2 * card * part), dtype=torch.float16).clone() for p, in everyone)
        cards, total = torch.stack((a, b, c, d)), torch.empty(count, dtype=torch.float16)
        for i in range(count):
            at = min(card * part + i, numbers - 1)
            c = min(at // channel, channels - 1)
            left = numbers - c * channel
            piece = 4 * c + (at - c * channel) // (-(-(left if c == channels - 1 else min(channel, left)) // 32) * 8)
            third, fourth = orders[piece] & 3, orders[piece] >> 2
            p, q = (k for k in range(4) if k not in (third, fourth))
            total[i] = ((cards[p, i] + cards[q, i]) + cards[third, i]) + cards[fourth, i]
        self.wall.wait()  # own may be x's own part, and others read x's other parts only
        ct.memmove(own, total.numpy().ctypes.data, 2 * count)
        self.wall.wait()
        return 0

    def collect(self, card: int, own: int, everything: int, size: int, part: int, *_: object) -> int:
        if not 3 * part < size <= 4 * part:
            return 1
        for k, (theirs,) in enumerate(self.together(card, "collect", (own,))):
            if theirs != everything + k * part:
                ct.memmove(everything + k * part, theirs, min(part, size - k * part))
        self.wall.wait()
        return 0


def play(monkeypatch: pytest.MonkeyPatch, do: Callable[[vb.Board, int], object]) -> tuple[list, Library]:
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=0))
    library, came, wrong = Library(), [None] * CARDS, []

    def run(card: int) -> None:
        board = object.__new__(vb.Board)
        board.rank, board.device, board.nccl, board._made, board._parts, board._most, board.compared = card, torch.device("cpu"), None, card, None, 0, 0
        board.status, board._orders = torch.zeros(1, dtype=torch.int32), (ct.c_uint8 * 48)(*vb.ORDERS)
        board._late = ct.c_int32.from_address(board.status.data_ptr())
        for name in ("gather", "trade", "scatter", "collect"):
            setattr(board, f"_{name}", getattr(library, name))
        try:
            came[card] = do(board, card)
        except BaseException as e:  # noqa: BLE001 - handed to the test below
            wrong.append(e)
            library.wall.abort()

    threads = [threading.Thread(target=run, args=(c,)) for c in range(CARDS)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for e in wrong:
        if not isinstance(e, threading.BrokenBarrierError):
            raise e
    assert not wrong
    return came, library


def numbers(seed: int, *shape: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) * torch.exp2(torch.randint(-12, 9, shape, generator=g).float())).half()


def pieces(count: int) -> list[tuple[int, int, int]]:
    """The rule spelled out: where each piece begins and ends, and its number."""
    (channel, channels), out = vb.nccl_channels(count), []
    for c in range(channels):
        begin = c * channel
        end = count if c == channels - 1 else min(begin + channel, count)
        size = -(-(end - begin) // 32) * 8
        out += [(begin + k * size, min(begin + k * size + size, end), 4 * c + k) for k in range(4) if begin + k * size < end]
    return out


@pytest.mark.parametrize("count", SEEN)
def test_the_rule_says_what_nccl_did(count: int) -> None:
    found: list[tuple[int, int]] = []
    for begin, _, piece in pieces(count):
        if not found or found[-1][1] != vb.ORDERS[piece]:
            found.append((begin, vb.ORDERS[piece]))
    seen = [run.split(":") for run in SEEN[count].split()]
    assert found == [(int(at), int(order[3]) | int(order[5]) << 2) for at, order in seen]


@pytest.mark.parametrize("rows", [820, 893, 2292, 4092, 4096])
def test_a_large_sum_is_cut_as_kern_1223_found_it(rows: int) -> None:
    assert vb.nccl_channels(rows * 5120) == (-(-rows * 5120 // 49152) * 4096, 12)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.int32, torch.uint8])
def test_gather(monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype) -> None:
    full = (numbers(1, 4, 7, 5).clamp(-100, 100) * 1).to(dtype)

    def do(board: vb.Board, card: int) -> torch.Tensor:
        out = torch.empty_like(full)
        board.all_gather(out, full[card].clone())
        inplace = torch.zeros_like(full)
        inplace[card] = full[card]
        board.all_gather(inplace, inplace[card])
        assert torch.equal(out, inplace)
        return out

    came, _ = play(monkeypatch, do)
    assert all(torch.equal(x, full) for x in came)


@pytest.mark.parametrize("tokens", [257, 258, 511, 893, 1023, 1024, 4092])
def test_trade_agrees_on_its_pieces_for_uneven_rows(monkeypatch: pytest.MonkeyPatch, tokens: int) -> None:
    width, columns = (tokens + 3) // 4, 6
    full = numbers(tokens, 4, tokens, columns)
    cut = [slice(k * width, min(k * width + width, tokens)) for k in range(4)]

    def do(board: vb.Board, card: int) -> torch.Tensor:  # as _PrefillRows.trade
        parts = full.new_empty((4, cut[card].stop - cut[card].start, columns))
        board.group_start()
        for peer in range(4):
            if peer != card:
                board.send(full[card][cut[peer]], peer)
                board.recv(parts[peer], peer)
        board.group_end()
        parts[card].copy_(full[card][cut[card]])
        return parts

    came, library = play(monkeypatch, do)
    assert library.calls == ["trade"]
    for card in range(4):
        assert torch.equal(came[card], full[:, cut[card]])


@pytest.fixture
def cut(monkeypatch: pytest.MonkeyPatch) -> Callable[[vb.Board, int], None]:
    """VLLM_V41_LAST_ROWS' own trade over the board: every thread is told which card it is."""
    from vllm import distributed
    from vllm.models.deepseek_v41 import model

    who = threading.local()
    monkeypatch.setenv("VLLM_V41_BOARD", "1")
    monkeypatch.setattr(model, "get_tensor_model_parallel_rank", lambda: who.card)
    monkeypatch.setattr(distributed, "get_tp_group", lambda: SimpleNamespace(device_communicator=SimpleNamespace(pynccl_comm=who.board)))

    def gather(local: torch.Tensor, dim: int) -> torch.Tensor:  # the group's own, over the same board
        every = local.new_empty((4, *local.shape))
        who.board.all_gather(every, local)
        return every.flatten(0, 1)

    monkeypatch.setattr(model, "tensor_model_parallel_all_gather", gather)

    def is_card(board: vb.Board, card: int) -> None:
        who.board, who.card = board, card

    return is_card


def cuts() -> list[tuple[int, int]]:
    """Every (rows, rows kept) from layer to layer, for the ends of prompts of any length and for turns."""
    from vllm.models.deepseek_v41.last_rows import Cone, Replay, plan

    found = set()
    for rule in (Cone(), Replay(128), Replay(512)):
        for rows in (820, 893, 1024, 2047, 3001, 4090, 4091, 4092):
            for behind in (0, 1, 60, 100, 700, 816, 2000, 2541):
                made = plan(rule, 0, rows, rows + behind, 0)
                if made is not None:
                    given = (rows, *made.given)
                    found |= {(n, k) for n, k in zip(given, given[1:]) if 0 < k < n}
    return sorted(found)


def carry(model: object, rows: int, keep: int, split: bool, full: torch.Tensor, card: int) -> bool:
    first, last = model.last_rows.wanted(rows, keep, card, split)
    chunk = model._PrefillRows.split(rows)
    to = torch.full((last - first, *full.shape[1:]), 7.0, dtype=full.dtype)
    chunk._carry(full[chunk.part].clone(), to, keep, split)
    return torch.equal(to, full[first:last])


def test_the_rows_kept_at_a_cut(monkeypatch: pytest.MonkeyPatch, cut: Callable[[vb.Board, int], None]) -> None:
    from vllm.models.deepseek_v41 import model

    every, uneven = cuts(), 0
    assert len(every) > 60 and (4092, 2560) in every and (893, 768) in every
    full = numbers(9, 4092, 3).float()
    for split in (True, False):
        for rows, keep in every:
            sent = [[model.last_rows.common(model.last_rows.held(rows, a), model.last_rows.wanted(rows, keep, b, split)) for b in range(4) if b != a] for a in range(4)]
            uneven += any(part is None for card in sent for part in card)

        def do(board: vb.Board, card: int) -> bool:
            cut(board, card)
            model._connect_cards()
            return all(carry(model, rows, keep, split, full[:rows], card) for rows, keep in every)

        came, library = play(monkeypatch, do)
        assert came == [True] * 4
        passes = [-(-min(keep, (rows + 3) // 4) // model.last_rows.PASS) for rows, keep in every]  # a gather for 64 rows of a card
        assert library.calls == ["trade"] * (1 + len(every)) if split else library.calls == ["trade"] + ["gather"] * sum(passes)
    assert uneven > 20  # what NCCL takes and a trade with a part for everyone does not


def test_cards_that_count_only_their_own_parts_are_caught(monkeypatch: pytest.MonkeyPatch, cut: Callable[[vb.Board, int], None]) -> None:
    from vllm.models.deepseek_v41 import model

    def own(rows: int, keep: int, split: bool) -> int:
        card, r = model.get_tensor_model_parallel_rank(), model.last_rows
        pairs = [(r.held(rows, card), r.wanted(rows, keep, b, split)) for b in range(4) if b != card]
        pairs += [(r.held(rows, a), r.wanted(rows, keep, card, split)) for a in range(4) if a != card]
        return max(p[1] - p[0] for p in (r.common(*pair) or (0, 0) for pair in pairs))

    monkeypatch.setattr(model.last_rows, "most", own)
    full = numbers(9, 4092, 3).float()

    def do(board: vb.Board, card: int) -> bool:
        cut(board, card)
        return all(carry(model, rows, keep, True, full[:rows], card) for rows, keep in cuts())

    with pytest.raises((AssertionError, RuntimeError), match="do not agree|part for every other card"):
        play(monkeypatch, do)


# 32 index heads are 32 numbers a key; the odd sizes are a turn's last rows
@pytest.mark.parametrize("count, shift", [(1, 0), (3, 5), (97, 0), (128, 0), (4097, 0), (24_001, 1), (50_000, 8), (49_153, 0)])
@pytest.mark.parametrize("place", [False, True])
def test_sum_in_nccls_order(monkeypatch: pytest.MonkeyPatch, count: int, shift: int, place: bool) -> None:
    parts = numbers(count, 4, count)
    want = torch.empty(count, dtype=torch.float16)
    for begin, end, piece in pieces(count):
        at, third, fourth = slice(begin, end), vb.ORDERS[piece] & 3, vb.ORDERS[piece] >> 2
        p, q = (c for c in range(4) if c not in (third, fourth))
        want[at] = ((parts[p][at] + parts[q][at]) + parts[third][at]) + parts[fourth][at]

    def do(board: vb.Board, card: int) -> torch.Tensor:
        hold = torch.full((count + 16,), 5.0, dtype=torch.float16)
        x = hold[shift : shift + count]
        x.copy_(parts[card])
        out = board.all_reduce(x, x if place else None).clone()
        assert place or torch.equal(x, parts[card])
        assert bool((hold[:shift] == 5).all()) and bool((hold[shift + count :] == 5).all())
        return out

    came, library = play(monkeypatch, do)
    assert library.calls == ["scatter", "collect"]
    assert all(torch.equal(x, want) for x in came)


@pytest.mark.parametrize("rows", [820, 893])
def test_a_card_gets_its_rows_of_a_sum_and_all_rows_of_a_gather(monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    wide = 16  # in place of 5,120: the rule goes by numbers, not by rows
    parts, full, width = numbers(rows, 4, rows, wide), numbers(rows + 1, rows, wide), -(-rows // 4)

    def do(board: vb.Board, card: int) -> tuple[torch.Tensor, ...]:
        exchange = object.__new__(vb.RowsOnBoard)
        exchange.board, exchange.rank, exchange.device, exchange.wrong, exchange.sums = board, card, board.device, None, 0
        own = slice(card * width, min(card * width + width, rows))
        x = parts[card].clone()
        assert exchange.scatter(x) is x
        rest = torch.ones(rows, dtype=torch.bool)
        rest[own] = False
        assert torch.equal(x[rest], parts[card][rest]) and exchange.sums == 1
        return x[own], board.all_reduce(parts[card].clone())[own], exchange.gather(full[own], rows, None)

    came, _ = play(monkeypatch, do)
    for mine, whole, every in came:
        assert torch.equal(mine, whole) and torch.equal(every, full)


def test_a_handful_of_numbers_at_boot(monkeypatch: pytest.MonkeyPatch) -> None:
    came, _ = play(monkeypatch, lambda board, card: board.all_reduce(torch.tensor([card + 0.5])))
    assert all(x.tolist() == [8.0] for x in came)
    came, _ = play(monkeypatch, lambda board, card: board.all_reduce(torch.tensor([card], dtype=torch.int32)))
    assert all(x.tolist() == [6] for x in came)


def test_a_card_that_never_comes_is_said_at_the_next_call_and_the_next_step(monkeypatch: pytest.MonkeyPatch) -> None:
    def do(board: vb.Board, card: int) -> None:
        board.status[0] = 7
        with pytest.raises(RuntimeError, match="waited over"):
            board.all_gather(torch.empty(4), torch.empty(1))
        monkeypatch.setattr(vb, "_open", [board])
        with pytest.raises(RuntimeError, match="waited over"):
            vb.check_waits()

    play(monkeypatch, do)


def test_what_it_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    def do(board: vb.Board, card: int) -> None:
        with pytest.raises(ValueError, match="one piece"):
            board.all_gather(torch.empty(8, 2), torch.empty(2, 2).T)
        with pytest.raises(ValueError, match="do not fill"):
            board.all_gather(torch.empty(9), torch.empty(2))
        with pytest.raises(RuntimeError, match="a part for every other card"):
            board.group_end()
        board.group_start(most=8)
        board.send(torch.zeros(3), (card + 1) % 4)
        with pytest.raises(RuntimeError, match="a part of 12 bytes in a trade of at most 8"):
            board.group_end()
        with pytest.raises(RuntimeError, match="NCCL is not there"):
            board.broadcast
        with pytest.raises(ValueError, match="only sums"):
            board.all_reduce(torch.zeros(4), torch.zeros(5))
        with pytest.raises(ValueError, match="is not known"):
            board.all_reduce(torch.zeros(4))

    play(monkeypatch, do)
