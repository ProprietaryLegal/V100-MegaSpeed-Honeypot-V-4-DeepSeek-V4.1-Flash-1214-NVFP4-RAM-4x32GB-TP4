# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_WIRES without cards. Four cards are played: each has its stream, its
three lanes and its box, and every launch waits in its queue until a drawn order
runs it, a copy in pieces. The class under test is the real one; what it hands to
the library and to torch goes into the queues. Whatever a card reads too early,
or a peer writes too soon, ends in a wrong number.
"""

import ctypes as ct
import random
from collections import deque
from collections.abc import Callable

import pytest
import torch

from vllm.model_executor.kernels import v41_wires as vw
from vllm.model_executor.kernels.v41_rows_exchange import split_width

pytestmark = pytest.mark.cpu_test
CARDS, WIDTH = 4, 5120
Op = tuple[Callable[[], bool], Callable[[], None]]  # may it run, what it does


class Board:
    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.queues: dict[tuple[int, int], deque[Op]] = {(c, s): deque() for c in range(CARDS) for s in range(CARDS)}  # stream 0, lanes 1 to 3
        self.boxes: list[ct.Array] = []
        self.words = [[0] * CARDS for _ in range(CARDS)]  # words[card][peer]
        self.done: set[tuple] = set()
        self.empty_calls = 0
        self.kept: list[torch.Tensor] = []

    def add(self, card: int, stream: int, do: Callable[[], None], may: Callable[[], bool] = lambda: True) -> None:
        self.queues[card, stream].append((may, do))

    def run(self) -> None:
        pace = {q: self.rng.choice((0.05, 1, 20)) for q in self.queues}
        while any(self.queues.values()):
            ready = [q for q, ops in self.queues.items() if ops and ops[0][0]()]
            assert ready, "every queue waits for another"
            q = self.rng.choices(ready, [pace[r] for r in ready])[0]
            self.queues[q].popleft()[1]()
            if self.rng.random() < 0.01:
                pace[q] = self.rng.choice((0.05, 1, 20))


class Card(vw.Wires):
    """A card of the board. What the class launches is queued, nothing runs yet."""

    fly_rows = 820

    def __init__(self, board: Board, rank: int, *, waits_for_own: bool = True) -> None:
        self.board, self.waits_for_own = board, waits_for_own
        self.rank, self.device, self.wrong = rank, torch.device("cpu"), None
        self.call = self.rows = self.sums = self.checked = self.arrived = 0
        self.status, self.orders, self._later, self._made = torch.zeros(1, dtype=torch.int32), None, [], None
        at, self.regions = vw._FIRST, {}
        for name, size in (("partial sums", 3 * vw._QUARTER), ("rows", 4096 * vw._ROW), ("logits", 4096 * vw._LOGITS)):
            self.regions[name] = vw._Region(name, at, size)
            at += size
        board.boxes.append((ct.c_uint8 * at)())
        self.boxes = [0] * CARDS  # filled when all are made

    def memory(self, card: int) -> torch.Tensor:
        return torch.frombuffer(self.board.boxes[card], dtype=torch.uint8)

    def launch(self, do: Callable[[], None]) -> None:
        self.board.add(self.rank, 0, do)

    def _stream(self) -> int:
        return 0

    def _view(self, at, shape, dtype):
        return self.memory(self.rank)[at : at + shape[0] * shape[1] * dtype.itemsize].view(dtype).view(shape)

    def _copy(self, to, source):  # type: ignore[override]
        self.launch(lambda: to.copy_(source))

    def _post(self, made, call, sources, places, sizes, stream) -> int:
        b, me = self.board, self.rank
        b.add(me, 0, lambda: b.done.add(("ready", me, call)))
        b.empty_calls += not any(sizes)
        for k in (1, 2, 3):
            peer = (me + k) % CARDS
            b.add(me, k, lambda: None, lambda: ("ready", me, call) in b.done)
            source, at, size = sources[k - 1], places[k - 1], sizes[k - 1]
            for a in range(0, size, max(1, size // 3 + 1)):
                n = min(size // 3 + 1, size - a)
                b.add(me, k, lambda peer=peer, a=a, n=n, source=source, at=at: ct.memmove(ct.addressof(b.boxes[peer]) + at + a, source + a, n))
            b.add(me, k, lambda peer=peer: b.words[peer].__setitem__(me, call))
            b.add(me, k, lambda k=k: b.done.add(("sent", me, call, k)))
        return 0

    def _arrive(self, made, call, limit, status, stream) -> int:
        b, me = self.board, self.rank
        b.add(me, 0, lambda: None, lambda: all(b.words[me][p] >= call for p in range(CARDS) if p != me))
        if self.waits_for_own:
            b.add(me, 0, lambda: None, lambda: all(("sent", me, call, k) in b.done for k in (1, 2, 3)))
        return 0

    def _sum(self, made, own, arrived, out, rows, width, order, stream) -> int:
        part, places = self._part(rows), list(arrived)
        n = (part.stop - part.start) * WIDTH

        def add() -> None:
            got = {self.rank: _at(own, n).clone()}
            for k in (1, 2, 3):
                got[(self.rank + k) % CARDS] = _at(self.boxes[self.rank] + places[k - 1], n).clone()
            _at(out, n).copy_(in_order([got[c] for c in range(CARDS)]))

        self.launch(add)
        return 0


def _at(pointer: int, numbers: int) -> torch.Tensor:
    return torch.frombuffer((ct.c_uint16 * numbers).from_address(pointer), dtype=torch.float16)


def in_order(parts: list[torch.Tensor]) -> torch.Tensor:
    return (((parts[2] + parts[0]).half() + parts[3]).half() + parts[1]).half()


def board(seed: int, kind: type[Card] = Card, **options) -> tuple[Board, list[Card]]:
    b = Board(seed)
    cards = [kind(b, c, **options) for c in range(CARDS)]
    for card in cards:
        card.boxes = [ct.addressof(box) for box in b.boxes]
    return b, cards


# -- a chunk: what the halves of a layer compute, on whole tensors and on four cards
def attention(c: int, q: torch.Tensor, window: torch.Tensor, i: int) -> torch.Tensor:
    return (q.repeat(1, 4) * (0.25 + c) + window.repeat(1, 10) * (0.5 - c / 8) + i).half()


def ffn(c: int, x: torch.Tensor, logits: torch.Tensor, i: int) -> torch.Tensor:
    return (x * (0.75 - c / 4) + logits.repeat(1, 14)[:, :WIDTH] * 0.125 * c - i).half()


def halved(residual: torch.Tensor, mix: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return (residual * 0.5 + y * mix).half()


def coefficient(residual: torch.Tensor) -> torch.Tensor:
    return residual[:, :1].abs().clamp(0.1, 1).half()


def whole_chunk(residual: torch.Tensor, layers: int) -> torch.Tensor:
    mix = coefficient(residual)
    for i in range(layers):
        for half in (0, 1):
            if half == 0:
                q, window = residual[:, :1280], residual[:, 1280:1792]
                parts = [attention(c, q, window, i) for c in range(CARDS)]
            else:
                parts = [ffn(c, residual, residual[:, 7:391].float() * 2, i) for c in range(CARDS)]
            residual = halved(residual, mix, in_order(parts))
            mix = coefficient(residual)
    return residual


def chunk(card: Card, full: torch.Tensor, layers: int, sources: tuple[int, ...]) -> torch.Tensor:
    """The same on one card, by the calls of the model's layer loop."""
    rows, part = len(full), card._part(len(full))
    residual = full[part].clone()
    mix = coefficient(residual)
    card.open(rows)
    for i in range(layers):
        for half in (0, 1):
            y = torch.full_like(full, float("nan"))
            card.board.kept.append(y)  # a lane reads it by its address alone
            if half == 0 and i in sources:  # a layer that reads every row of its input
                x = card.gather(residual_now(card, residual), rows, lambda own: own)
                card.launch(lambda x=x, y=y, i=i: y.copy_(attention(card.rank, x[:, :1280], x[:, 1280:1792], i)))
            elif half == 0:
                now = residual_now(card, residual)
                q = card.send(now[:, :1280], rows)
                window_own = now[:, 1280:1792]
                q_all = q.arrive()
                window = card.send(window_own, rows)
                w_all = window.arrive()
                card.launch(lambda y=y, q=q_all, w=w_all, i=i: y.copy_(attention(card.rank, q, w, i)))
            else:
                flight = card.place(rows, WIDTH, torch.float16)
                card.launch(lambda own=flight.own: own.copy_(residual))
                flight.send()
                scores = torch.empty(len(residual), 384)
                card.launch(lambda own=flight.own, scores=scores: scores.copy_(own[:, 7:391].float() * 2))
                x = flight.arrive()
                logits = card.send(scores, rows)
                l_all = logits.arrive()
                card.launch(lambda y=y, x=x, lo=l_all, i=i: y.copy_(ffn(card.rank, x, lo, i)))
            card.scatter(y)
            card.settle()
            card.launch(lambda y=y: residual.copy_(halved(residual, mix, y[part])))
            card.launch(lambda y=y: y.fill_(9))  # torch gives its memory to the next launch
            card.later(lambda: card.launch(lambda: mix.copy_(coefficient(residual))))
    card.close(2 * layers)
    return residual


def residual_now(card: Card, residual: torch.Tensor) -> torch.Tensor:
    now = torch.empty_like(residual)
    card.launch(lambda: now.copy_(residual))
    return now


def numbers(rows: int, seed: int = 5) -> torch.Tensor:
    return torch.randn(rows, WIDTH, generator=torch.Generator().manual_seed(seed)).half()


def play(seed: int, rows: int, layers: int, sources=(1,), kind: type[Card] = Card, **options) -> tuple[int, Board]:
    """Words that differ from the whole chunk's, over the four cards."""
    full = numbers(rows, seed)
    b, cards = board(seed, kind, **options)
    got = [chunk(card, full, layers, sources) for card in cards]
    b.run()
    want = whole_chunk(full, layers)
    return sum(int((g.view(torch.int16) != want[c._part(rows)].contiguous().view(torch.int16)).sum()) for g, c in zip(got, cards)), b


@pytest.mark.parametrize("rows", [820, 877])
def test_a_chunk_in_any_order_of_events(rows: int) -> None:
    for seed in range(4):
        wrong, b = play(seed, rows, layers=2)
        assert wrong == 0
        assert b.empty_calls == 0  # a chunk's own calls keep the rule by themselves


class NoRule(Card):
    def _room(self, name, size):
        return self.regions[name].claim(size)


class Hasty(Card):
    def _arrive(self, *_) -> int:
        return 0


class Forgetful(Card):
    """Reads coefficients that still wait for their sum."""

    def settle(self) -> None:
        self._later = []


@pytest.mark.parametrize("kind", [Hasty, Forgetful])
def test_the_play_catches_a_broken_class(kind: type[Card]) -> None:
    assert any(play(seed, 820, layers=2, kind=kind)[0] for seed in range(6))


def gathers(kind: type[Card], seed: int, count: int = 5) -> tuple[int, Board]:
    b, cards = board(seed, kind)
    full, rows = [numbers(820, k) for k in range(count)], 820
    for card in cards:
        card.open(rows)
    outs = [[card.gather(f[card._part(rows)], rows, lambda own: own) for f in full] for card in cards]
    b.run()
    return sum(int((o != f).sum()) for out in outs for o, f in zip(out, full)), b


def test_gathers_in_a_row_send_an_empty_call_between() -> None:
    for seed in range(8):
        wrong, b = gathers(Card, seed)
        assert wrong == 0 and b.empty_calls == 4 * CARDS
    assert any(gathers(NoRule, seed)[0] for seed in range(8)), "without the rule a card overtakes another's reading"


def test_the_source_stays_until_it_has_left() -> None:
    def wrong(seed: int, waits: bool) -> int:
        b, cards = board(seed, waits_for_own=waits)
        full, bad = numbers(820, seed), []
        for card in cards:
            flight = card.place(820, WIDTH, torch.float16)
            card.launch(lambda f=flight, c=card: f.own.copy_(full[c._part(820)]))
            x = flight.send().arrive()
            card.launch(lambda x=x: bad.append(int((x != full).sum())))
            card.launch(lambda f=flight: f.own.fill_(0))  # its next use
        b.run()
        return sum(bad)

    assert not any(wrong(seed, True) for seed in range(8))
    assert any(wrong(seed, False) for seed in range(8))


def test_places_do_not_overlap_and_lie_in_the_box() -> None:
    _, cards = board(0)
    card = cards[3]
    card.open(4092)
    flights = [card.place(4092, 1280, torch.float16), card.place(4092, 512, torch.float16), card.place(4092, 384, torch.float32)]
    spans = sorted((f.rows.data_ptr() - card.boxes[3], f.rows.numel() * f.rows.element_size()) for f in flights)
    first = card.regions["rows"].at
    assert spans[0][0] == first >= vw._FIRST + 3 * vw._QUARTER
    assert all(a + n <= b for (a, n), (b, _) in zip(spans, spans[1:]))
    assert spans[-1][0] + spans[-1][1] <= len(card.board.boxes[3])
    assert flights[0].own.shape == (4092 - 3 * split_width(4092), 1280)
    with pytest.raises(RuntimeError, match="do not fit"):
        card.place(4092, WIDTH, torch.float16)


class Told(Card):
    """Writes down what would be launched."""

    def _post(self, made, call, sources, places, sizes, stream) -> int:
        self.posts.append((list(sources), list(places), list(sizes)))
        return 0

    def _arrive(self, *_) -> int:
        return 0

    def _sum(self, made, own, arrived, out, rows, width, order, stream) -> int:
        self.reads = (own, list(arrived), out)
        return 0


def test_every_byte_of_every_row_count_lies_in_its_place() -> None:
    """What the lanes write and the sum reads, 820 to 4,096 rows, all four cards."""
    _, cards = board(0, Told)
    source = torch.empty(4096, WIDTH, dtype=torch.float16)
    region = cards[0].regions["partial sums"]
    for rows in range(820, 4097):
        x, start, width = source[:rows], source.data_ptr(), split_width(rows)
        size = [(card._part(rows).stop - card._part(rows).start) * vw._ROW for card in cards]
        for card in cards:
            card.posts, card.rows = [], rows
            card.scatter(x)
        for me, card in enumerate(cards):
            own, arrived, out = card.reads
            assert own == out == start + me * width * vw._ROW and own % 16 == 0 and own + size[me] <= start + rows * vw._ROW
            spans = []
            for k in (1, 2, 3):
                peer = (me + k) % CARDS
                sources, places, sizes = cards[peer].posts[-1]
                # this card stands CARDS - k places after that one
                assert sources[3 - k] == own and sizes[3 - k] == size[me] and places[3 - k] == arrived[k - 1]
                spans.append((arrived[k - 1], arrived[k - 1] + size[me]))
            spans.sort()
            assert region.at <= spans[0][0] and spans[-1][1] <= region.at + region.size and all(a % 16 == 0 for a, _ in spans)
            assert all(b <= a for (_, b), (a, _) in zip(spans, spans[1:]))


def test_a_flight_leaves_once_and_must_leave() -> None:
    _, cards = board(0)
    flight = cards[0].place(820, 512, torch.float16)
    with pytest.raises(RuntimeError, match="never left"):
        flight.arrive()
    flight.send()
    with pytest.raises(RuntimeError, match="left already"):
        flight.send()


def test_work_waits_only_for_a_sum_that_comes() -> None:
    _, cards = board(0)
    card, ran = cards[0], []
    card.later(lambda: ran.append("closed"))
    card.open(819)
    card.later(lambda: ran.append("small"))
    assert ran == ["closed", "small"]
    card.close(4)
    card.open(820)
    card.later(lambda: ran.append("kept"))
    assert len(ran) == 2
    with pytest.raises(RuntimeError, match="0 sums"):
        card.close(2)
    assert ran[-1] == "kept"  # nothing outlives its chunk


def test_a_shorter_chunk_goes_by_the_board(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under fly_rows no lane is used: both calls are the board's."""
    asked = []
    monkeypatch.setattr(vw.RowsOnBoard, "scatter", lambda self, x: asked.append(("scatter", len(x))) or x)
    monkeypatch.setattr(vw.RowsOnBoard, "gather", lambda self, local, rows, nccl: asked.append(("gather", rows)) or local)
    b, cards = board(0)
    card, x = cards[0], numbers(820)
    card.gather(x[:205], 820, lambda own: own)  # outside a chunk
    for rows in (819, 820):
        card.open(rows)
        card.gather(x[: split_width(rows)], rows, lambda own: own)
        card.scatter(x[:rows])
        card.close(card.sums)
    assert asked == [("gather", 820), ("gather", 819), ("scatter", 819)]
    assert card.call == 2 and len(b.queues[0, 1]) > 0  # the longer one's rows and its sum


def test_a_wait_that_ran_out_stops_the_next_call() -> None:
    _, cards = board(0)
    cards[0].status[0] = 7
    with pytest.raises(RuntimeError, match="waited over .* 7"):
        cards[0].send(numbers(820)[:205], 820)
