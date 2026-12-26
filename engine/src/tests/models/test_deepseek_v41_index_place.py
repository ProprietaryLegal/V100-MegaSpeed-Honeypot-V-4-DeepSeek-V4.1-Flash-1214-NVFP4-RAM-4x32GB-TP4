# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_INDEX_PLACE on CPU. csrc/v41place/place.cu itself, every thread of a block a fiber and every buffer at its exact size (tests/v41_cut/place_cpu),
against a plain model of today's sums, with builds broken on purpose; and index_fuse.select on four threads as four cards, the kernels stood in for by their
contract: which rows go which way, whose rows a card picks, and that all cards get today's keys. On cards the kernels
were compared with NCCL's sums."""

import ctypes as ct
import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_deepseek_v41_index_packed import at, packed_keys, scores, unpacked  # noqa: E402
from test_deepseek_v41_index_push import CARDS, Board, nccl_sum, tile_sum, topk  # noqa: E402

from vllm.model_executor.kernels import v41_index_place as ip  # noqa: E402
from vllm.models.deepseek_v41 import index_fuse  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "tests/v41_cut/place_cpu"
VALUE = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


# --- the kernel's own source -------------------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    folder, made = tmp_path_factory.mktemp("place"), {}

    def of(broken: int) -> Path:
        if broken not in made:
            made[broken] = folder / f"b{broken}"
            seen = [] if broken else ["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined"]  # three times the time: for the kernel that serves
            subprocess.run(
                ["g++", "-std=c++17", "-O2", "-mf16c", "-mfma", "-ffp-contract=off", *seen, "-Wno-unknown-pragmas", f"-I{SIM}", f"-DXBREAK={broken}", str(SIM / "place_sim.cpp"), "-o", str(made[broken])], check=True, capture_output=True)  # fmt: skip
        return made[broken]

    return of


def cells(program: Path, shape: str, sample: int) -> tuple[int, int]:
    """(compared, different); any address outside a buffer ends the program without the line."""
    run = subprocess.run([str(program), *shape.split()], env={**os.environ, "SAMPLE": str(sample), "ASAN_OPTIONS": "detect_leaks=0"}, capture_output=True, text=True)
    last = run.stdout.strip().splitlines()[-1].split(": ")[1].split()
    return int(last[0]), int(last[2])


# rows, keys, live keys, rows of a sum, first row, rows, rows a card, seed
QUARTERS = "61 8264 8263 256 0 61 16 3"  # the engine's sum, by quarters
ODD = "93 126851 126851 32 64 29 8 6"  # a last tile of no whole packs: NCCL's sum
CUTS = "33 2001 2001 64 0 33 16 5"  # the same with 48 pieces so short that many blocks meet the end of one
SMALL = "17 1000 999 1024 0 17 8 14"


@pytest.mark.parametrize(("shape", "sample"), [(QUARTERS, 0), (ODD, 0), ("893 380001 380001 32 640 253 64 11", 0), ("17 600 512 1024 0 17 8 14", 1), (CUTS, 1)])
def test_the_kernel_writes_todays_scores(program, shape, sample):
    compared, different = cells(program(0), shape, sample)
    assert compared > 20000 and different == 0


@pytest.mark.parametrize(("broken", "shape"), [(1, SMALL), (2, CUTS), (3, CUTS), (4, SMALL), (5, SMALL), (6, CUTS)])
def test_a_broken_kernel_is_seen(program, broken, shape):
    compared, different = cells(program(broken), shape, 1)
    assert compared and different


# --- the loop on four cards --------------------------------------------------------------------------------------------------------------------------------


def questions(rows: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, 8, 4, 32), generator=g)
    q = VALUE[codes & 7] * torch.where(codes > 7, -1.0, 1.0) * 2.0 ** torch.randint(-6, 0, (rows, 8, 4, 1), generator=g)
    return q.view(rows, 8, 128).half(), torch.rand(rows, 8, generator=g).half()


def asked(q: torch.Tensor, w: torch.Tensor) -> np.ndarray:
    """What the kernel `ask` writes: 68 bytes a head as a stored key, then the row's weights."""
    group = q.float().view(-1, 32)
    e = torch.where(group.abs().amax(1) > 0, torch.frexp(group.abs().amax(1)).exponent - 1 + 127 - 2, 1)
    units = (group.abs() * 2 / 2.0 ** (e[:, None] - 127)).round().int()
    codes = torch.tensor([0, 1, 2, 3, 4, 0, 5, 0, 6, 0, 0, 0, 7])[units.clamp(max=12)] | (group.signbit() << 3)
    two = (codes[:, ::2] | codes[:, 1::2] << 4).view(-1, 8, 64).to(torch.uint8)
    heads = torch.cat([two, e.view(-1, 8, 4).to(torch.uint8)], 2).view(-1, 544).numpy()
    return np.concatenate([heads, w.contiguous().numpy().view(np.uint8).reshape(-1, 16)], 1)


def asked_of(raw: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    heads = torch.from_numpy(raw[:, :544].reshape(-1, 68).copy())
    return unpacked(heads).view(-1, 8, 128), torch.from_numpy(raw[:, 544:].copy().view(np.float16))


class PlaceStandIn(ip.IndexPlace):
    """The three kernels by their contract; what is asked of them and what is done with the answers is the real select()."""

    def __init__(self, board: Board, rank: int, boxes: list[np.ndarray], check: bool = False, spoil: bool = False) -> None:
        self.rank, self.check, self.spoil, self.room, self.largest_sum, self.orders = rank, check, spoil, boxes[0].nbytes, 8 << 20, None
        self.boxes = [b.ctypes.data for b in boxes]
        self.comm = SimpleNamespace(all_gather=lambda out, mine: board.all_gather(out.view(CARDS, -1), mine.reshape(1, -1)))
        self.status, self.one, self.four = torch.zeros(1, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), torch.zeros(CARDS, dtype=torch.int32)
        self.groups, self.picks = [], []
        self._words = lambda rows, width: 16

    def _ask(self, out, q, w, rows, status, stream):
        at(out, (rows, 560), np.uint8)[:] = asked(torch.from_numpy(at(q, (rows, 8, 128), np.float16)), torch.from_numpy(at(w, (rows, 8), np.float16)))
        return 0

    def _score(self, everyone, keys, boxes, room, rank, rows, width, live, stride, first, count, part, tile, largest, orders, stream):
        assert part * stride * 2 <= room and part * CARDS >= count and part % 8 == 0 and first % 8 == 0
        self.groups.append((first, count))
        raw = at(everyone, (CARDS, rows, 560), np.uint8)
        table = unpacked(torch.from_numpy(at(keys, (live, 68), np.uint8).copy()))
        lines = -(-width // 64)
        mine = slice(lines * rank // CARDS * 64, lines * (rank + 1) // CARDS * 64)
        for a in range(first // tile * tile, first + count, tile):
            b = min(a + tile, rows)
            parts = []
            for c in range(CARDS):
                parts.append(torch.zeros(b - a, width, dtype=torch.float16))
                parts[c][:, :live] = scores(*asked_of(raw[c, a:b]), table, live)
            numbers = (b - a) * width
            total = (nccl_sum if numbers * 2 >= largest or numbers % 8 else tile_sum)(parts)
            total = torch.nn.functional.pad(total, (0, stride - width))
            for x in range(max(a, first), min(b, first + count)):
                owner, row = divmod(x - first, part)
                at(boxes[owner], (part, stride), np.float16)[row, mine] = total[x - a, mine].numpy()
        if self.spoil and rank == 2:
            at(boxes[0], (part, stride), np.uint16)[3, mine.start + 5] ^= 1
        return 0

    def _pick(self, box, positions, valid, out, work, rows, width, stride, ratio, stream):
        self.picks.append(rows)
        table = torch.from_numpy(at(box, (rows, stride), np.float16).copy())
        room = torch.from_numpy(at(out, (rows, 512), np.int32))
        topk(room, table, torch.from_numpy(at(positions, (rows,), np.int64)), torch.from_numpy(at(valid, (rows,), np.bool_)), ratio, 512)
        return 0

    def _table(self, rows, stride):
        return torch.from_numpy(at(self.boxes[self.rank], (rows, stride), np.float16))

    def _compare(self, rows, stride, want):
        got = torch.from_numpy(at(self.boxes[self.rank], (rows, stride), np.int16).copy())
        wrong = int((got[:, : want.shape[1]] != want.contiguous().view(torch.int16)).sum())
        if wrong:
            raise RuntimeError(f"{wrong} scores differ from today's sum")


def run(monkeypatch, rows, width, place, *, room=1 << 23, tile=32, ratio=1, live=None, **more):
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(cuda_stream=0))
    board, results, sides, errors = Board(), [None] * CARDS, [None] * CARDS, [None] * CARDS
    keys, boxes, live = packed_keys(width), [np.zeros(room, np.uint8) for _ in range(CARDS)], width if live is None else live
    asks = [questions(rows, 10 * rows + c) for c in range(CARDS)]
    positions, valid = torch.arange(live * ratio - rows, live * ratio), torch.ones(rows, dtype=torch.bool)
    valid[7] = False

    def scorer(out, q, w, keys, live):
        out.copy_(scores(q, w, unpacked(keys), live))

    def card(rank):
        board.rank.value = rank
        try:
            side = sides[rank] = PlaceStandIn(board, rank, boxes, **more)
            push = SimpleNamespace(place=side, long=None, takes=lambda *a: False) if place else None
            results[rank] = index_fuse.select(*asks[rank], keys, live, positions, valid, ratio, board.all_reduce, top_k=512, tile=tile, budget=4 * tile * width * 2,
                                              scorer=scorer, index_topk=topk, push=push)  # fmt: skip
        except Exception as e:  # noqa: BLE001  handed to the test's own thread
            errors[rank] = e
            board.meet.abort()

    threads = [threading.Thread(target=card, args=(r,)) for r in range(CARDS)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return results, sides, errors


# 93: its last 29 rows are no four quarters and no whole packs. 70 at 32,770: the last six rows stay today's way. 40 at 8,200, two places a key. A room of 8 rows a card: three groups.
@pytest.mark.parametrize(("rows", "width", "options", "groups", "picks"), [
    (93, 32772, {}, [(0, 93)], [[24, 24, 24, 21]]),
    (70, 32769, {}, [(0, 64)], [[16] * 4]),
    (40, 8200, dict(tile=128, ratio=2, live=8111), [(0, 40)], [[16, 16, 8, 0]]),
    (93, 32772, dict(room=8 * 32832 * 2), [(0, 32), (32, 32), (64, 29)], [[8] * 4, [8] * 4, [8, 8, 8, 5]]),
])  # fmt: skip
def test_same_keys_on_all_cards(monkeypatch, rows, width, options, groups, picks):
    today, _, errors = run(monkeypatch, rows, width, False, **options)
    assert errors == [None] * CARDS
    for check in (False, True):
        got, sides, errors = run(monkeypatch, rows, width, True, check=check, **options)
        assert errors == [None] * CARDS
        assert all(torch.equal(t, today[0]) for t in today + got)
        for rank, side in enumerate(sides):
            assert side.groups == groups and side.picks == [p[rank] for p in picks if p[rank]]


def test_check_mode_sees_one_wrong_word(monkeypatch):
    _, _, errors = run(monkeypatch, 32, 8200, True, tile=128, check=True, spoil=True)
    assert "1 scores differ" in str(errors[0])


def test_a_question_that_is_no_code_stops_the_next_step(monkeypatch):
    side = PlaceStandIn(Board(), 0, [np.zeros(8, np.uint8)] * CARDS)
    side.status[0] = 1
    q, w = questions(32, 1)
    with pytest.raises(RuntimeError, match="no E2M1 number"):
        side.select(torch.empty(32, 512, dtype=torch.int32), q, w, packed_keys(8192), 8192, torch.arange(32), torch.ones(32, dtype=torch.bool), 1, 32, None)


def test_groups_and_rows():
    room = 71303168
    for rows in (16, 17, 100, 893, 4092, 4096):
        for stride in (8192, 32768, 126912, 251136, 380032, 524288):
            g = ip.groups(rows, stride, room)
            assert sum(c for _, c, _ in g) == rows and [a for a, _, _ in g] == list(np.cumsum([0] + [c for _, c, _ in g[:-1]]))
            assert all(a % 32 == 0 and p % 8 == 0 and p * CARDS >= c and p * stride * 2 <= room for a, c, p in g)
    assert ip.groups(893, 251136, room) == [(0, 448, 112), (448, 445, 112)]
    # NCCL's order is known from 512 K numbers on: three odd rows of 126,852 keys are fewer, five are not; whole packs are the engine's
    assert [ip.last_rows(64 + n, 126852, 32) for n in (2, 3, 5, 29)] == [66, 64, 69, 93] and ip.last_rows(67, 126850, 32) == 64


def test_who_is_taken():
    side, keys = PlaceStandIn(Board(), 0, [np.zeros(8, np.uint8)] * CARDS), torch.empty(9000, 68, dtype=torch.uint8, device="meta")
    assert side.takes(16, 8192, keys, 32, 1, 512) and side.takes(4096, 524288, keys, 32, 2, 512)
    assert not side.takes(15, 9000, keys, 32, 1, 512) and not side.takes(893, 8191, keys, 32, 1, 512) and not side.takes(893, 524289, keys, 32, 1, 512)
    assert [side.takes(r, w, keys, 32, 1, 512) for r, w in ((255, 262144), (256, 8192), (256, 262144), (256, 262145), (257, 262144))] == [True, False, False, True, True]
    assert not side.takes(893, 9000, torch.empty(9000, 128, dtype=torch.float16, device="meta"), 32, 1, 512)


def test_it_needs_the_orders_and_the_packed_keys():
    with pytest.raises(ValueError, match="VLLM_V41_INDEX_LONG and VLLM_V41_INDEX_PACKED"):
        ip.attach(SimpleNamespace(long=None, packed=object()), False)


def test_short_sums_in_another_order_stop_the_boot():
    from vllm.model_executor.kernels.v41_rows_exchange import _WITNESS
    from test_deepseek_v41_index_push import ORDERS

    learned = [ORDERS[k % 12][0] | ORDERS[k % 12][1] << 2 for k in range(48)]

    def nccl(x):
        cards = next(c for c, _ in _WITNESS if c[0] == float(x[0]))
        return nccl_sum([torch.full_like(x, v) for v in cards])

    ip.know_short_sums(0, torch.device("cpu"), learned, nccl)
    with pytest.raises(RuntimeError, match="another order"):
        ip.know_short_sums(0, torch.device("cpu"), learned[1:] + learned[:1], nccl)
