# SPDX-License-Identifier: Apache-2.0
"""Where the lanes of a step of several prompt chunks lie on a card (experts/v41ram/sweep_card.py), and what the switch needs. Without a card.

The pool is ordinary memory that nobody has touched, so a gigabyte costs nothing. The places of the parts are recomputed here from the drawing
in the file's head and from the four cards' shares of a chunk."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import config, sweep_card
from vllm.model_executor.layers.fused_moe.experts.v41ram.layout import RECORD
from vllm.model_executor.layers.fused_moe.experts.v41ram.sweep_card import WideSide
from vllm.models.deepseek_v41 import last_rows

CHUNK, FEWEST_DIVIDED = 4092, 768  # hc_quarter.FEWEST: a shorter chunk is not divided
SIDE = 347 << 20  # a chunk's own buffers, about
FLOOR = 90  # places of the experts, before the buffers


class Side:
    """What WideSide asks of a CardSide."""

    def __init__(self, places: int) -> None:
        self.pool = SimpleNamespace(places=torch.empty((places, RECORD), dtype=torch.uint8), usable=places)
        self.opened: tuple[int, int] | None = None

    def bytes(self, rows: int) -> int:
        return SIDE * rows // CHUNK

    def open(self, rows: int, places: int, table: object) -> None:
        self.opened = rows, places

    def close(self) -> None:
        self.opened = None


@pytest.fixture(autouse=True)
def unpinned(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)


def wide(rank: int, rows: int, spare: int = 0) -> tuple[WideSide, Side]:
    probe = WideSide(Side(1), 8, rank)
    side = Side(FLOOR - (-probe.bytes(rows) // RECORD) + spare)
    card = WideSide(side, 8, rank)
    card.open(rows, FLOOR, np.zeros((40, 384), np.int32))
    return card, side


def share(rank: int, rows: int) -> slice:
    """model._PrefillRows, in one line; a short chunk is not divided."""
    width = (rows + 3) // 4
    return slice(rank * width, min((rank + 1) * width, rows)) if rows >= FEWEST_DIVIDED else slice(0, rows)


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("rows", [8 * CHUNK, 5396, 2 * CHUNK, 7 * CHUNK + 9, 3 * CHUNK + 767, 3 * CHUNK + 768, 2 * CHUNK + 4091, CHUNK + 1304])
def test_no_part_lies_in_another(rank: int, rows: int) -> None:
    card, side = wide(rank, rows)
    base = side.pool.places.data_ptr()
    end = side.pool.usable * RECORD
    lengths = [min(CHUNK, rows - first) for first in range(0, rows, CHUNK)]
    parts = [(0, FLOOR * RECORD, "experts")]
    for lane, n in enumerate(lengths):
        hidden, angles = card.residual(lane, n, n >= FEWEST_DIVIDED), card.angles(lane)
        assert hidden.shape == (n, 4, 5120) and hidden.dtype == torch.float32 and angles.shape == (2, 4096, 64)
        assert 0 <= hidden.data_ptr() - base and hidden.data_ptr() - base + hidden.nbytes <= end  # one multiply reads all of it
        own = hidden[share(rank, n)]
        parts += [(own.data_ptr() - base, own.data_ptr() - base + own.nbytes, f"residual {lane}"),
                  (angles.data_ptr() - base, angles.data_ptr() - base + angles.nbytes, f"angles {lane}")]  # fmt: skip
        assert (own.data_ptr() - base) % 256 == 0 == (angles.data_ptr() - base) % 256
    assert side.opened is not None and side.opened[0] == CHUNK
    first = side.opened[1] * RECORD
    parts.append((first, first + SIDE, "a chunk's buffers"))
    parts.sort()
    for (_, stop, one), (start, _, other) in zip(parts, parts[1:]):
        assert stop <= start, f"{one} reaches into {other}"
    assert parts[-1][1] <= end


def test_what_a_lane_writes_stays_its_own() -> None:
    """The same through the views themselves: every lane writes its number, then every lane reads it."""
    for rank in (0, 3):
        card, _ = wide(rank, 2 * CHUNK + 1304)
        lengths = (CHUNK, CHUNK, 1304)
        for lane, n in enumerate(lengths):
            card.residual(lane, n, True)[share(rank, n)] = lane + 1.0
            card.angles(lane)[:] = -lane - 1.0
        for lane, n in enumerate(lengths):
            assert (card.residual(lane, n, True)[share(rank, n)] == lane + 1.0).all() and (card.angles(lane) == -lane - 1.0).all()


def test_a_lane_beside_its_place_is_seen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Broken on purpose: a lane whose view does not begin before its slot; the last card's rows would lie in another lane."""
    real = WideSide._look
    monkeypatch.setattr(WideSide, "_look", lambda self, first, shape: real(self, first + (self.rank * 1023 * sweep_card.ROW if shape[0] == CHUNK else 0), shape))
    with pytest.raises(AssertionError, match="reaches into"):
        test_no_part_lies_in_another(3, 8 * CHUNK)
    with pytest.raises(AssertionError):
        test_what_a_lane_writes_stays_its_own()


def test_one_place_too_few_is_refused() -> None:
    """The lanes' last byte decides: a pool that ends with the place it lies in will do, one place less will not."""
    lanes = 8 * (1023 * 4 * 5120 * 4 + 2 * 4096 * 64 * 4)
    enough = FLOOR - (-lanes // RECORD)
    for places in (enough, enough - 1):
        card = WideSide(Side(places), 8, 0)
        card.open(8 * CHUNK, FLOOR, np.zeros((40, 384), np.int32))  # what a chunk needs behind the lanes is CardSide.open's to check
        if places == enough:
            assert card.angles(7).shape == (2, 4096, 64)
        else:
            with pytest.raises(ValueError, match="not in the pool"):
                card.angles(7)


def test_steps_that_are_none() -> None:
    card, side = wide(0, 2 * CHUNK)
    with pytest.raises(ValueError, match="while one of 2 chunks is open"):
        card.open(2 * CHUNK, FLOOR, np.zeros((40, 384), np.int32))
    with pytest.raises(ValueError, match="lane 2 of 2"):
        card.residual(2, CHUNK, True)
    with pytest.raises(ValueError, match="4092 of them here"):
        card.residual(0, CHUNK, False)  # an undivided chunk has no room
    card.close()
    assert side.opened is None
    with pytest.raises(ValueError, match="places"):  # a view may begin three quarters before the first lane
        card.open(2 * CHUNK, 50, np.zeros((40, 384), np.int32))


def test_a_chunk_alone_costs_what_it_did() -> None:
    card = WideSide(Side(1), 8, 0)
    for rows in (7, 100, CHUNK, CHUNK + 4):  # the last one: a trial run of the whole budget
        assert card.bytes(rows) == card.side.bytes(rows)
    assert card.bytes(8 * CHUNK) == 8 * (1023 * 4 * 5120 * 4 + 2 * 4096 * 64 * 4) + RECORD + SIDE


FULL = {
    "VLLM_V41_RAM_PLACES": "3840",
    "VLLM_V41_RAM_MISS": "ask",
    "VLLM_V41_RAM_KEEPER": "1",
    "VLLM_V41_RAM_SWEEP": "8",
}


def test_the_switch(tmp_path: Path) -> None:
    full = FULL | {"VLLM_V41_RAM_DIR": str(tmp_path)}
    on, off = config.parse(full), config.parse({k: v for k, v in full.items() if not k.endswith("SWEEP")})
    assert on is not None and off is not None and (on.sweep, off.sweep) == (8, 0)
    for value in ("0", ""):
        found = config.parse(full | {"VLLM_V41_RAM_SWEEP": value})
        assert found is not None and found.sweep == 0


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"VLLM_V41_RAM_KEEPER": "0"}, "KEEPER=1"),
        ({"VLLM_V41_RAM_SWEEP": "1"}, "from 2 to 8"),
        ({"VLLM_V41_RAM_SWEEP": "9"}, "from 2 to 8"),
        ({"VLLM_V41_RAM_SWEEP": "-2"}, "from 2 to 8"),
        ({"VLLM_V41_RAM_PLACES": ""}, "VLLM_V41_RAM_PLACES"),
    ],
)
def test_the_switch_refuses(change: dict[str, str], said: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=said):
        config.parse(FULL | {"VLLM_V41_RAM_DIR": str(tmp_path)} | change)


@pytest.mark.parametrize("sums", [False, True])
@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize(("rule", "keeps"), [("512+cone", (576, 512, 64)), ("cone", (2560, 1024, 768, 704, 64)), ("512", (576, 300))])
def test_the_last_rows_land_beside_what_is_sent_and_lie_in_the_lane(rule: str, keeps: tuple[int, ...], rank: int, sums: bool) -> None:
    """VLLM_V41_LAST_ROWS: where they land touches no lane, no angles and nothing of a chunk's buffers; where they lie then is the lane's own place."""
    most = last_rows.most_landing(last_rows.parse(rule), CHUNK, FEWEST_DIVIDED)
    assert most == {"512+cone": 576, "cone": 704, "512": 576}[rule]
    rows = 3 * CHUNK
    probe = WideSide(Side(1), 8, rank, sums, most)
    side = Side(FLOOR - (-probe.bytes(rows) // RECORD))
    card = WideSide(side, 8, rank, sums, most)
    card.open(rows, FLOOR, np.zeros((40, 384), np.int32))
    base, own_bytes = side.pool.places.data_ptr(), 1023 * sweep_card.ROW
    taken = [(FLOOR * RECORD + lane * own_bytes, FLOOR * RECORD + (lane + 1) * own_bytes) for lane in range(3)]
    taken += [(first := card.angles(lane).data_ptr() - base, first + 2 * 4096 * 64 * 4) for lane in range(3)]
    taken += [(0, FLOOR * RECORD), (side.opened[1] * RECORD, side.opened[1] * RECORD + SIDE)]
    for lane in range(3):
        for keep in keeps:
            divided = keep >= FEWEST_DIVIDED
            count = len(range(keep)[share(rank, keep)]) if rule == "cone" else keep  # a number's rows go to every card
            landing, place = card.kept(lane, count, keep, divided)
            assert place.shape == (keep, 4, 5120) and landing.shape == (count, 4, 5120)
            first, last = landing.data_ptr() - base, landing.data_ptr() - base + landing.nbytes
            assert all(last <= a or b <= first for a, b in taken), "the landing place is somebody's"
            here = place[share(rank, keep)]
            first, last = here.data_ptr() - base, here.data_ptr() - base + here.nbytes
            assert taken[lane][0] == first and last <= taken[lane][1]


def test_more_kept_rows_than_there_is_room_for() -> None:
    card = WideSide(Side(4000), 8, 0, False, 576)
    card.open(2 * CHUNK, FLOOR, np.zeros((40, 384), np.int32))
    with pytest.raises(ValueError, match="lane 0 of 2 goes on with 640 rows, 640 of them land here"):
        card.kept(0, 640, 640, False)
    with pytest.raises(ValueError, match="do not fit a lane"):
        WideSide(Side(1), 8, 0, False, 1024)


def test_every_launch_into_a_lane_s_sums_counts() -> None:
    """Books.take asks for the latest launch that reads any of the places it gives out. Two that carry one number are taken for one, and a copy could
    land on an expert that the later one still reads."""
    side = Side(FLOOR + 1000)
    side.launches, side.room, side._launched = SimpleNamespace(add=lambda *a, **k: None), None, 7  # CardSide.mark gives its marks this number
    side.pool.table = torch.zeros((40, 512), dtype=torch.int32)
    card = WideSide(side, 2, 0, sums=True)
    card.open(2 * CHUNK, FLOOR, np.zeros((40, 384), np.int32))
    x, ids, weights = torch.empty((9, 5120), dtype=torch.float16), torch.zeros((9, 6), dtype=torch.int32), torch.zeros((9, 6))
    seen = []
    for lane in range(2):
        card.add(lane, 3, x, ids, weights)
        seen.append(side._launched)
    assert seen == [8, 9]
