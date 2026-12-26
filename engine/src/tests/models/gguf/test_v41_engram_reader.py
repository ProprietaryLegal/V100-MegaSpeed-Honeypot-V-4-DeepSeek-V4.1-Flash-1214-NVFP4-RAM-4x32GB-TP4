# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENGRAM_QUICK and VLLM_V41_ENGRAM_MAPPED through their Python class, four ranks played by the test."""

import hashlib
import json
import os
import re
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.model_executor.layers.v41_engram_reader import NOT_YET, REFUSED, WHOLE, EngramTable, QuickEngramReader

ROOT = Path(__file__).resolve().parents[3]
MAXIMUM, ROWS = 2048, 5000
CHANNEL = 8 + 4 * (MAXIMUM + 8)


SOURCE = ROOT / "csrc/v41lk23/engram_reader.cpp"


def built(source: Path, path: Path, idle_ns: int) -> Path:
    subprocess.run(
        ["g++", f"-DV41_ENGRAM_IDLE_NS={idle_ns}", "-std=c++17", "-O2", "-fPIC", "-shared", "-pthread", str(source), "-o", str(path)],
        check=True, timeout=120,
    )
    path.with_suffix(".sha256").write_text(hashlib.sha256(path.read_bytes()).hexdigest())
    return path


@pytest.fixture(scope="module", params=[5000, 200000], ids=["rounds", "chunks"])
def library(tmp_path_factory, request) -> Path:
    return built(SOURCE, tmp_path_factory.mktemp("lib") / "v41lk23_engram.so", request.param)


def mapped(reader: QuickEngramReader) -> int:
    """How the mapping ended."""
    until = time.monotonic() + 10
    while (state := reader.mapping()) == NOT_YET:
        assert time.monotonic() < until
        time.sleep(0.001)
    return state


class Cards:
    """Two tables behind a stretch of other bytes in one file, and the four cards of a reader of them."""

    def __init__(self, file, library: Path, rows: int = ROWS) -> None:
        self.random = np.random.default_rng(1226)
        self.table = self.random.integers(0, 256, (2, rows, 144), dtype=np.uint8)
        self.data = np.zeros((2, MAXIMUM, 144), dtype=np.uint8)
        words = np.zeros(2 * CHANNEL + 8, dtype=np.uint64)
        self.words = words[(-words.ctypes.data % 64) // 8 :][: 2 * CHANNEL]
        self.number, self.file = 0, file
        file.write(b"x" * 416 + self.table.tobytes())
        file.flush()
        os.fsync(file.fileno())  # a page that is still to be written cannot be thrown out
        tables = [EngramTable(file.fileno(), 416 + c * rows * 144, rows) for c in range(2)]
        self.reader = QuickEngramReader(self.data.ctypes.data, self.data.nbytes, self.words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)

    def served(self, count: int, wait: float = 5.0) -> bool:
        """One request of the four cards a table; whether the answers are the tables' rows."""
        self.number += 1
        ids = self.random.integers(0, self.table.shape[1], (2, count))
        ids[:, -1], ids[:, count // 2] = ids[:, 0], self.table.shape[1] - 1  # one twice, and the last row of all
        self.data[:] = 0
        for c in range(2):
            for rank in range(4):
                request = c * CHANNEL + 8 + rank * (MAXIMUM + 8)
                self.words[request + 8 : request + 8 + count], self.words[request + 2] = ids[c], count
                self.words[request] = self.number
        until = time.monotonic() + wait
        while min(self.words[0], self.words[CHANNEL]) < self.number:
            if time.monotonic() > until or self.words[1] or self.words[CHANNEL + 1]:
                return False
        self.words[[c * CHANNEL + 9 + r * (MAXIMUM + 8) for c in range(2) for r in range(4)]] = self.number
        return all(np.array_equal(self.data[c, :count], self.table[c, ids[c]]) and not self.data[c, count:].any() for c in range(2))

    def close(self) -> None:
        self.reader.stop()
        del self.reader  # before its memory: closing it writes the stop words once more


COUNTS = (144, 24, 2048, 127, 128, 129, 1024, 1025, 144)


def test_rows_from_the_mapping(library: Path) -> None:
    with tempfile.TemporaryFile(dir=ROOT) as file:
        cards = Cards(file, library)
        assert cards.served(144)  # as before the switch
        cards.reader.map_tables()
        assert all(cards.served(n) for n in COUNTS)  # while the pages are entered, or behind it
        assert mapped(cards.reader) == WHOLE
        assert all(cards.served(n) for n in COUNTS)
        assert cards.reader.counts()[2] == 0 and cards.reader.error() == ""
        with pytest.raises(RuntimeError, match="mapped already"):
            cards.reader.map_tables()
        cards.close()


def one_page_out(file) -> None:
    page = (416 + (ROWS + ROWS // 2) * 144) // 4096 * 4096  # in the middle of the second table
    os.posix_fadvise(file.fileno(), page, 4096, os.POSIX_FADV_DONTNEED)


def test_a_table_that_is_not_in_memory_stays_there(library: Path) -> None:
    """The first table is, one page of the second is not: nothing is brought in for the mapping's sake, and rows are read by calls."""
    with tempfile.TemporaryFile(dir=ROOT) as file:
        cards = Cards(file, library)
        one_page_out(file)
        cards.reader.map_tables()
        assert mapped(cards.reader) == REFUSED
        assert all(cards.served(n) for n in COUNTS)
        cards.close()


BROKEN = {
    "the page's start for the table's": ("views_[channel].base + views_[channel].before;", "views_[channel].base;"),
    "table 0 for both": ("return views_[channel].base + views_[channel].before;", "return views_[0].base + views_[0].before;"),
    "the last batch is forgotten": ("if (i >= task.rows.size()) return;\n      const size_t n", "if (i + kBatch > task.rows.size()) return;\n      const size_t n"),
    "a batch counts as one": ("task.done.fetch_add(n, std::memory_order_release);", "task.done.fetch_add(1, std::memory_order_release);"),
    "one row less in a batch": ("std::memcpy(raw + rows[i].output * row_bytes_,\n                    table", "if (i + 1 < last) std::memcpy(raw + rows[i].output * row_bytes_,\n                    table"),
    "places by the order of the ids": ("std::memcpy(raw + rows[i].output * row_bytes_,\n                    table", "std::memcpy(raw + i * row_bytes_,\n                    table"),
}


def found(tmp_path: Path, change: tuple[str, str], shows: Callable[[Cards], bool]) -> bool:
    """Whether a build with this fault shows it. In a process of its own: some of them can never be stopped."""
    old, new = change
    text = SOURCE.with_suffix(".h").read_text()
    assert text.count(old) == 1
    (tmp_path / "engram_reader.h").write_text(text.replace(old, new))
    (tmp_path / "engram_reader.cpp").write_text(SOURCE.read_text())
    library = built(tmp_path / "engram_reader.cpp", tmp_path / "v41lk23_engram.so", 5000)
    with tempfile.TemporaryFile(dir=ROOT) as file:
        if not (child := os.fork()):
            seen = 2
            try:
                cards = Cards(file, library)  # a name: were it let go, closing its reader could wait for ever
                seen = int(shows(cards))
            finally:
                os._exit(seen)
        return {0: False, 1: True}[os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])]


@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_mapping_is_found(tmp_path: Path, name: str) -> None:
    def shows(cards: Cards) -> bool:
        cards.reader.map_tables()
        return mapped(cards.reader) == WHOLE and not all(cards.served(n, 0.5) for n in COUNTS)

    assert found(tmp_path, BROKEN[name], shows)


def test_a_mapping_that_reads_the_disk_is_found(tmp_path: Path) -> None:
    def shows(cards: Cards) -> bool:
        one_page_out(cards.file)
        cards.reader.map_tables()
        return mapped(cards.reader) != REFUSED

    assert found(tmp_path, ("return !(b & 1);", "return (void)b, false;"), shows)


def test_rows_errors_and_digest(library: Path) -> None:
    random = np.random.default_rng(1223)
    table = random.integers(0, 256, (2, ROWS, 144), dtype=np.uint8)
    data = np.zeros((2, MAXIMUM, 144), dtype=np.uint8)
    words = np.zeros(2 * CHANNEL + 8, dtype=np.uint64)
    words = words[(-words.ctypes.data % 64) // 8 :][: 2 * CHANNEL]
    with tempfile.TemporaryFile(dir=ROOT) as file:  # a disk: tmpfs cannot say what is in memory
        file.write(b"x" * 416 + table.tobytes())
        file.flush()
        tables = [EngramTable(file.fileno(), 416 + c * ROWS * 144, ROWS) for c in range(2)]
        reader = QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)

        def ask(channel: int, number: int, ids: np.ndarray) -> None:
            for rank in range(4):
                request = channel * CHANNEL + 8 + rank * (MAXIMUM + 8)
                words[request + 8 : request + 8 + len(ids)] = ids
                words[request + 2] = len(ids)
                words[request] = number

        for number, count in enumerate((144, 24, 2048, 144, 1024, 1025), start=1):
            ids = random.integers(0, ROWS, (2, count))
            ids[:, -1] = ids[:, 0]
            for c in range(2):
                ask(c, number, ids[c])
            until = time.monotonic() + 5
            while min(words[0], words[CHANNEL]) < number:
                assert time.monotonic() < until, reader.error()
            for c in range(2):
                assert np.array_equal(data[c, :count], table[c, ids[c]])
                assert words[c * CHANNEL + 2] == len(np.unique(ids[c])) and words[c * CHANNEL + 5] == count
                words[[c * CHANNEL + 9 + r * (MAXIMUM + 8) for r in range(4)]] = number
        assert reader.counts() == (8, 4, 0) and reader.error() == ""
        ask(1, 7, np.array([ROWS]))
        until = time.monotonic() + 5
        while not words[1]:
            assert time.monotonic() < until
        assert "outside table" in reader.error()
        reader.stop()
        del reader

        with pytest.raises(RuntimeError, match="geometry"):
            QuickEngramReader(data.ctypes.data, 10, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        library.with_suffix(".sha256").write_text("0" * 64)
        with pytest.raises(RuntimeError, match="digest"):
            QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        assert os.fstat(file.fileno()).st_size == 416 + table.nbytes


def test_the_chunks_reader_leaves_the_core_alone(library: Path, request: pytest.FixtureRequest) -> None:
    """Two seconds with nothing to do. (The rounds' reader takes a good part of a core on a free machine; how much, the output says.)"""
    library.with_suffix(".sha256").write_text(hashlib.sha256(library.read_bytes()).hexdigest())
    data, words = np.zeros((2, MAXIMUM, 144), dtype=np.uint8), np.zeros(2 * CHANNEL + 8, dtype=np.uint64)
    words = words[(-words.ctypes.data % 64) // 8 :][: 2 * CHANNEL]
    with tempfile.TemporaryFile(dir=ROOT) as file:
        file.write(b"x" * 2 * ROWS * 144)
        file.flush()
        tables = [EngramTable(file.fileno(), c * ROWS * 144, ROWS) for c in range(2)]
        reader = QuickEngramReader(data.ctypes.data, data.nbytes, words.ctypes.data, MAXIMUM, 144, tables, 10**10, library)
        begin = time.process_time()
        time.sleep(2)
        used = (time.process_time() - begin) / 2
        reader.stop()
        del reader  # before its memory: closing it writes the stop words once more (SharedEngramOwner.close keeps the same order)
    print(f"idle reader: {used:.3f} of a core")
    if "[chunks]" in request.node.name:
        assert used < 0.06


# -- why a reader refused ------------------------------------------------------
TOKENS = 64


@contextmanager
def opened(library: Path, monkeypatch: pytest.MonkeyPatch, for_chunks: bool):
    import fcntl

    from vllm.model_executor.layers import deepseek_v41_engram_io as io

    # Linux's own numbers (linux/fcntl.h), for a Python that was built without them.
    for name, value in dict(F_ADD_SEALS=1033, F_GET_SEALS=1034, F_SEAL_SEAL=1, F_SEAL_SHRINK=2, F_SEAL_GROW=4).items():
        if not hasattr(fcntl, name):
            monkeypatch.setattr(fcntl, name, value, raising=False)
    library.with_suffix(".sha256").write_text(hashlib.sha256(library.read_bytes()).hexdigest())
    monkeypatch.setenv("VLLM_V41_ENGRAM_QUICK", "1")
    layout = lambda m: (2 * (8 + 4 * (m + 8)), 8 + 4 * (m + 8), m + 8)  # noqa: E731
    monkeypatch.setattr(io, "_native", lambda: SimpleNamespace(shared_engram_control_layout=layout))
    monkeypatch.setattr(io, "QuickEngramReader", lambda *a: QuickEngramReader(*a[:7], library))
    with tempfile.NamedTemporaryFile(dir=ROOT) as file:
        file.write(bytes(2 * ROWS * 144))
        file.flush()
        specs = [io.EngramTableSpec(file.name, c * ROWS * 144, ROWS, "mxfp4") for c in range(2)]
        owner = io.SharedEngramOwner(specs, TOKENS, for_chunks=for_chunks)
        yield owner, "chunks" if for_chunks else "rounds"
        owner.close()


@pytest.fixture(params=[False, True], ids=["rounds", "chunks"])
def owner(library: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest):
    """The real owner of a reader (the first card's process) on a small table; the cards are played by the test."""
    with opened(library, monkeypatch, request.param) as pair:
        yield pair


@pytest.fixture
def said(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from vllm.model_executor.layers import v41_engram_reader

    lines: list[str] = []
    monkeypatch.setattr(v41_engram_reader.logger, "error", lambda text, *a: lines.append(text % a))
    return lines


def put(owner, table: int, request: int, asked: list[np.ndarray]) -> None:
    card_words = TOKENS * 24 + 8
    for card, ids in enumerate(asked):
        at = (table * (8 + 4 * card_words) + 8 + card * card_words) * 8
        struct.pack_into(f"={ids.size}q", owner.control.buffer, at + 64, *ids.ravel().tolist())
        struct.pack_into("=q", owner.control.buffer, at + 16, ids.size)
        struct.pack_into("=q", owner.control.buffer, at, request)


def test_a_refusal_says_what_each_card_asked_for(owner, said: list[str]) -> None:
    owner, name = owner
    ids = np.random.default_rng(5).integers(1000, ROWS, (16, 24))
    other = ids[:6].copy()
    other[4:] = ids[8:10]
    put(owner, 1, 1, [ids[:6], ids[:6], other, ids[2:8]])
    until = time.monotonic() + 5
    while len(said) < 11:
        assert time.monotonic() < until, said
        time.sleep(0.01)
    time.sleep(0.6)
    owner.close()  # said once, not again at the end
    assert len(said) == 11
    assert said[0] == f"Engram reader of the {name} refused: shared Engram ranks requested different rows"
    line = {int(m[1]): text for text in said if (m := re.search(r"table 1 card (\d)", text))}
    digest = [hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()[:16] for a in (ids[:6], ids[:6], other, ids[2:8])]
    for card in range(4):
        assert f"request 1, used 0, 144 rows (6 tokens), digest {digest[card]}," in line[card]
    assert line[1].endswith("as card 0") and "NOT" not in line[1]
    assert line[2].endswith("NOT as card 0: 2 of 6 tokens differ, first token 4")
    assert line[3].endswith("NOT as card 0: 6 of 6 tokens differ, first token 0; it starts 2 tokens behind card 0")
    spoken = set(re.findall(r"\d+", " ".join(re.sub(r"digest \w+", "", t) for t in said)))
    assert not spoken & {str(i) for i in ids.ravel()}, "ids are private"


def test_different_row_counts_are_said(owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(6).integers(1000, ROWS, (6, 24))
    put(owner, 0, 1, [ids, ids, ids, ids[:5]])
    until = time.monotonic() + 5
    while len(said) < 11:
        assert time.monotonic() < until, said
        time.sleep(0.01)
    line = next(t for t in said if "table 0 card 3" in t)
    assert "120 rows (5 tokens)" in line and "NOT as card 0: 0 of 5 tokens differ" in line


def test_a_reader_that_served_and_was_closed_says_nothing(owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(7).integers(0, ROWS, (6, 24))
    for table in range(2):
        put(owner, table, 1, [ids] * 4)
    until = time.monotonic() + 5
    while not struct.unpack_from("=q", owner.control.buffer, 0)[0]:
        assert time.monotonic() < until
    owner.close()
    assert said == []


# -- VLLM_V41_FOUR_ALIKE: the reader goes on -----------------------------------------------
def served(owner, table: int, request: int) -> None:
    """The four cards wait for a request, then say that they have used it."""
    card_words, until = TOKENS * 24 + 8, time.monotonic() + 5
    head = table * (8 + 4 * card_words)
    while struct.unpack_from("=q", owner.control.buffer, head * 8)[0] < request:
        assert time.monotonic() < until and not struct.unpack_from("=q", owner.control.buffer, (head + 1) * 8)[0]
    for card in range(4):
        struct.pack_into("=q", owner.control.buffer, (head + 8 + card * card_words + 1) * 8, request)


@pytest.fixture
def records(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("VLLM_V41_FOUR_ALIKE", str(tmp_path))
    return tmp_path


def test_with_the_witness_all_cards_get_the_first_cards_rows(records: Path, owner, said: list[str]) -> None:
    owner, name = owner
    random = np.random.default_rng(11)
    first, later = random.integers(1000, ROWS, (2, 6, 24))
    other = first.copy()
    other[:4] = random.integers(1000, ROWS, (4, 24))  # one other token reaches the rows of four
    put(owner, 1, 1, [first] * 4)
    served(owner, 1, 1)
    put(owner, 1, 2, [first, other, first, first])
    served(owner, 1, 2)
    put(owner, 1, 3, [later, later, other, later])  # a second difference does not take the first one's place
    served(owner, 1, 3)
    until = time.monotonic() + 5
    while not (records / "HALT").exists():
        assert time.monotonic() < until
        time.sleep(0.01)
    time.sleep(0.6)
    owner.close()
    assert said == [] and (records / "HALT").read_text().count("\n") == 1
    record = json.loads((records / f"four-alike-reader-{name}.json").read_text())
    line = {int(m[1]): t for t in record["asked"] if (m := re.search(r"table 1 card (\d)", t))}
    assert all("request 2, used 1, 144 rows (6 tokens)" in t for t in line.values())
    assert line[1].endswith("NOT as card 0: 4 of 6 tokens differ, first token 0")  # word for word the print of 2026-12-24T16:10:34Z
    assert line[2].endswith("as card 0") and "NOT" not in line[2] + line[3]


def test_with_the_witness_another_number_of_rows_is_still_refused(records: Path, owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(12).integers(1000, ROWS, (6, 24))
    put(owner, 0, 1, [ids, ids, ids, ids[:5]])
    until = time.monotonic() + 5
    while len(said) < 11:
        assert time.monotonic() < until, said
        time.sleep(0.01)
    assert "refused" in said[0]


def test_alike_the_witness_writes_nothing(records: Path, owner, said: list[str]) -> None:
    owner, _ = owner
    ids = np.random.default_rng(13).integers(1000, ROWS, (6, 24))
    for request in (1, 2, 3):
        put(owner, 0, request, [ids] * 4)
        served(owner, 0, request)
    owner.close()
    assert said == [] and not list(records.iterdir())


# -- VLLM_V41_ENGRAM_MAPPED in the owner ---------------------------------------------------
@pytest.fixture
def told(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    from vllm.model_executor.layers import v41_engram_reader

    lines: list[str] = []
    monkeypatch.setenv("VLLM_V41_ENGRAM_MAPPED", "1")
    monkeypatch.setattr(v41_engram_reader.logger, "info", lambda text, *a: lines.append(text % a))
    return lines


def test_the_owner_maps_its_tables_and_says_so(told: list[str], owner) -> None:
    owner, name = owner
    until = time.monotonic() + 5
    while not (line := [t for t in told if "ENGRAM_MAPPED" in t]):
        assert time.monotonic() < until, told
        time.sleep(0.01)
    assert line[0].startswith(f"VLLM_V41_ENGRAM_MAPPED=1 active: the tables of the {name}' reader are mapped, after ")
    ids = np.random.default_rng(14).integers(1000, ROWS, (6, 24))
    put(owner, 1, 1, [ids] * 4)
    served(owner, 1, 1)
    time.sleep(0.6)
    assert len([t for t in told if "ENGRAM_MAPPED" in t]) == 1


@pytest.mark.parametrize(
    ("name", "old", "new", "why"),
    [
        ("engram_reader.h", "info.st_uid != geteuid()", "info.st_uid == geteuid()", "the Engram table is another user's file"),
        ("engram_reader.h", "if (at == MAP_FAILED)", "if (c)", "the Engram table cannot be mapped"),
        ("engram_reader.cpp", "v41lk23_engram_map(", "v41lk23_engram_another(", "undefined symbol: v41lk23_engram_map"),
    ],
    ids=["another user's", "no room", "older library"],
)
def test_a_refused_mapping_does_not_stop_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, said: list[str], name: str, old: str, new: str, why: str
) -> None:
    for file in (SOURCE, SOURCE.with_suffix(".h")):
        text = file.read_text()
        assert file.name != name or text.count(old) == 1
        (tmp_path / file.name).write_text(text.replace(old, new) if file.name == name else text)
    monkeypatch.setenv("VLLM_V41_ENGRAM_MAPPED", "1")
    with opened(built(tmp_path / SOURCE.name, tmp_path / "v41lk23_engram.so", 5000), monkeypatch, False) as (owner, _):
        ids = np.random.default_rng(14).integers(1000, ROWS, (6, 24))
        for request in (1, 2):
            put(owner, 1, request, [ids] * 4)
            served(owner, 1, request)
    assert len(said) == 1 and said[0].startswith("VLLM_V41_ENGRAM_MAPPED refused: ") and why in said[0] and "read by calls" in said[0]


def test_without_the_quick_reader_the_mapping_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm.model_executor.layers import deepseek_v41_engram_io as io

    monkeypatch.setenv("VLLM_V41_ENGRAM_MAPPED", "1")
    monkeypatch.setenv("VLLM_V41_ENGRAM_QUICK", "0")
    with pytest.raises(ValueError, match="needs VLLM_V41_ENGRAM_QUICK"):
        io.SharedEngramOwner([], TOKENS)
