# SPDX-License-Identifier: Apache-2.0
"""experts/v41ram/store.py without a card: a worker finds its own quarter of the file, and a file that is no store is refused.

What is right comes from mailbox.h and store.h: a small program compiled against them writes the file. The bytes of a real store are compared
with the engine's own loader by csrc/v41ram/check_store.py, the copies to a card by measure_store.py.
"""

import ctypes
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vllm.model_executor.layers.fused_moe.experts.v41ram import store as v41store
from vllm.model_executor.layers.fused_moe.experts.v41ram.stream import Copy, runs

CSRC = Path(__file__).resolve().parents[3] / "csrc" / "v41ram"
CHOSEN = ((0, 0), (0, 383), (17, 5), (39, 383))  # layer, expert
WRITER = """
#include <cstdio>
#include "store.h"
using namespace v41ram;
int main(int, char** argv) {  // a file with holes: of every chosen record the first and the last 8 bytes, both factors, the seal
  std::FILE* f = std::fopen(argv[1], "wb");
  const auto put = [&](size_t at, const void* from, size_t n) { return std::fseek(f, long(at), SEEK_SET) == 0 && std::fwrite(from, n, 1, f) == 1; };
  bool good = true;
  const int chosen[][2] = {{0, 0}, {0, 383}, {17, 5}, {39, 383}};
  for (const auto& [layer, expert] : chosen)
    for (int card = 0; card < kCards; ++card) {
      const uint64_t name = 1 + expert + 1000 * (card + 10 * layer), end = ~name;
      const float factors[2] = {float(name), float(name) / 2};
      good &= put(record_at(layer, card, expert), &name, 8) && put(record_at(layer, card, expert) + kRecord - 8, &end, 8);
      good &= put(kStoreBytes + sizeof(float) * 2 * (expert + size_t(kExperts) * (card + kCards * layer)), factors, sizeof factors);
    }
  Seal seal{kMagic, kStoreVersion, std::strtoull(argv[2], nullptr, 0), {}};
  for (char& c : seal.pack) c = 'a';
  return good && put(kSealAt, &seal, sizeof seal) && std::fclose(f) == 0 ? 0 : 1;
}
"""


@pytest.fixture(scope="module")
def write(tmp_path_factory):
    folder = tmp_path_factory.mktemp("writer")
    (folder / "writer.cpp").write_text("#include <cstdlib>\n" + WRITER)
    subprocess.run(["g++", "-std=c++20", "-O1", f"-I{CSRC}", "-o", folder / "writer", folder / "writer.cpp"], check=True)

    def made(where: Path, layers: int = 2**40 - 1) -> Path:
        subprocess.run([folder / "writer", where / "store", str(layers)], check=True)
        return where

    return made


@pytest.mark.parametrize("card", range(4))
def test_a_worker_finds_its_own_quarter(write, tmp_path, card):
    store = v41store.Store(write(tmp_path), card, register=False)
    assert store.layers == tuple(range(40)) and store.seal.pack == b"a" * 64
    for layer, expert in CHOSEN:
        name = 1 + expert + 1000 * (card + 10 * layer)
        record = store.records[layer, expert]
        assert record.ctypes.data == store.address(layer, expert) and record.shape == (4_538_368,)
        assert record[:8].tobytes() == name.to_bytes(8, "little") and record[-8:].tobytes() == (2**64 - 1 - name).to_bytes(8, "little")
        assert store.factors[layer, expert].tolist() == [name, name / 2]
    assert store.address(3, 7) - store.address(3, 6) == 4_538_368 and store.address(3, 0) % 4096 == 0
    with pytest.raises(ValueError, match="read-only"):
        store.records[0, 0, 0] = 1


def test_what_is_not_there_has_no_address(write, tmp_path):
    store = v41store.Store(write(tmp_path, 1 << 0 | 1 << 17), 0, register=False)
    assert store.layers == (0, 17)
    for layer, expert in ((1, 0), (39, 0), (17, 384), (17, -1)):
        with pytest.raises(ValueError, match="no expert"):
            store.address(layer, expert)


def test_a_file_that_is_no_store_is_refused(write, tmp_path):
    path = write(tmp_path) / "store"
    with pytest.raises(ValueError, match="4 cards"):
        v41store.Store(tmp_path, 4, register=False)
    seal = np.memmap(path, np.uint8, mode="r+", offset=path.stat().st_size - 80)
    seal[4] ^= 1  # the version
    seal.flush()
    with pytest.raises(ValueError, match="of version 2, this server reads version 3"):
        v41store.Store(tmp_path, 0, register=False)
    with path.open("r+b") as f:
        f.truncate(path.stat().st_size - 80)
    with pytest.raises(ValueError, match="not a whole store"):
        v41store.Store(tmp_path, 0, register=False)


class Driver:
    """cudaHostRegister and its opposite as the runtime has them: whole pages, no page twice."""

    def __init__(self, refuse: int = -1) -> None:
        self.pieces, self.calls, self.refuse = {}, 0, refuse

    def cudaHostRegister(self, host, size, flags) -> int:
        at, size = host.value, size.value
        self.calls += 1
        if self.calls == self.refuse:
            return 304
        assert at % 4096 == size % 4096 == 0 and flags == 1 | 2 | 8
        assert all(at + size <= a or a + s <= at for a, s in self.pieces.items())
        self.pieces[at] = size
        return 0

    def cudaHostGetDevicePointer(self, seen, host, flags) -> int:
        ctypes.cast(seen, ctypes.POINTER(ctypes.c_void_p))[0] = host.value
        return 0

    def cudaHostUnregister(self, host) -> int:
        return 0 if self.pieces.pop(host.value, None) else 1


@pytest.fixture
def driver(monkeypatch):
    made = Driver()
    monkeypatch.setattr(v41store, "CudaRTLibrary", lambda: SimpleNamespace(lib=made))
    monkeypatch.setattr(v41store.torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(v41store.torch.cuda, "set_device", lambda device: None)
    return made


def test_a_cards_quarter_is_registered_in_small_pieces_and_given_back(write, tmp_path, driver):
    store = v41store.Store(write(tmp_path, 1 << 0 | 1 << 17), 2)
    store.registered.result(60)
    assert max(driver.pieces.values()) <= 1 << 30  # what other programs on the same machine can live with
    for layer in (0, 17):  # every byte of the quarter, and nothing else
        first, end = store.address(layer, 0), store.address(layer, 383) + 4_538_368
        mine = sorted((a, s) for a, s in driver.pieces.items() if first <= a < end)
        assert mine[0][0] == first and all(a + s == b for (a, s), (b, _) in zip(mine, mine[1:])) and sum(mine[-1]) == end
    assert sum(driver.pieces.values()) == 2 * 384 * 4_538_368
    # every copy the server makes lies in one of them
    for run in runs([Copy(17, e, e) for e in range(384)], 8):
        at, size = store.address(17, run.first.expert), run.records * 4_538_368
        assert any(a <= at and at + size <= a + s for a, s in driver.pieces.items())
    store.give_back()
    assert not driver.pieces


def test_a_worker_that_ends_early_does_not_register_the_rest(write, tmp_path, driver, monkeypatch):
    monkeypatch.setattr(v41store, "_REST", 0.05)
    store = v41store.Store(write(tmp_path), 0)
    store.give_back()
    assert not driver.pieces and driver.calls < 20


def test_a_refusal_reaches_whoever_waits(write, tmp_path, driver):
    driver.refuse = 3
    store = v41store.Store(write(tmp_path, 1), 0)
    with pytest.raises(RuntimeError, match="from expert 128 on failed with CUDA 304"):
        store.registered.result(60)
