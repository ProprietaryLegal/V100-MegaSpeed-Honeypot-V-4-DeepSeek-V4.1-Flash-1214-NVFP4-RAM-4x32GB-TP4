# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_AUDIT without a card: a place that holds something else is found and named, and a worker answers every word once."""

import numpy as np
import pytest
import torch

from vllm.model_executor.layers.fused_moe.experts.v41ram import config
from vllm.model_executor.layers.fused_moe.experts.v41ram.audit import Audit, Found, compare
from vllm.model_executor.layers.fused_moe.experts.v41ram.layout import EXPERTS, LAYERS

COUNT, BYTES = 900, 64


def card() -> tuple[np.ndarray, torch.Tensor, np.ndarray]:
    """700 experts in a pool of 900 places, each where the table says."""
    rng = np.random.default_rng(5)
    records = rng.integers(0, 256, (LAYERS, EXPERTS, BYTES), np.uint8)
    records.flags.writeable = False
    table = np.full(LAYERS * EXPERTS, COUNT, np.int32)
    held = rng.choice(LAYERS * EXPERTS, 700, replace=False)
    table[held] = rng.permutation(COUNT)[:700]
    places = torch.from_numpy(rng.integers(0, 256, (COUNT, BYTES), np.uint8))
    places[torch.from_numpy(table[held]).long()] = torch.from_numpy(records.reshape(-1, BYTES)[held].copy())
    return table.reshape(LAYERS, EXPERTS), places, records


def test_a_right_pool_is_right():
    table, places, records = card()
    assert compare(table, COUNT, places, records) == Found(700, ())


def test_every_kind_of_wrong_place_is_named():
    table, places, records = card()
    held = [tuple(at) for at in np.argwhere(table != COUNT).tolist()]
    one, two, bit, old = held[3], held[250], held[400], held[699]
    places[[int(table[one]), int(table[two])]] = places[[int(table[two]), int(table[one])]]  # two that changed places without the table
    places[int(table[bit]), BYTES - 1] ^= 1  # one bit, the last byte
    places[int(table[old])] = 0  # memory that the driver mapped anew
    found = compare(table, COUNT, places, records)
    assert found.compared == 700 and set(found.wrong) == {(*at, int(table[at])) for at in (one, two, bit, old)}


def test_a_place_for_two_experts_is_refused():
    table, places, records = card()
    first, second = np.argwhere(table != COUNT)[:2]
    table[tuple(second)] = table[tuple(first)]
    with pytest.raises(RuntimeError, match="one place for two"):
        compare(table, COUNT, places, records)


def test_a_worker_answers_every_word_once(tmp_path):
    file, looks = tmp_path / "audit", []

    def look() -> Found:
        looks.append(1)
        return Found(6_149, () if len(looks) < 2 else ((3, 17, 401),))

    file.write_text("asked of the server before")
    worker = Audit(file, 2, look)
    worker.begin()
    assert not looks
    file.write_text("a\n")
    worker.begin()
    worker.begin()
    assert len(looks) == 1 and (tmp_path / "audit.2").read_text() == "a 6149 0 []\n"
    file.write_text("b")
    worker.begin()
    assert (tmp_path / "audit.2").read_text() == "b 6149 1 [(3, 17, 401)]\n"
    file.unlink()
    worker.begin()
    assert len(looks) == 2 and sorted(p.name for p in tmp_path.iterdir()) == ["audit.2"]


def test_the_two_files_for_tests(tmp_path):
    on = {"VLLM_V41_RAM_PLACES": "3840", "VLLM_V41_RAM_MISS": "ask", "VLLM_V41_RAM_DIR": str(tmp_path)}
    assert (config.parse(on).audit, config.parse(on).bare) == (None, None)
    said = config.parse({**on, "VLLM_V41_RAM_AUDIT": str(tmp_path / "a"), "VLLM_V41_RAM_BARE": str(tmp_path / "b")})
    assert (said.audit, said.bare) == (tmp_path / "a", tmp_path / "b")
    fetch = {"VLLM_V41_RAM_MISS": "fetch", "VLLM_V41_RAM_LIBS": str(tmp_path), "VLLM_DISABLE_SHARED_EXPERTS_STREAM": "1"}
    for wrong in ({"VLLM_V41_RAM_AUDIT": "a"}, {"VLLM_V41_RAM_BARE": "/no/such/folder/b"}, {**fetch, "VLLM_V41_RAM_BARE": str(tmp_path / "b")}):
        with pytest.raises(ValueError, match="MISS=ask"):
            config.parse({**on, **wrong})
