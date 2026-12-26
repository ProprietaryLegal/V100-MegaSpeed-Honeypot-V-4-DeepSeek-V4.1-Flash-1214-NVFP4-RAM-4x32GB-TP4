# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ROWS_ONE: which steps of an index layer take the warp-a-row kernels and what reaches their library. No card;
the bytes were compared on SM70."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm.models.deepseek_v41 import kv_store, model, rows_one


@pytest.fixture
def seen(monkeypatch):
    calls = []

    def entry(name):
        return lambda *given: calls.append((name, *given)) or 0

    monkeypatch.setattr(rows_one, "ON", True)
    monkeypatch.setattr(rows_one, "_library", lambda: NS(v41pf25_ask=entry("ask"), v41pf25_keep=entry("keep")))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: NS(cuda_stream=99))
    return calls


def indexer(rows, made):
    i = object.__new__(model.V41Indexer)
    torch.nn.Module.__init__(i)
    i.heads = 8
    i.wq_b = lambda qr: made
    i.weights_proj = lambda x: torch.zeros(rows, 8).half()
    return i


def search(monkeypatch, rows, angles):
    """V41Indexer.forward up to the selection: the query it asks with."""
    asked = []
    monkeypatch.setattr(model, "select_packed_positions", lambda query, *a, **k: asked.append(query))
    monkeypatch.setattr(model, "turn", lambda x, a: x.add_(1))
    monkeypatch.setattr(model, "attention_qdq", lambda x, **k: x.mul_(2))
    made = torch.ones(rows, 1024).half()
    store = NS(index={8: None})
    indexer(rows, made)(torch.zeros(rows, 4), None, torch.arange(rows), None, None, None, 2, store=store, source=8, angles=angles)
    return made, asked[0]


@pytest.mark.parametrize("rows", [16, 893, 4096])
def test_a_prompts_query_is_one_launch_over_itself(seen, monkeypatch, rows):
    angles = torch.zeros(4096, 64)
    made, query = search(monkeypatch, rows, angles)
    assert seen == [("ask", made.data_ptr(), angles.data_ptr(), made.data_ptr(), rows, 8, 99)]
    assert query.shape == (rows, 8, 128) and query.data_ptr() == made.data_ptr() and bool((query == 1).all())


@pytest.mark.parametrize("rows,on", [(6, True), (15, True), (893, False)])
def test_a_round_and_the_switch_off_keep_todays_way(seen, monkeypatch, rows, on):
    monkeypatch.setattr(rows_one, "ON", on)
    _, query = search(monkeypatch, rows, torch.zeros(4096, 64))
    assert not seen and bool((query == 4).all())


def store(ring, ratio, rank):
    return NS(
        hot={2: torch.zeros(ring, 288, dtype=torch.uint8)}, host={2: torch.zeros(9000, 288, dtype=torch.uint8)}, hot_rows={2: ring}, sources={2: ratio}, rank=rank
    )  # fmt: skip


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("rows,ratio,ring,host_rows,new", [(893, 2, 4096, True, True), (4092, 1, 4092, True, True), (15, 1, 4096, True, False), (893, 1, 512, True, False), (893, 1, 4096, False, False)])  # fmt: skip
def test_a_prompts_rows_are_packed_by_a_warp_a_row(seen, monkeypatch, rank, rows, ratio, ring, host_rows, new):
    before = []

    class Old:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *a, **k: before.append((self.name, grid, k.get("WRITE_HOST")))

    monkeypatch.setattr(kv_store, "_insert_c", Old("insert"))
    monkeypatch.setattr(kv_store, "_host_c", Old("host"))
    monkeypatch.setattr(kv_store, "_HOST_ROWS", host_rows)
    s, x, pos, valid = store(ring, ratio, rank), torch.zeros(rows, 512).half(), torch.arange(rows), torch.ones(rows, dtype=torch.bool)
    kv_store.V41PackedKV.insert_compressed(s, 2, x, pos, valid)
    copied = host_rows and rows <= ring * ratio
    host = [("host", (rows,), None)] if copied and rank == 0 else []
    if new:
        assert seen == [("keep", x.data_ptr(), pos.data_ptr(), valid.data_ptr(), s.hot[2].data_ptr(), rows, ring, ratio, 99)] and before == host
    else:
        assert not seen and before == [("insert", (rows, 32), rank == 0 and not copied), *host]


@pytest.mark.parametrize("wrong", ["positions", "valid", "hot", "ratio", "ring"])
def test_a_wrong_buffer_stops(seen, wrong):
    given = dict(values=torch.zeros(64, 512).half(), positions=torch.arange(64), valid=torch.ones(64, dtype=torch.bool), hot=torch.zeros(64, 288, dtype=torch.uint8), ratio=1)
    given |= {
        "positions": {"positions": torch.arange(64, dtype=torch.int32)}, "valid": {"valid": torch.ones(63, dtype=torch.bool)},
        "hot": {"hot": torch.zeros(64, 256, dtype=torch.uint8)}, "ratio": {"ratio": 4}, "ring": {"hot": torch.zeros(63, 288, dtype=torch.uint8)},
    }[wrong]  # fmt: skip
    with pytest.raises(ValueError, match="VLLM_V41_ROWS_ONE"):
        rows_one.keep(**given)
    assert not seen


def test_too_few_angles_and_a_failed_launch_stop(seen, monkeypatch):
    with pytest.raises(ValueError, match="63 rows of angles for 64 rows"):
        rows_one.ask(torch.zeros(64, 8, 128).half(), torch.zeros(63, 64))
    monkeypatch.setattr(rows_one, "_library", lambda: NS(v41pf25_ask=lambda *a: 1))
    with pytest.raises(RuntimeError, match="v41pf25_ask failed with CUDA 1"):
        rows_one.ask(torch.zeros(64, 8, 128).half(), torch.zeros(64, 64))


def test_a_library_that_is_not_the_named_one_is_refused(monkeypatch, tmp_path):
    lib = tmp_path / "v41pf25_rows.so"
    lib.write_bytes(b"other")
    lib.with_suffix(".sha256").write_text("0" * 64)
    monkeypatch.setattr(rows_one, "_LIBRARY", lib)
    rows_one._library.cache_clear()
    with pytest.raises(RuntimeError, match="not the library"):
        rows_one._library()
