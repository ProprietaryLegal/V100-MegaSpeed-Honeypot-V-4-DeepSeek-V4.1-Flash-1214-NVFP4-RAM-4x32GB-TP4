# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_BLOCKS_I32: a new request's block numbers as arrays. The expected values are the lists' own (get_block_ids, and the
numbers a worker staged from them), never the new code's. Three builds broken on purpose must be seen."""

import pickle
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm import envs
from vllm.v1.core import kv_cache_manager as manager
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor


def switch(monkeypatch, on: bool) -> None:
    monkeypatch.setenv("VLLM_V41_BLOCKS_I32", "1" if on else "0")
    envs.disable_envs_cache() if hasattr(envs, "disable_envs_cache") else None
    assert envs.VLLM_V41_BLOCKS_I32 is on


def groups_of(rng: random.Random, null: KVCacheBlock) -> tuple:
    """What a chat's window holds: the null block in front, live blocks behind; and what it could hold besides."""
    live = [KVCacheBlock(block_id=i) for i in rng.sample(range(1, 14000), 90)]
    gone, kept = rng.choice([0, 1, 15, 8000, 25000]), rng.randrange(0, 80)
    front = [null] * gone + live[:kept]
    between = list(front)
    for _ in range(3):
        between.insert(rng.randrange(len(between) + 1), null)
    behind = live[:kept] + [null] * 5
    return front, between, behind, [], (), [null], tuple(front)


def differ(make=None) -> int:
    rng = random.Random(1225)
    null = KVCacheBlock(block_id=7, is_null=True)  # the number is asked for, not assumed
    wrong = 0
    for _ in range(60):
        blocks = KVCacheBlocks(groups_of(rng, null))
        arrays = pickle.loads(pickle.dumps(blocks.get_block_arrays()))
        for ids, got in zip(blocks.get_block_ids(), arrays, strict=True):
            assert got.dtype == np.int32 and got.ndim == 1
            wrong += got.tolist() != ids
    return wrong


def test_the_same_numbers():
    assert differ() == 0


def test_broken_builds_are_seen(monkeypatch):
    def no_look_behind(group):
        gone = group.count(group[0]) if group and group[0].is_null else 0
        return np.array([7] * gone + [b.block_id for b in group[gone:]], dtype=np.int32)

    def number_assumed(group):
        return np.array([0 if b.is_null else b.block_id for b in group], dtype=np.int32)

    def one_short(group):
        ids = np.array([b.block_id for b in group], dtype=np.int32)
        ids[-1:] = 0
        return ids

    for broken in (no_look_behind, number_assumed, one_short):
        monkeypatch.setattr(manager, "_block_array", broken)
        assert differ() > 0, broken.__name__


def tables(per: int) -> BlockTables:
    t = BlockTables.__new__(BlockTables)
    t.num_kv_cache_groups, t.blocks_per_kv_block = 1, [per]
    staged = StagedWriteTensor.__new__(StagedWriteTensor)
    staged.dtype = torch.int32
    staged._staged_write_indices, staged._staged_write_starts, staged._staged_write_contents = [], [], []
    staged._staged_write_cu_lens, staged._staged_write_arrays = [], []
    t.block_tables, t.num_blocks = [staged], SimpleNamespace(np=np.zeros((1, 4), dtype=np.int32))
    return t


def staged_by(t: BlockTables, step) -> tuple:
    for row, ids, overwrite in step:
        t.append_block_ids(row, (ids,), overwrite)
    s = t.block_tables[0]
    numbers = [int(x) for a in s._staged_write_arrays for x in a] + [int(x) for x in s._staged_write_contents]
    return s._staged_write_indices, [int(x) for x in s._staged_write_starts], s._staged_write_cu_lens, numbers, t.num_blocks.np.tolist()


@pytest.mark.parametrize("per", [1, 4])
def test_a_worker_stages_the_same_writes(monkeypatch, per):
    """A step may begin one request (an array) and give another one its next blocks (a list)."""
    new = [0] * 900 + [5, 6, 9]
    lists = [(2, new, True), (1, [11, 12], False), (2, [], False), (1, [13], False)]
    switch(monkeypatch, False)
    before = staged_by(tables(per), lists)
    switch(monkeypatch, True)
    arrays = [(2, np.array(new, dtype=np.int32), True), *lists[1:]]
    assert staged_by(tables(per), arrays) == before
    assert staged_by(tables(per), lists) == before  # the warm-up's own requests are lists


def test_a_list_beside_an_array_is_refused_without_the_switch(monkeypatch):
    switch(monkeypatch, False)
    with pytest.raises(RuntimeError, match="after an array|after list"):
        t = tables(1)
        t.append_block_ids(0, ([1, 2],), True)
        t.append_block_ids(1, (np.array([3], dtype=np.int32),), True)


def test_the_scheduler_sends_arrays_only_with_the_switch(monkeypatch):
    """The one call site, over the engine's own scheduler."""
    from tests.v1.core.utils import create_requests, create_scheduler

    sent = []
    for on in (False, True):
        switch(monkeypatch, on)
        scheduler = create_scheduler(max_num_batched_tokens=400, max_num_seqs=4)
        scheduler.use_v2_model_runner = True
        for request in create_requests(num_requests=3, num_tokens=50, max_tokens=4, req_ids=["a", "b", "c"]):
            scheduler.add_request(request)
        out = scheduler.schedule()
        sent.append([[list(map(int, g)) for g in r.block_ids] for r in out.scheduled_new_reqs])
        kinds = {type(g) for r in out.scheduled_new_reqs for g in r.block_ids}
        assert kinds == ({np.ndarray} if on else {list})
    assert sent[0] == sent[1] and len(sent[0]) == 3 and all(any(g) for r in sent[0] for g in r)
