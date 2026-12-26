# SPDX-License-Identifier: Apache-2.0
"""The account of a card's memory: every storage once, under its owner's name, and what is left over is said."""

from functools import partial

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.experts.v41ram import account

CPU = torch.device("cpu")
M = account.MIB


def block(mib: float) -> torch.Tensor:
    return torch.empty(int(mib * M), dtype=torch.uint8)


class Bank:
    __slots__ = ("codes", "scales")

    def __init__(self) -> None:
        self.codes, self.scales = block(4), (block(1), block(1))


class Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(block(2).float()[:10], requires_grad=False)
        self.bank = Bank()


def test_every_storage_once():
    layers = nn.ModuleList([Layer(), Layer()])
    shared = block(8)
    layers[0].view = shared[M:]
    late = {"again": shared, "work": partial(print, block(3)), "me": None}
    late["me"] = late
    found = account.owned([("model", layers), ("late", late)], CPU)
    assert found == {
        "model.*.weight": 2 * 8 * M,  # the whole storage behind a view of ten numbers
        "model.*.view": 8 * M, "model.*.bank.codes": 8 * M, "model.*.bank.scales[*]": 4 * M, "late[work][*]": 3 * M,
    }  # fmt: skip
    said = account.lines(found, allocated=50 * M, reserved=60 * M, used=70 * M, mapped={"the pool": 6 * M})
    assert [float(line.split()[0]) for line in said] == [16, 8, 8, 4, 3, 0, 11, 10, 6, 4, 70]
    not_shared = account.owned([("model", layers), ("late", late)], CPU, lambda at: at != shared.untyped_storage().data_ptr())
    assert not_shared == {name: size for name, size in found.items() if name != "model.*.view"}  # a look at somebody else's memory


def test_another_device_is_not_this_card():
    assert account.owned([("a", torch.empty(9, device="meta"))], CPU) == {}


def test_half_empty_segments_and_who_keeps_them():
    """The form of torch.cuda.memory_snapshot()."""

    def live(mib, *lines):
        return {"size": int(mib * M), "state": "active_allocated", "frames": [{"filename": f"/somewhere/vllm/{f}", "line": n, "name": "make"} for f, n in lines]}

    def free(mib):
        return {"size": int(mib * M), "state": "inactive"}

    def segment(*blocks, pool=(0, 0)):
        used = sum(b["size"] for b in blocks if b["state"] != "inactive")
        return {"segment_type": "large", "total_size": sum(b["size"] for b in blocks), "allocated_size": used, "segment_pool_id": pool, "blocks": list(blocks)}

    segments = [segment(live(64, ("a.py", 3)), free(16)), segment(live(19), free(1)), segment(free(45), live(65, ("b.py", 7), ("c.py", 9))), segment(free(20), pool=(0, 2))]
    assert [line.split() for line in account.holes(segments)] == [
        "45.0 MiB free in a segment of 110".split(), "65.0 MiB made at b.py:7 make < c.py:9 make".split(),
        "20.0 MiB free in a segment of 20, a graph's".split(),
        "16.0 MiB free in a segment of 80".split(), "64.0 MiB made at a.py:3 make".split(),
    ]  # fmt: skip
