# SPDX-License-Identifier: Apache-2.0
"""What a card's memory is used for at the end of the start: every place for an expert is worth a part of a round, so nothing may lie there unnamed.

Every tensor on the card is looked for from the objects that own it and counted once, under the first name that leads there. What PyTorch has given
out beyond them, its free blocks and what lies outside it (the pool of experts, the chats' pages, the context, NCCL) are named as such.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

import torch
from torch import nn

from .lent import made

MIB = 1 << 20
_PLAIN = (str, bytes, bytearray, int, float, complex, bool, type(None), type)


def _children(name: str, thing: object) -> Iterator[tuple[str, object]]:
    if isinstance(thing, nn.Module):
        yield from ((f"{name}.{k}", v) for k, v in (*thing._parameters.items(), *thing._buffers.items(), *thing._modules.items()))
    if isinstance(thing, Mapping):
        yield from ((f"{name}[{k}]" if isinstance(k, str | int) else name, v) for k, v in list(thing.items()))
        return
    if isinstance(thing, list | tuple | set | frozenset | deque):
        yield from ((f"{name}[{i}]", v) for i, v in enumerate(list(thing)))
        return
    if callable(func := getattr(thing, "func", None)) and hasattr(thing, "args"):  # functools.partial
        yield from ((name, v) for v in (func, thing.args, thing.keywords))  # type: ignore[attr-defined]
        return
    if not type(thing).__module__.startswith(("vllm", "tests", "test_", "__main__")):
        return
    for klass in type(thing).__mro__:
        slots = klass.__dict__.get("__slots__", ())
        for slot in (slots,) if isinstance(slots, str) else slots:
            if hasattr(thing, slot):
                yield f"{name}.{slot}", getattr(thing, slot)
    yield from ((f"{name}.{k}", v) for k, v in list(getattr(thing, "__dict__", {}).items()) if k not in ("_parameters", "_buffers", "_modules"))


def owned(roots: Iterable[tuple[str, object]], device: torch.device, torchs: Callable[[int], bool] = lambda at: True) -> dict[str, int]:
    """Bytes by name; the first root that leads to a storage has it. Names without numbers: forty layers are one line. ``torchs``: whether
    PyTorch gave out the memory at an address; a tensor may also be a look at somebody else's, which is counted there."""
    found: Counter[str] = Counter()
    for name, _, size in placed(roots, device, torchs):
        found[re.sub(r"\d+", "*", name)] += size
    return dict(found)


def placed(roots: Iterable[tuple[str, object]], device: torch.device, torchs: Callable[[int], bool] = lambda at: True) -> list[tuple[str, int, int]]:
    """Every storage once: its name, where it lies, its bytes."""
    found: list[tuple[str, int, int]] = []
    storages: set[int] = set()
    seen: set[int] = set()
    kept: list[object] = []  # so that no id is given out twice while we look
    for root in roots:
        line = deque([root])
        while line:
            name, thing = line.popleft()
            if isinstance(thing, torch.Tensor):
                if thing.device == device and (at := thing.untyped_storage()).data_ptr() not in storages and torchs(at.data_ptr()):
                    storages.add(at.data_ptr())
                    found.append((name, at.data_ptr(), at.nbytes()))
                continue
            if isinstance(thing, _PLAIN) or id(thing) in seen:
                continue
            seen.add(id(thing))
            kept.append(thing)
            line.extend(_children(name, thing))
    return found


def lines(found: Mapping[str, int], *, allocated: int, reserved: int, used: int, mapped: Mapping[str, int], least: int = MIB) -> list[str]:
    """The largest first. The parts add up to ``used``, what the driver says the card holds. ``mapped``: what lies outside PyTorch and is known."""
    small = sum(size for size in found.values() if size < least)
    rows = sorted(((size, name) for name, size in found.items() if size >= least), reverse=True)
    rows += [
        (small, f"tensors under {least // MIB} MiB each"),
        (allocated - sum(found.values()), "given out by PyTorch, owner not found"),
        (reserved - allocated, "PyTorch's free blocks"),
        *((size, name) for name, size in mapped.items()),
        (used - reserved - sum(mapped.values()), "outside PyTorch: context, programs, NCCL, mailboxes, and chat pages that are not named above"),
        (used, "in all"),
    ]
    return [f"{size / MIB:10.1f} MiB  {name}" for size, name in rows]


def holes(segments: Iterable[Mapping[str, Any]], least: int = 4 * MIB) -> list[str]:
    """The segments of a snapshot of torch's with ``least`` bytes free and more, the emptiest first, and who keeps each of them: its live blocks."""
    said = []
    for s in sorted(segments, key=lambda s: s["allocated_size"] - s["total_size"]):
        if (free := s["total_size"] - s["allocated_size"]) < least:
            continue
        pool = "" if tuple(s.get("segment_pool_id", (0, 0))) == (0, 0) else ", a graph's"
        said.append(f"{free / MIB:10.1f} MiB  free in a segment of {s['total_size'] / MIB:.0f}{pool}")
        said += [f"{'':20}{b['size'] / MIB:.1f} MiB{made(b, 9)}" for b in s["blocks"] if not b["state"].startswith("inactive")]
    return said


def given_out(device: torch.device) -> Callable[[int], bool]:
    """Whether an address of this card lies in memory that PyTorch has from the driver."""
    ends = {s["address"]: s["address"] + s["total_size"] for s in torch.cuda.memory_snapshot() if s["device"] == device.index}
    starts = sorted(ends)
    return lambda at: (i := bisect_right(starts, at)) > 0 and at < ends[starts[i - 1]]


def tell(roots: Iterable[tuple[str, object]], device: torch.device, mapped: Mapping[str, int]) -> list[str]:
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    found = owned(roots, device, given_out(device))
    return lines(found, allocated=torch.cuda.memory_allocated(device), reserved=torch.cuda.memory_reserved(device), used=total - free, mapped=mapped)


def roots_of(runner: Any) -> list[tuple[str, object]]:
    """In this order: what a later one shares with an earlier one belongs to the earlier."""
    names = ("model", "speculator", "model_state", "v41_multi_seq", "input_buffers", "req_states", "block_tables", "sampler", "cudagraph_manager")
    return [(name, getattr(runner, name)) for name in names if getattr(runner, name, None) is not None] + [("runner", runner)]
