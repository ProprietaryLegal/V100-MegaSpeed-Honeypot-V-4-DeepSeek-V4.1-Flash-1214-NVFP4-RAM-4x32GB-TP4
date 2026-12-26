#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""measure_store.py FOLDER [--card 0] [--flags 11] [--places 400]: one card and its quarter of the store.

Seconds and MiB of card memory for registering it behind a worker that goes on, GB/s of copies of one record before, meanwhile and afterwards,
of eight neighbours, and whether the bytes on the card are the store's. Exit 0 PASS, 1 FAIL.
"""

from __future__ import annotations

import argparse
import ctypes
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

try:
    from vllm.model_executor.layers.fused_moe.experts.v41ram import store as v41store
except ModuleNotFoundError:  # beside this file, over an engine without it
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import store as v41store

RECORD = v41store.RECORD


def free_mib() -> float:
    return torch.cuda.mem_get_info()[0] / 2**20


def main() -> int:
    ask = argparse.ArgumentParser(usage=__doc__)
    ask.add_argument("folder", type=Path)
    ask.add_argument("--card", type=int, default=0)
    ask.add_argument("--flags", type=int, default=v41store._REGISTER)
    ask.add_argument("--places", type=int, default=400)
    a = ask.parse_args()
    v41store._REGISTER = a.flags
    device = torch.device("cuda", 0)
    pool = torch.empty((a.places, RECORD), dtype=torch.uint8, device=device)
    copy = v41store.CudaRTLibrary().lib.cudaMemcpyAsync
    copy.argtypes, copy.restype = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p], ctypes.c_int
    side = torch.cuda.Stream(device)
    rng = random.Random(1225)

    def bring(store: v41store.Store, chosen: list[tuple[int, int]], neighbours: int) -> float:
        """GB/s from the first copy to the last byte, and the bytes of three of them compared."""
        side.synchronize()
        began = time.perf_counter()
        for i, (layer, expert) in enumerate(chosen):
            if status := copy(pool[i * neighbours].data_ptr(), store.address(layer, expert), neighbours * RECORD, 1, side.cuda_stream):
                raise RuntimeError(f"a copy was refused with CUDA {status}")
        side.synchronize()
        seconds = time.perf_counter() - began
        for i in rng.sample(range(len(chosen)), 3):
            layer, expert = chosen[i]
            for n in (0, neighbours - 1):
                if not np.array_equal(pool[i * neighbours + n].cpu().numpy(), store.records[layer, expert + n]):
                    raise RuntimeError(f"layer {layer} expert {expert + n} did not arrive as it lies in the store")
        return len(chosen) * neighbours * RECORD / seconds / 1e9

    store = v41store.Store(a.folder, a.card, register=False)
    layers = store.layers
    draw = lambda count, last: [(rng.choice(layers), rng.randint(0, last)) for _ in range(count)]  # noqa: E731
    print(f"not registered, one record a copy: {bring(store, draw(100, 383), 1):.2f} GB/s", flush=True)
    before, began, meanwhile = free_mib(), time.perf_counter(), []
    store.register()
    while not store.registered.done():
        meanwhile.append(bring(store, draw(20, 383), 1))
    store.registered.result()
    seconds, taken = time.perf_counter() - began, before - free_mib()
    print(f"meanwhile, one record a copy: {min(meanwhile):.2f} to {max(meanwhile):.2f} GB/s, {len(meanwhile)} times twenty", flush=True)
    size = len(layers) * v41store._QUARTER
    print(f"registered {size / 1e9:.1f} GB in {seconds:.2f} s ({size / 1e9 / seconds:.1f} GB/s), {taken:.0f} MiB of the card, flags {a.flags}", flush=True)
    for neighbours in (1, 8, 1, 8):
        count = a.places // neighbours
        print(f"registered, {neighbours} neighbours a copy: {bring(store, draw(count, 384 - neighbours), neighbours):.2f} GB/s", flush=True)
    status = Path("/proc/self/status").read_text()
    print(" ".join(line.replace("\t", " ") for line in status.splitlines() if line.startswith(("VmRSS", "RssShmem", "VmPTE", "VmLck", "VmPin"))))
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
