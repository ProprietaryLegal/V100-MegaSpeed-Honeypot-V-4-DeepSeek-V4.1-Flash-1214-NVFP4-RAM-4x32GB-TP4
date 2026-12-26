#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""check_store.py PACK take OUT.npz [--layers 0,13,27,39] [--each 2]      real records of the pack, for a machine without it
check_store.py RECORDS.npz program V41RAM [--broken]                     each record through `v41ram one`
check_store.py PACK store STORE [--each 2] [--layers all] [--seed 1]     what lies in a finished store, experts drawn from every layer and card

The truth is the engine's own loader for one card (NativeExpertSet._prepack: split, rebase_e8m0_for_fp16, qpn_prepack) and, beside it,
pack_ahead.permute. The store's words of scales are opened again (store.scale_bytes); then every byte and both factors must be equal. --broken
builds v41ram three times more with one thing wrong in it: each must be seen.
Exit 0 PASS, 1 FAIL.
"""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from vllm.model_executor.layers.fused_moe.experts import nvfp4_8r_native as native
from vllm.model_executor.layers.fused_moe.experts import pack_ahead
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.native_bank import RECORD as RAW_RECORD
from vllm.model_executor.layers.fused_moe.experts.exl3_8r.native_bank import gather, read_places
from vllm.model_executor.layers.fused_moe.experts.expert_pack576 import Layout
from vllm.model_executor.layers.fused_moe.experts.skinny_sm70_moe import QpnFragmentOrder, rebase_e8m0_for_fp16
from vllm.model_executor.layers.fused_moe.experts.v41ram.layout import CARDS, DOWN_CODES_AT, DOWN_SCALES_AT, EXPERTS, LAYERS, RECORD, UP_SCALES_AT
from vllm.model_executor.layers.fused_moe.experts.v41ram.store import scale_bytes

STORE_BYTES = RECORD * EXPERTS * CARDS * LAYERS
SEAL_BYTES = 80  # store.h, Seal
ORDER = QpnFragmentOrder.M8N8K4
HERE = Path(__file__).resolve().parent
BREAKS = (
    ("two columns of a tile change places", "((lane & 16) ? 4 : 0)", "((lane & 16) ? 4 : 0) + (lane == 5 ? 1 : lane == 6 ? -1 : 0)"),
    ("the scales of gate and up rebased by the gate's alone", "{std::min(gate.lo, up.lo), std::max(gate.hi, up.hi)}", "{gate.lo, gate.hi}"),
    ("the scales of a word one place on", "first + j] + shift", "first + (j + 1) % count] + shift"),
)
DOWN_CODES = 5120 * 288


def truth(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[E, RAW_RECORD] bytes of a pack -> the same experts as the engine's kernels read them, a byte a scale, and [E, 2] factors."""
    records = torch.from_numpy(raw)
    cpu = torch.device("cpu")
    q13, s13, q2, s2, g1, g2 = native.NativeExpertSet._prepack(records.clone(), cpu, ORDER, Layout.PACKED)
    out = torch.cat([part.flatten(1) for part in (q13, s13, q2, s2)], 1)
    w1c, w1s, w3c, w3s, w2c, w2s = native._split_records(records.clone(), Layout.PACKED)
    parts = []
    for codes, scales, factor in ((torch.cat((w1c, w3c), 1), torch.cat((w1s, w3s), 1), g1), (w2c.contiguous(), w2s.contiguous(), g2)):
        if not torch.equal(rebase_e8m0_for_fp16(scales), factor):
            raise RuntimeError("the engine's two ways differ in a factor")
        parts += [part.flatten(1) for part in pack_ahead.permute(codes, scales, ORDER)]
    if not torch.equal(torch.cat(parts, 1), out):
        raise RuntimeError("the engine's two ways differ")
    return out.numpy(), torch.stack((g1, g2), 1).numpy()


def opened(records: np.ndarray) -> np.ndarray:
    """[E, RECORD] records of the store in the form of truth()."""
    up, down = scale_bytes(torch.from_numpy(np.array(records)))
    return np.concatenate((records[:, :UP_SCALES_AT], up, records[:, DOWN_CODES_AT:DOWN_SCALES_AT], down), 1)


def drawn(seed: int, layers: list[int], each: int) -> list[tuple[int, int, int]]:
    rng = random.Random(seed)
    return [(layer, card, e) for layer in layers for card in range(CARDS) for e in rng.sample(range(EXPERTS), each)]


def from_pack(pack: Path, places, chosen: list[tuple[int, int, int]]) -> np.ndarray:
    return np.concatenate([gather(pack, places, layer, card, (e,)) for layer, card, e in chosen])


def through(program: Path, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    said = subprocess.run([program.resolve(strict=True), "one"], input=raw.tobytes(), stdout=subprocess.PIPE, check=True).stdout
    rows = np.frombuffer(said, np.uint8).reshape(len(raw), RECORD + 8)
    return opened(rows[:, :RECORD]), rows[:, RECORD:].copy().view(np.float32)


def refused(program: Path, raw: np.ndarray) -> str | None:
    """What the program says when it does not take these records."""
    said = subprocess.run([program.resolve(strict=True), "one"], input=raw.tobytes(), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return said.stderr.decode().strip() if said.returncode else None


def built(folder: Path, old: str, new: str) -> Path:
    source = (HERE / "store.cpp").read_text()
    if source.count(old) != 1:
        raise RuntimeError(f"store.cpp no longer says {old!r} once")
    for name in ("main.cpp", "part.h", "counts.h", "store.h", "mailbox.h", "scale_word.h", "build.sh"):
        (folder / name).write_bytes((HERE / name).read_bytes())
    (folder / "store.cpp").write_text(source.replace(old, new))
    subprocess.run(["bash", folder / "build.sh", folder / "v41ram"], check=True, stdout=subprocess.DEVNULL)
    return folder / "v41ram"


def differ(chosen, want, got) -> list[str]:
    wrong = []
    for i, (layer, card, e) in enumerate(chosen):
        bytes_off = int((want[0][i] != got[0][i]).sum())
        if bytes_off or not np.array_equal(want[1][i], got[1][i]):
            wrong.append(f"L{layer} card {card} expert {e}: {bytes_off} bytes, factors {got[1][i].tolist()} for {want[1][i].tolist()}")
    return wrong


def main() -> int:
    ask = argparse.ArgumentParser(usage=__doc__)
    ask.add_argument("source", type=Path)
    ask.add_argument("what", choices=("take", "program", "store"))
    ask.add_argument("other", type=Path)
    ask.add_argument("--layers", default="0,13,27,39")
    ask.add_argument("--each", type=int, default=2)
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--broken", action="store_true")
    a = ask.parse_args()
    if a.what == "program":
        saved = np.load(a.source)
        chosen, raw = [tuple(map(int, row)) for row in saved["chosen"]], saved["raw"]
        # Every factor seen so far is 2: the smallest scale lies above the window. So two of the records once more, all scales of the up matrix
        # of the first and of the down matrix of the second ten powers of two smaller.
        chosen, raw = chosen + chosen[:2], np.concatenate((raw, raw[:2]))
        of_up, of_down = 2 * native._W13_CODES + native._W13_SCALES, 2 * (native._W13_CODES + native._W13_SCALES) + DOWN_CODES
        raw[-2, of_up : of_up + native._W13_SCALES] -= 10
        raw[-1, of_down:] -= 10
        want = truth(raw)
        wrong = differ(chosen, want, through(a.other, raw))
        print(f"{len(chosen)} records, factors {sorted({tuple(f) for f in want[1].tolist()})}")
        apart = raw[:1].copy()
        apart[0, of_down + 777] = apart[0, of_down + 778] - 8  # neighbours in one word, eight powers of two apart
        if refused(a.other, apart) is None:
            wrong.append("scales that no word holds were taken")
        if a.broken:
            for name, old, new in BREAKS:
                with tempfile.TemporaryDirectory() as folder:
                    program = built(Path(folder), old, new)
                    if said := refused(program, raw):
                        print(f"broken on purpose, {name}: {said}")
                        continue
                    seen = differ(chosen, want, through(program, raw))
                print(f"broken on purpose, {name}: {len(seen)} of {len(chosen)} records differ")
                if not seen:
                    wrong.append(f"not caught: {name}")
    else:
        places = read_places(a.source)
        layers = list(range(LAYERS)) if a.layers == "all" else [int(n) for n in a.layers.split(",")]
        chosen = drawn(a.seed, layers, a.each)
        if a.what == "take":
            np.savez(a.other, chosen=np.array(chosen), raw=from_pack(a.source, places, chosen))
            print(f"{a.other}: {len(chosen)} records")
            return 0
        store = np.memmap(a.other, np.uint8, mode="r")
        if len(store) != STORE_BYTES + LAYERS * CARDS * EXPERTS * 8 + SEAL_BYTES:
            raise ValueError(f"{a.other}: {len(store)} bytes are not a store")
        factors = store[STORE_BYTES : STORE_BYTES + LAYERS * CARDS * EXPERTS * 8].view(np.float32).reshape(LAYERS, CARDS, EXPERTS, 2)
        wrong = []
        for i in range(0, len(chosen), 8):
            some = chosen[i : i + 8]
            at = [RECORD * (EXPERTS * (card + CARDS * layer) + e) for layer, card, e in some]
            got = opened(np.stack([store[o : o + RECORD] for o in at])), np.stack([factors[c] for c in some])
            wrong += differ(some, truth(from_pack(a.source, places, some)), got)
        print(f"{len(chosen)} records of the store, {len(layers)} layers, 4 cards")
    print("\n".join(wrong[:20]))
    print("FAIL" if wrong else "PASS")
    return int(bool(wrong))


if __name__ == "__main__":
    sys.exit(main())
