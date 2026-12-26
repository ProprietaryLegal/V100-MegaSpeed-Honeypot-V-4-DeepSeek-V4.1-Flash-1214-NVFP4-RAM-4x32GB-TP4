#!/usr/bin/env python3
"""dense8.py CHECKPOINT OUT: the 240 dense matrices that the cards multiply in DeepSeek's own 8 bits, copied byte for byte into one safetensors file.

Six of every layer: wq_b, wo_a and wo_b of the attention, w1, w2 and w3 of the shared expert. Each stands there as in CHECKPOINT: NAME.weight in FP8 E4M3
and NAME.scale in E8M0, one power of two for 32 x 32 weights. Nothing is computed. The sha256 of every tensor stands in the file's head; the engine
compares the head and the tensors with them when it starts. OUT must have the sha256 in config/converted.sha256.
"""
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

from checkpoint import Checkpoint, pinned, sha256

LAYERS = 40
MATRICES = {  # DeepSeek's name in a layer: outputs, inputs
    "attn.wq_b": (32768, 1280), "attn.wo_a": (8192, 4096), "attn.wo_b": (5120, 8192),
    "ffn.shared_experts.w1": (2304, 5120), "ffn.shared_experts.w2": (5120, 2304), "ffn.shared_experts.w3": (2304, 5120),
}


def wanted() -> dict[str, tuple[str, tuple[int, int]]]:
    """Type and shape of every tensor, in the file's order."""
    tensors = {}
    for layer in range(LAYERS):
        for name, (n, k) in MATRICES.items():
            tensors[f"layers.{layer}.{name}.weight"] = "F8_E4M3", (n, k)
            tensors[f"layers.{layer}.{name}.scale"] = "F8_E8M0", (n // 32, k // 32)
    return tensors


def head(digests: dict[str, str]) -> bytes:
    """As long with any digests, so that it can be written first and filled in at the end."""
    said: dict[str, object] = {"__metadata__": {"format": "pt", **{f"sha256.{name}": digest for name, digest in digests.items()}}}
    at = 0
    for name, (dtype, shape) in wanted().items():
        size = shape[0] * shape[1]
        said[name] = {"dtype": dtype, "shape": shape, "data_offsets": [at, at + size]}
        at += size
    text = json.dumps(said, separators=(",", ":")).encode()
    text += b" " * (-(8 + len(text)) % 4096)
    return struct.pack("<Q", len(text)) + text


def main() -> None:
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    ck, part = Checkpoint(root), out.with_name(out.name + ".part")
    digests = dict.fromkeys(wanted(), "0" * 64)
    with part.open("wb") as f:
        f.write(head(digests))
        for name, expected in wanted().items():
            data, *found = ck.raw(name)
            if tuple(found) != expected:
                sys.exit(f"dense8.py: {name} is {found} in the checkpoint, not {expected}")
            digests[name] = hashlib.sha256(data).hexdigest()
            f.write(data)
        f.seek(0)
        f.write(head(digests))
        f.flush()
        os.fsync(f.fileno())
    want, got = pinned("converted.sha256")[out.name], sha256(part)
    if got != want:
        sys.exit(f"dense8.py: sha256 {got} is not the {want} of config/converted.sha256; the file is kept as {part}")
    part.rename(out)
    print(f"dense8: {len(digests)} tensors, equal to config/converted.sha256")


main()
