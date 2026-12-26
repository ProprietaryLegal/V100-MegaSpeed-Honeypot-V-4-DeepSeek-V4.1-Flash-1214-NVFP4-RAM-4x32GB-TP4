"""links.py: do the four cards hand each other data undamaged, and how fast does RAM reach them? 64 MiB between every two cards, then 512 MiB from
RAM to all four at once: what is not on the cards comes that way in long prompts. Run by scripts/check.sh with CUDA_VISIBLE_DEVICES set."""
import itertools
import sys
import time

import torch

whole = 64 << 20
for a, b in itertools.permutations(range(4), 2):
    print(f"{a}:{b}", flush=True)  # the last line printed names the pair that hangs
    sent = torch.randint(0, 256, (whole,), dtype=torch.uint8, device=f"cuda:{a}", generator=torch.Generator(f"cuda:{a}").manual_seed(a * 12 + b))
    got = sent.to(f"cuda:{b}")
    if not torch.equal(got.cpu(), sent.cpu()):
        sys.exit("damaged")
print("ram", flush=True)
host = [torch.ones(512 << 20, dtype=torch.uint8).pin_memory() for _ in range(4)]
card = [torch.empty(512 << 20, dtype=torch.uint8, device=f"cuda:{c}") for c in range(4)]
for c in range(4):
    torch.cuda.synchronize(c)
begin = time.perf_counter()
for _ in range(4):
    for c in range(4):
        card[c].copy_(host[c], non_blocking=True)
for c in range(4):
    torch.cuda.synchronize(c)
print(f"{4 * 4 * (512 << 20) / (time.perf_counter() - begin) / 1e9:.1f}")
