#!/usr/bin/env python3
"""cards.py [auto | N,N,N,N]: the four cards of one NVLink board, as nvidia-smi numbers them, on one line; or a refusal that says what is missing.

The build needs four Tesla V100 with 32 GB that all reach each other by NVLink: they add up their results over it several times in every layer.
auto takes the first such group whose cards no program uses, or the first one if all are in use. Inside a group the order is the bus order;
it only says which card holds which quarter of the model.
"""
import itertools
import re
import subprocess
import sys


def refuse(text: str) -> None:
    sys.exit(f"cards.py: {text}")


def smi(*arguments: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, check=True).stdout
    except FileNotFoundError:
        refuse("nvidia-smi is not there: the NVIDIA driver is not installed (550 to 580, see RUNNING.md, What you need)")
    except subprocess.CalledProcessError as error:
        refuse(f"nvidia-smi failed: {(error.stdout + error.stderr).strip()[:300]}")


def links(text: str) -> dict[tuple[int, int], str]:
    """`nvidia-smi topo -m` as {(card, card): NV2, PXB, PHB ...}."""
    lines = [re.sub(r"\x1b\[[0-9;]*m", "", line).split() for line in text.splitlines()]
    top = next(line for line in lines if "GPU0" in line and line[0] != "X")
    columns = [int(name[3:]) for name in top if re.fullmatch(r"GPU\d+", name)]
    out = {}
    for line in lines:
        if line and line is not top and re.fullmatch(r"GPU\d+", line[0]):
            for other, kind in zip(columns, line[1:]):
                out[int(line[0][3:]), other] = kind
    return out


def joined(group: tuple[int, ...], how: dict[tuple[int, int], str]) -> tuple[int, int] | None:
    """None if every two cards of the group have NVLink between them, else the first two that have not."""
    return next(((a, b) for a, b in itertools.combinations(group, 2) if not how[a, b].startswith("NV")), None)


def board(cards: list[int], how: dict[tuple[int, int], str], busy: set[int]) -> tuple[int, ...] | None:
    """The first group of four that NVLink joins throughout, one without a busy card before any other."""
    whole = [g for g in itertools.combinations(sorted(cards), 4) if joined(g, how) is None]
    return min(whole, key=lambda g: (bool(busy & set(g)), g), default=None)


def in_use() -> set[int]:
    number = {uuid: int(index) for index, uuid in (line.split(", ") for line in smi("--query-gpu=index,gpu_uuid", "--format=csv,noheader").splitlines())}
    return {number[u.strip()] for u in smi("--query-compute-apps=gpu_uuid", "--format=csv,noheader").splitlines() if u.strip() in number}


def main() -> None:
    wish = sys.argv[1] if len(sys.argv) > 1 else "auto"
    names = {}
    for line in smi("--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits").splitlines():
        if line.count(", ") != 2:
            refuse(f"nvidia-smi names no card: {line}")
        index, name, memory = line.split(", ")
        names[int(index)] = (name, int(memory) if memory.isdigit() else 0)  # some display cards say [N/A]
    fit = [i for i, (name, memory) in names.items() if "V100" in name and memory > 30000]
    if len(fit) < 4:
        seen = ", ".join(f"{n} x {name} {memory} MiB" for (name, memory), n in {v: list(names.values()).count(v) for v in names.values()}.items()) or "no card"
        refuse(f"this build needs four Tesla V100 with 32 GB, here are {len(fit)} ({seen})")
    how = links(smi("topo", "-m"))
    if wish == "auto":
        found = board(fit, how, in_use())
        if found is None:
            refuse("there are no four V100 that all reach each other by NVLink. `nvidia-smi topo -m` shows the connections; a card without its links is often "
                   "one that is not seated well. PCIe cards cannot run this build")
    else:
        if not re.fullmatch(r"\d+(,\d+){3}", wish) or len(set(wish.split(","))) != 4:
            refuse(f"CARDS must be auto or four different card numbers with commas, it is {wish}")
        found = tuple(int(c) for c in wish.split(","))
        for c in found:
            if c not in fit:
                refuse(f"card {c} of CARDS is not a V100 with 32 GB of this machine")
        if gap := joined(found, how):
            refuse(f"cards {gap[0]} and {gap[1]} of CARDS have no NVLink between them (nvidia-smi says {how[gap]})")
    print(",".join(map(str, found)))


if __name__ == "__main__":
    main()
