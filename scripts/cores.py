#!/usr/bin/env python3
"""cores.py THREADS [CARDS]: who works where on this machine's processor, as NAME=value lines for scripts/start.sh and scripts/ram.sh.

THREADS is auto or a number, CARDS the four card numbers of scripts/cards.py. Only physical cores count, and only those this shell may use.
  The server gets four cores with both their threads: its four workers, one a card, launch from one each. They are the last cores of groups of
  cores that share a cache, two in each half of the processor, so that the program finds the same share of every cache and of the way to memory.
  The program that computes experts gets the others. auto takes both threads of each, unless that were more than 24: nobody has tried more. Then
  it is one thread a core. With fewer threads than cores they are spread over the groups, and the cores left over go to the server; with more, second
  threads join, group by group.
  Halves: with several memory nodes the first half of the nodes and the second. The experts are laid in memory so that each half of the
  threads finds in its own nodes what it reads. With one node the cores are cut in the middle, which matters little.
LANE          the option words of the program's part that computes: its threads, and behind /also= the threads of the server's cores that help with a
              prompt's long lists. Those run at the lowest priority, only when nobody else wants the core; the keeper's is not among them, and
              with the computing threads they are 24 at most. Without such threads the word is missing
SERVER_CPUS   where the server may run
KEEPER_CPU    where the program's light thread stays that chooses the experts for the cards: beside the server's launches, never beside a
              computing thread. Empty when the server's cores have no thread to spare: then Linux puts it somewhere
BOX_NODE      the memory node next to the cards (0 when none are named)
PICTURE_CPUS  where a picture is read: one thread of every core. The server's step waits for the picture, so nobody launches and no expert is computed
              meanwhile, and the computing threads sleep after five seconds without work
"""
import os
import re
import subprocess
import sys
from pathlib import Path

MOST = 24


def numbers(text: str) -> set[int]:
    """The kernel's way to write a list: 0-2,24-26."""
    out: set[int] = set()
    for part in filter(None, text.strip().split(",")):
        first, _, last = part.partition("-")
        out |= set(range(int(first), int(last or first) + 1))
    return out


def layout(system: Path, allowed: set[int]) -> tuple[list[list[int]], dict[int, int], dict[int, set[int]]]:
    """Groups of physical cores that share a last cache (a core is named by its first allowed thread), the memory node of every core, its threads."""
    cpus = system / "cpu"
    threads = {}
    for cpu in sorted(allowed):
        same = numbers((cpus / f"cpu{cpu}/topology/thread_siblings_list").read_text()) & allowed
        threads[min(same)] = same
    node_of = {}
    for folder in (system / "node").glob("node[0-9]*"):
        for cpu in numbers((folder / "cpulist").read_text()):
            node_of[cpu] = int(folder.name[4:])
    groups: dict[tuple[int, int], list[int]] = {}
    for core in sorted(threads):
        caches = [(int((c / "level").read_text()), c) for c in (cpus / f"cpu{core}/cache").glob("index[0-9]*")]
        shared = min(numbers((max(caches)[1] / "shared_cpu_list").read_text())) if caches else 0  # a virtual machine may not say
        groups.setdefault((node_of.get(core, 0), shared), []).append(core)
    return [groups[g] for g in sorted(groups)], {c: node_of.get(c, 0) for c in threads}, threads


def in_halves(groups: list[list[int]], node: dict[int, int]) -> tuple[list[list[int]], list[list[int]]]:
    nodes = sorted(set(node.values()))
    if len(nodes) > 1:
        first = nodes[: (len(nodes) + 1) // 2]
        return [g for g in groups if node[g[0]] in first], [g for g in groups if node[g[0]] not in first]
    if len(groups) == 1:
        middle = len(groups[0]) // 2
        return [groups[0][:middle]], [groups[0][middle:]]
    middle = len(groups) // 2
    return groups[:middle], groups[middle:]


def evenly(groups: list[list[int]], count: int, end: int) -> set[int]:
    """`count` cores, each from the group that has most left: its first (end 0) or its last (end -1)."""
    left = [list(g) for g in groups]
    return {max(left, key=len).pop(end) for _ in range(count)}


def divide(groups: list[list[int]], node: dict[int, int], threads: dict[int, set[int]], wish: str) -> tuple[list[int], list[int]]:
    """The server's cores, and the computing threads (those of a core and of a group side by side, the first half's first)."""
    cores = sum(map(len, groups))
    if cores < 8:
        sys.exit(f"cores.py: the build needs eight processor cores, here are {cores}: four for the server, the others compute experts")
    halves = in_halves(groups, node)
    if min(sum(map(len, h)) for h in halves) < 3:
        sys.exit("cores.py: the two halves of the memory nodes need three cores each")
    server = set().union(*(evenly(h, 2, -1) for h in halves))
    free = [[[c for c in g if c not in server] for g in h] for h in halves]
    whole = min(sum(map(len, h)) for h in free)  # cores of a half; and below what it has room for with their second threads
    room = min(sum(1 + (len(threads[c]) > 1) for g in h for c in g) for h in free)
    if wish == "auto":
        each = room if 2 * room <= MOST else min(whole, MOST // 2)
    elif int(wish) % 2 or int(wish) // 2 > room:
        sys.exit(f"cores.py: RAM_THREADS={wish}: it must be an even number, and this processor has room for {2 * room} beside the server's four cores")
    else:
        each = int(wish) // 2
    lane = []
    for h in free:
        taken = evenly(h, min(each, sum(map(len, h))), 0)
        both = evenly([[c for c in g if c in taken and len(threads[c]) > 1] for g in h], each - len(taken), 0)
        lane += [t for g in h for c in g if c in taken for t in sorted(threads[c])[: 1 + (c in both)]]
    return sorted(set(node) - set(lane)), lane


def spare(server: list[int], threads: dict[int, set[int]]) -> int | None:
    """A thread of the server's cores that none of its four workers launches from: they take the first ones of the first four cores."""
    free = [t for c in server for t in sorted(threads[c])[1:]] or server[4:]
    return free[-1] if free else None


def helpers(groups: list[list[int]], node: dict[int, int], threads: dict[int, set[int]], server: list[int], lane: list[int]) -> list[int]:
    """The server's threads behind /also=, the first half's first. The program counts the first half of the list, and the odd one, to the first half
    of the memory. If not all may join, those go first that no worker of the server launches from."""
    keeper = spare(server, threads)
    first, second = ([t for g in h for c in g if c in server for t in sorted(threads[c]) if t != keeper] for h in in_halves(groups, node))
    count = max(0, min(MOST - len(lane), 2 * len(first), 2 * len(second) + 1))
    taken = {t for h, n in ((first, (count + 1) // 2), (second, count // 2)) for t in sorted(h, key=lambda t: t in threads)[:n]}
    return [t for t in first + second if t in taken]


def listed(cpus: list[int]) -> str:
    return ",".join(map(str, cpus))


def beside(cards: str, devices: Path) -> int:
    """The memory node of the first card; a machine with one node says -1."""
    said = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", "-i", cards], capture_output=True, text=True, check=True).stdout
    bus = re.sub(r"^0000", "", said.split()[0].lower())  # 00000000:0A:00.0 -> 0000:0a:00.0
    return max(0, int((devices / bus / "numa_node").read_text()))


def main() -> None:
    wish, *cards = sys.argv[1:]
    groups, node, threads = layout(Path("/sys/devices/system"), os.sched_getaffinity(0))
    server, lane = divide(groups, node, threads, wish)
    also = helpers(groups, node, threads, server, lane)
    print(f"LANE={listed(lane)}{'/also=' + listed(also) if also else ''}")
    print(f"SERVER_CPUS={listed(sorted(set().union(*(threads[c] for c in server))))}")
    print(f"KEEPER_CPU={'' if (cpu := spare(server, threads)) is None else cpu}")
    print(f"BOX_NODE={beside(cards[0], Path('/sys/bus/pci/devices')) if cards else 0}")
    print(f"PICTURE_CPUS={listed(sorted(threads))}")


if __name__ == "__main__":
    main()
