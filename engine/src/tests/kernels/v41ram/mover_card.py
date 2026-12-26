# SPDX-License-Identifier: Apache-2.0
"""The keeper and four movers on four cards, with real records: which experts lie on the cards follows real routes while rounds are played.

usage: mover_card.py PROGRAM FOLDER ROUTES.npy LIBRARY FAKE [name=value ...]     (steps, places, ms, loans, sums, keeper=words+with+pluses, register, pause)
  PROGRAM  the program v41ram; FOLDER has (a link to) `store`, whole or a test's with a few layers (fold); ROUTES uint16 [40, rows, 6]; LIBRARY v41ram_mover.so; FAKE fake.so of tests/v41ram/fake.cpp
Every step each card looks up its table and compares 64 words of every place that the table names with the store, at the start of the round and at its
end; in between it reads places at the card's full speed for `ms`, with `sums` it also adds six rows over the four cards 40 times. Every 25th step borrows the pool.
pause=N: the copies go in pieces of N KiB, and asks are played beside the rounds: how many records come all the same. asks=OPEN:CLOSED[,CLOSED...]: microseconds, the closed ones in turns.
tries=PIECES:GRACE[,...]: one server behind the other in the same processes, each with so many pieces under way and so many microseconds of grace.
Right: no wrong word on any card, the four tables equal at every step, half of the rounds or more counted by the keeper (not those of a loan). Told: the misses a round, the time of begin(), the records brought, the rounds' own time.
"""

import ctypes as ct
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
LAYERS, EXPERTS, ROWS = 40, 384, 6
SEEN = np.dtype([("expert", "<u2", 36), ("rows", "<u4"), ("round", "<u4"), ("rest", "u1", 48)])
COUNTED_LAYERS = 16  # word of the file `counts` (counts.h): two Works of a line each, then the cards' sums


def options(words):
    o = {"steps": 600, "places": 4000, "ms": 12.0, "loans": 1, "sums": 0, "keeper": "", "register": 1, "pause": 0, "tries": "2:0", "asks": "250:250"}
    for word in words:
        name, _, value = word.partition("=")
        o[name] = type(o[name])(value)
    return o


def common(folder, steps, mode, tries=1):
    kind = np.dtype([("done", "<i8", 4), ("join", "<i8"), ("table", "<i8", (steps + 1, 4)), ("missed", "<i4", steps + 1), ("still", "<i4", steps + 1)])
    return np.memmap(folder / "test.bin", kind, mode, shape=(tries,))


def fold(records, path):
    """A test's store has a few layers. Every other one becomes one of these, mapped a second time at its own address: the keeper finds its forty,
    every copy brings a real record, and the file does not grow. A copy from a layer that is the same one here goes unseen: moves_run.cpp sees it."""
    from v41ram.layout import CARDS, RECORD

    there, size = records.layers, RECORD * EXPERTS * CARDS
    if len(there) == LAYERS:
        return
    libc = ct.CDLL(None, use_errno=True)
    libc.mmap.argtypes, libc.mmap.restype = [ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_long], ct.c_void_p
    first = records.address(there[0], 0) - RECORD * EXPERTS * (records.card + CARDS * there[0])
    fd = os.open(path, os.O_RDONLY)
    for layer in set(range(LAYERS)) - set(there):
        at = first + size * layer
        if libc.mmap(at, size, 1, 0x01 | 0x10, fd, size * there[layer % len(there)]) != at:  # to read; shared, in this very place
            raise OSError(ct.get_errno(), "mapping a layer a second time")
    os.close(fd)
    records.seal.layers = (1 << LAYERS) - 1


def worker(card, folder, routes, library, fake, o):
    import torch

    sys.path.insert(0, str(HERE / "pkg"))
    from v41ram.arena import Arena
    from v41ram.layout import RECORD
    from v41ram.mover import Mover, Pause
    from v41ram.store import Store
    from v41ram.stream import Copy, Stream

    steps, places = o["steps"], o["places"]
    torch.cuda.set_device(card)
    device = torch.device("cuda", card)
    if o["sums"]:
        import torch.distributed as dist

        dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{29631}", rank=card, world_size=4)
        rows = torch.ones(ROWS, 5120, dtype=torch.float16, device=device)
        dist.all_reduce(rows)
    tries = [tuple(map(int, t.split(":"))) for t in o["tries"].split(",")]
    every = common(folder, steps, "r+", len(tries))
    began = time.monotonic()
    records = Store(folder, card, register=False)
    fold(records, folder / "store")
    if o["register"]:
        records.register()
        records.registered.result()
    print(f"card {card}: the store after {time.monotonic() - began:.1f} s", flush=True)
    rng = np.random.default_rng(3)
    at = np.unique(np.concatenate(([0, RECORD // 4 - 1], rng.integers(0, RECORD // 4, 62))))
    want = np.stack([records.records[layer].view("<i4").reshape(EXPERTS, -1)[:, at] for layer in range(LAYERS)])  # what the store says
    same = sum(len(np.unique(want[layer], axis=0)) for layer in range(LAYERS))
    if card == 0:
        print(f"{same} of {LAYERS * EXPERTS} experts differ from the others of their layer in these {len(at)} words", flush=True)
    want_there = torch.from_numpy(want).to(device)
    arena = Arena(places, device)
    pool = arena.places.view(-1).view(torch.int32)
    at_there = torch.from_numpy(at).to(device)
    stream = Stream(records, arena, device)
    ids = np.load(routes, mmap_mode="r")
    need = np.zeros((steps + 1, LAYERS, EXPERTS), np.bool_)
    for step in range(1, steps + 1):
        for layer in range(LAYERS):
            need[step, layer, ids[layer, (step - 1) * ROWS : step * ROWS].ravel()] = True
    need_there = torch.from_numpy(need).to(device)
    fixed = torch.zeros((LAYERS, EXPERTS), dtype=torch.bool, device=device)
    fixed[:, : places // LAYERS] = True
    box_words = torch.from_numpy(np.memmap(folder / "box", np.uint8, "r+"))
    mix = torch.from_numpy(rng.integers(1, 2**62, (LAYERS, EXPERTS + 1))).to(device)

    def look():
        named = arena.table[:, :EXPERTS]
        there = named != places
        words = pool[(named.clamp(max=places - 1).long() * (RECORD // 4))[..., None] + at_there]
        return ((words != want_there) & there[..., None]).sum()

    def work(turns):  # reads of 0.6 GB each, as fast as the memory gives them
        for k in range(turns):
            start = (k * 131) % max(places - 130, 1) * (RECORD // 4)
            pool[start : start + 128 * (RECORD // 4)].sum()

    probe = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    work(4)
    probe[0].record(); work(20); probe[1].record(); probe[1].synchronize()
    turns = max(1, round(o["ms"] / (probe[0].elapsed_time(probe[1]) / 20)))
    if card == 0:
        box = np.memmap(folder / "box", np.uint8, "r+")
        seen_at = ct.CDLL(fake).fake_seen_at
        seen_at.argtypes, seen_at.restype = [ct.c_uint32], ct.c_size_t
    faults = 0
    for n_try, (pieces, grace) in enumerate(tries):
        shared = every[n_try]
        arena.table.fill_(places)
        began = time.monotonic()
        pause = Pause(SimpleNamespace(bytes=box_words), o["pause"] << 10, pieces, grace) if o["pause"] else None
        mover = Mover(folder, arena, places, records, int(every["join"][0]) + 2 * n_try, Path(library), pause=pause)
        print(f"card {card}: joined after {time.monotonic() - began:.2f} s", flush=True)
        wrong = torch.zeros((), dtype=torch.int64, device=device)
        tables = torch.zeros(steps + 1, dtype=torch.int64, device=device)
        missed, still = (torch.zeros(steps + 1, dtype=torch.int32, device=device) for _ in range(2))
        plan, clock, marks, host = np.random.default_rng(17), [], [], []
        for step in range(1, steps + 1):
            limit = time.monotonic() + 30
            while True:  # no card more than two steps ahead of another
                while marks and marks[0][1].query():
                    shared["done"][card] = marks.pop(0)[0]
                if (shared["done"] + 2 >= step).all():
                    break
                if time.monotonic() > limit:
                    raise RuntimeError(f"card {card}, step {step}: the cards stand at {shared['done'].tolist()} for 30 s")
                time.sleep(0.0001)
            t = time.perf_counter()
            lend = o["loans"] and step % 25 == 0
            mover.begin()
            host.append(time.perf_counter() - t)
            if lend:
                loan = mover.borrow()
                place = loan.place.copy()
                stream.side.wait_stream(torch.cuda.current_stream())
                free = np.setdiff1d(np.arange(places), place[place != places])
                away = np.flatnonzero(place.ravel() == places)
                chosen = plan.choice(away, min(len(free), 12), replace=False)
                copies = [Copy(int(e) // EXPERTS, int(e) % EXPERTS, int(p)) for e, p in zip(chosen, free)]
                landed = stream.bring(copies, None)
                torch.cuda.current_stream().wait_event(landed)
                for c in copies[:-2]:  # two were fetched for nothing
                    place[c.layer, c.expert] = c.place
                arena.table[:, :EXPERTS].copy_(torch.from_numpy(place))
            first, last = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            wrong += look()
            tables[step] = (arena.table * mix).sum()
            away_now = arena.table[:, :EXPERTS] == places
            missed[step] = (need_there[step] & away_now).sum()
            still[step] = (need_there[step] & ~fixed).sum()
            first.record()
            work(turns)
            if o["sums"]:
                for _ in range(LAYERS):
                    dist.all_reduce(rows)
                    rows.fill_(1)
            last.record()
            wrong += look()
            end = torch.cuda.Event()
            end.record()
            clock.append((first, last))
            marks.append((step, end))
            if card == 0:  # as the card does in passing
                line = box[(at_box := seen_at(step)) : at_box + LAYERS * SEEN.itemsize].view(SEEN)
                for layer in range(LAYERS):
                    line[layer]["expert"] = ids[layer, (step - 1) * ROWS : step * ROWS].ravel()
                    line[layer]["rows"] = ROWS
                    line[layer]["round"] = step
            if lend:
                mover.give_back(place, places, loan.score)
            while marks and (len(marks) > 2 or step == steps):
                n, e = marks.pop(0)
                e.synchronize()
                shared["done"][card] = n
        torch.cuda.synchronize()
        shared["table"][:, card] = tables.cpu().numpy()
        if card == 0:
            shared["missed"][:], shared["still"][:] = missed.cpu().numpy(), still.cpu().numpy()
        times = np.array([a.elapsed_time(b) for a, b in clock])[20:]
        host_us = np.array(host[20:]) * 1e6
        found, told = int(wrong), mover.tell()
        faults += found
        print(json.dumps({"card": card, "pieces, grace": tries[n_try], "wrong words": found, **told, "begin us": [round(float(np.quantile(host_us, q)), 1) for q in (0.5, 0.9, 1.0)],
                          "round ms": [round(float(np.quantile(times, q)), 3) for q in (0.1, 0.5, 0.9)], "MiB": torch.cuda.memory_allocated() >> 20}), flush=True)  # fmt: skip
        mover.close()
    sys.stdout.flush()
    os._exit(1 if faults else 0)


def play_asks(box, fake, over, asks):
    """In the cards' and the program's place: four bells, a while, the answer, a while."""
    open_for, closed = asks.split(":")
    closed = [int(c) * 1e-6 for c in closed.split(",")]
    lib = ct.CDLL(fake)
    lib.fake_bell_at.restype = lib.fake_answer_at.restype = ct.c_size_t
    bells = [box[lib.fake_bell_at(card) :][:4].view("<u4") for card in range(4)]
    answer, turn = box[lib.fake_answer_at() :][:4].view("<u4"), 0

    def wait(seconds):
        until = time.perf_counter() + seconds
        while time.perf_counter() < until:
            pass

    while not over.is_set():
        turn += 1
        for bell in bells:
            bell[0] = turn
        wait(int(open_for) * 1e-6)
        answer[0] = turn
        wait(closed[turn % len(closed)])


def main():
    if sys.argv[1] == "worker":
        card, folder, routes, library, fake = int(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:7]
        return worker(card, folder, routes, library, fake, options(sys.argv[7:]))
    program, folder, routes, library, fake = sys.argv[1], Path(sys.argv[2]), *sys.argv[3:6]
    o = options(sys.argv[6:])
    folder.mkdir(mode=0o700, exist_ok=True)
    if not (folder / "store").exists():
        (folder / "store").symlink_to(os.environ["STORE"])
    tries = o["tries"].split(",")
    every = common(folder, o["steps"], "w+", len(tries))
    every["join"] = int.from_bytes(os.urandom(7), "little") | 1
    beside = subprocess.Popen([program, "--dir", str(folder), "--keeper", o["keeper"].replace("+", " ")], stdout=subprocess.PIPE, text=True)
    print(beside.stdout.readline().strip(), flush=True)
    t = time.monotonic()
    workers = [subprocess.Popen([sys.executable, __file__, "worker", str(c), str(folder), routes, library, fake, *sys.argv[6:]]) for c in range(4)]
    over = threading.Event()
    asks = threading.Thread(target=play_asks, args=(np.memmap(folder / "box", np.uint8, "r+"), fake, over, o["asks"]))
    if o["pause"]:
        asks.start()
    codes = [w.wait() for w in workers]
    over.set()
    beside.terminate()
    print(beside.communicate()[0].strip(), flush=True)
    alike = True
    for name, shared in zip(tries, every, strict=True):
        table = shared["table"][1:]
        same = bool((table == table[:, :1]).all()) and len(np.unique(table[:, 0])) > 3
        missed, still, n = shared["missed"][1:], shared["still"][1:], o["steps"] // 4
        alike &= same
        print(f"{name}: workers ended with {codes}, the four tables of every step alike: {same}, {time.monotonic() - t:.0f} s")
        print("missed a round, by quarters:", [round(float(missed[i * n : (i + 1) * n].mean()), 1) for i in range(4)], "a set that never changes:", [round(float(still[i * n : (i + 1) * n].mean()), 1) for i in range(4)])
    counted = np.fromfile(folder / "counts", "<u8")[COUNTED_LAYERS] / LAYERS
    print(f"the keeper read {counted:.1f} of {len(tries) * o['steps']} rounds, and the others while the pool was lent")
    right = codes == [0, 0, 0, 0] and alike and beside.returncode == 0 and counted >= len(tries) * o["steps"] / 2
    print("RIGHT" if right else "WRONG")
    return 0 if right else 1


if __name__ == "__main__":
    sys.exit(main())
