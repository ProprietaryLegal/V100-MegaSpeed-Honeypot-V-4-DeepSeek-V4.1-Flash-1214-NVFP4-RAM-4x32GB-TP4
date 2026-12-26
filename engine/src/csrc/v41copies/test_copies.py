# SPDX-License-Identifier: Apache-2.0
"""copies.cu through the engine's own class (copied_guesses.CopiedGuesses), on the CPU or on cards.

    test_copies.py COPIES cpu|cuda [--texts N] [--law CHECK [--today] --chain N] [--full] [--times] [--expect-broken]

1. Texts: chats that repeat themselves, in several request slots that take turns, a few words a round, new requests in between. Guesses, draws,
   scores and the card's copy of the text against vllm/v1/v41_shadow.py's search and the rule written out here.
2. --law: the toy language of csrc/v41five/test_five.py. Drafter, copies and check run round after round on one text, which is counted against the
   target's law. CHECK is v41five.so, with --today v41emc.so (the check of VLLM_V41_MAX_COUPLING).
--expect-broken: a library broken on purpose; the run passes if 1 or 2 fails.
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "v41five"))
import test_five

from vllm.model_executor.kernels import v41copies_bind as bind
from vllm.models.deepseek_v41 import block_check, copied_guesses, max_coupling
from vllm.v1 import v41_shadow

torch.set_grad_enabled(False)


def expected(text, guesses, least, dead):
    """The five guesses afterwards, or None: they stay."""
    place = v41_shadow.goes_on(text, len(text))
    if place is None or place[1] < least:
        return None
    end = place[0]
    words = [int(text[end + i % (len(text) - end)]) for i in range(5)]
    return words if words[0] == guesses[0] and dead not in words else None


def texts(library, kind, n, full):
    rng = np.random.default_rng(5)
    slots, most, count = 3, 70_000 if full else 9_000, 32_320 if full else 700
    device = torch.device("cuda" if kind == "cuda" else "cpu")
    dead, least = 1, 6
    copied_guesses.DEAD, v41_shadow.LEAST = dead, least
    host = torch.zeros(slots, most, dtype=torch.int32, pin_memory=kind == "cuda")
    rows = host.to(device) if kind == "cuda" else host  # as good as host memory for the kernel; what it reads must be there when it runs
    totals = torch.zeros(slots, dtype=torch.int32, device=device)
    copied = copied_guesses.CopiedGuesses(least, rows, totals, device, library)
    pitch = -(-count // 8) * 8
    rank = 2
    coupling = SimpleNamespace(score=torch.zeros(slots, 5, pitch, device=device), drawn=torch.zeros(slots, 5, 2, dtype=torch.int64, device=device),
                               picks=SimpleNamespace(start=rank * count), count=count, pitch=pitch)
    vocab = 4 * count
    chats: list[np.ndarray | None] = [None] * slots
    bad, put, lengths, mirror = [], 0, set(), torch.zeros(slots, most, dtype=torch.int32)

    def new_text():
        size = int(rng.choice([1, 2, 6, 7, 8, 300, 4096, 4097, most // 2, most - 400]))
        few = rng.integers(2, vocab, rng.choice([3, 40, 2000]))
        words = rng.choice(few, size)
        if size > 200:  # it reads itself back
            for _ in range(6):
                length = int(rng.integers(4, 90))
                a, b = rng.integers(0, size - length, 2)
                words[b : b + length] = words[a : a + length]
            words[rng.integers(0, size, 3)] = dead
            back, keep = int(rng.integers(70, size)), int(rng.integers(1, 70))
            words = np.concatenate((words, words[size - back : size - back + keep]))
        return words.astype(np.int32)

    for trial in range(n):
        slot = int(rng.integers(slots))
        chat = chats[slot]
        if chat is None or trial % 9 == 0 or len(chat) + 6 > most:
            chat = new_text()
            copied.started(slot)
        else:  # a round's words: the copy's own, or others
            place = v41_shadow.goes_on(chat, len(chat))
            k = int(rng.integers(1, 7))
            more = chat[place[0] + np.arange(k) % (len(chat) - place[0])] if place and rng.random() < 0.8 else rng.choice(chat, k)
            chat = np.concatenate((chat, more)).astype(np.int32)
        chats[slot] = chat
        rows[slot, : len(chat)] = torch.from_numpy(chat).to(device)
        totals[slot] = len(chat)
        guesses = rng.integers(2, vocab, 5)
        place = v41_shadow.goes_on(chat, len(chat))
        if place and rng.random() < 0.8:
            guesses[0] = chat[place[0]]
            if rng.random() < 0.3:
                guesses[1] = chat[place[0] + 1 % (len(chat) - place[0])]
        want = expected(chat, guesses, least, dead)
        tokens = torch.from_numpy(guesses).to(device)
        sampled = bool(rng.random() < 0.7)
        coupling.score.normal_()
        draws = torch.stack((torch.from_numpy(guesses), 1000 + torch.arange(5)), 1)
        coupling.drawn[slot] = draws.to(device)
        before = coupling.score.clone(), coupling.drawn.clone()
        copied(slot, min(len(chat) + int(rng.integers(0, 6)), most), tokens, coupling if sampled else None)
        put += want is not None
        lengths.add(len(chat))
        after = guesses.tolist() if want is None else want
        if tokens.tolist() != after:
            bad.append(f"text {trial} of {len(chat)}: guesses {tokens.tolist()}, want {after} (drafter's {guesses.tolist()})")
        if sampled and want is not None:
            before[1][slot, :, 0] = torch.tensor(want)
            law = torch.full((4, count), -torch.inf)
            for i, word in enumerate(want[1:]):
                if 0 <= word - rank * count < count:
                    law[i, word - rank * count] = 0
            before[0][slot, 1:, :count] = law.to(device)
        if not torch.equal(coupling.score, before[0]) or not torch.equal(coupling.drawn, before[1]):
            bad.append(f"text {trial}: the draws or their laws")
        mirror[slot, : len(chat)] = torch.from_numpy(chat)
        if not torch.equal(copied.words.cpu(), mirror):  # all of it: nothing is written beside the text either
            bad.append(f"text {trial}: the card's copy of the text")
    state = copied.state.tolist()
    print(f"TEXTS {n}, {put} with copied guesses, {len(lengths)} lengths up to {max(lengths)}; counters {state}; wrong {len(bad)} {bad[:3]}")
    return not bad and state[1:] == [n, put, 0] and 0 < put < n


def law(library, check, kind, count, n, today):
    """test_five.chain with the copies between the drafter and the check."""
    words, V = 8, 4 * count
    g = torch.Generator().manual_seed(21)
    ids = torch.tensor([3, count - 1, count, 2 * count - 5, 2 * count + 9, 3 * count - 1, 3 * count, V - 2])
    cards = test_five.Cards(check, kind, count, 2, 1.0, 5, (0.08, torch.randn(256, generator=g) * 0.25), spread=0.1, today=today)
    e8 = (cards.embed.float() * cards.table[:, 1:2]).round().double()
    nibble = (cards.code.view(V, 32, 1) >> torch.arange(0, 32, 4) & 15)[..., [0, 2, 4, 6, 1, 3, 5, 7]].reshape(V, 256).double() - 8
    bias = torch.stack([cards.row[ids, 0].double() * float(cards.table[i, 0]) * (nibble[ids] @ e8[i]) for i in ids])
    base = torch.full((5, V), -60.0)
    base[:, ids] = torch.randn(5, words, generator=g) * 0.7
    base = base.half()
    rows = torch.full((words, V), -60.0)
    rows[:, ids] = (bias + torch.randn(words, words, generator=g) * 1.6).float()
    rows = rows.half()
    lookup = torch.zeros(V, dtype=torch.int64)
    lookup[ids] = torch.arange(words)
    p = (rows[:, ids].double()).softmax(1)
    own = torch.tensor([3.0, 1.5, 1.0, 1.0, 1.0])
    most = 6 * (n + 200) + 8

    def walk(r, c, d):
        b, w, look, tr = base[:, r * count : (r + 1) * count].contiguous().to(d), rows[:, r * count : (r + 1) * count].contiguous().to(d), lookup.to(d), own.to(d)
        T, key = torch.ones(1, device=d), torch.tensor([0x1234567890ABCDE], device=d)
        text, total = torch.zeros(1, most, dtype=torch.int32, device=d), torch.full((1,), 2, dtype=torch.int32, device=d)
        text[0, :2] = 3
        copied = copied_guesses.CopiedGuesses(3, text, total, d, library)
        anchor, before, place = torch.tensor([3], device=d), torch.tensor([3], device=d), torch.zeros(1, dtype=torch.int64, device=d)
        three, first = torch.zeros(words**3, dtype=torch.int64, device=d), torch.zeros(words**2, dtype=torch.int64, device=d)
        step, at, six = torch.zeros(2, dtype=torch.int64, device=d), torch.arange(5, device=d), torch.arange(6, device=d)

        def once():
            c.picks.trust[:5] = tr
            guess = c.draw(b, anchor, T, key, place + 1 + at)
            copied(0, most, guess, c)
            ids_in = torch.cat((anchor, guess)).to(torch.int32)
            tokens, kept = c.check(w[look[ids_in.long()]], 0, T, key, place + six, ids_in, 6)
            now = look[torch.cat((before, anchor, tokens[0]))]
            on = (six < kept).long()
            three.scatter_add_(0, (now[:6] * words + now[1:7]) * words + now[2:], on)
            first.scatter_add_(0, now[1:2] * words + now[2:3], on[:1])
            step.add_(torch.stack((kept.long()[0], kept.long()[0] * 0 + 1)))
            text[0].scatter_(0, total.long() + six, tokens[0].to(torch.int32))
            total.add_(kept)
            whole = torch.cat((before, anchor, tokens[0]))
            before.copy_(whole[kept.long()]), anchor.copy_(whole[kept.long() + 1])
            place.add_(kept)

        once()  # a new text's own launch, outside a graph
        if kind == "cpu":
            for _ in range(n - 1):
                once()
        else:
            cards.meet(d)
            graph = torch.cuda.CUDAGraph()
            with cards.one, torch.cuda.graph(graph, stream=torch.cuda.Stream(d)):
                for _ in range(50):
                    once()
            cards.meet(d)
            for i in range(n // 50):
                graph.replay()
                if i % 100 == 99:
                    torch.cuda.synchronize(d)
            torch.cuda.synchronize(d)
        return three.view(words, words, words).cpu(), first.view(words, words).cpu(), step.tolist(), copied.state.tolist(), int(c.state[2])

    out = cards.each(walk)
    same = all(torch.equal(x[0], out[0][0]) and torch.equal(x[1], out[0][1]) and x[2:] == out[0][2:] for x in out)
    three, first, (written, done), state, foreign = out[0][0].double(), out[0][1].double(), *out[0][2:]
    tests = {"first": test_five.fits(first, p), "pairs": test_five.fits(three.sum(0), p), "after two": test_five.fits(three, p)}
    print(f"LAW ({'one after another' if today else 'together'}) {done} rounds, {written} tokens ({written / done:.3f} a round), copied in {state[2]}, foreign in {foreign};"
          f" cards agree {same};", "; ".join(f"{k}: chi-square {a:.1f} of {f}, p-value {c:.3g}" for k, (a, f, c) in tests.items()))
    return same and not state[3] and not foreign and state[2] > done // 20 and all(c > 0.001 for _, _, c in tests.values()) and int(three.sum()) == written


def times(library):
    """us of one call on one card, by the text's length, the text in host memory as in the server; with a copy that is used and without one."""
    device, most, pitch = torch.device("cuda"), 524_288, 32_320
    host = torch.randint(2, 129_000, (1, most), dtype=torch.int32).pin_memory()
    totals = torch.zeros(1, dtype=torch.int32, device=device)
    copied = copied_guesses.CopiedGuesses(8, host, totals, device, library)
    coupling = SimpleNamespace(score=torch.zeros(1, 5, pitch, device=device), drawn=torch.zeros(1, 5, 2, dtype=torch.int64, device=device),
                               picks=SimpleNamespace(start=0), count=pitch, pitch=pitch)
    for n in (1_000, 128_000, 500_000):
        for used in (True, False):
            host[0, n - 40 : n] = host[0, 100:140] if used else torch.randint(2, 129_000, (40,), dtype=torch.int32)
            totals.fill_(n)
            guesses = torch.tensor([int(host[0, 140]), 7, 7, 7, 7], device=device)
            copied.started(0)
            begin, first = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            begin.record()
            copied(0, n + 1, guesses, coupling)
            first.record()
            torch.cuda.synchronize()
            assert (guesses.tolist() == host[0, 140:145].tolist()) == used
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(40):
                    copied.known.fill_(n - 4)
                    copied(0, n + 1, guesses, coupling)
            bare = torch.cuda.CUDAGraph()
            with torch.cuda.graph(bare):
                for _ in range(40):
                    copied.known.fill_(n - 4)
            spent = []
            for g in (graph, bare):
                x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                g.replay(), x.record()
                for _ in range(10):
                    g.replay()
                y.record()
                torch.cuda.synchronize()
                spent.append(x.elapsed_time(y) * 1000 / 400)
            print(f"TIMES {n} tokens, {'copied' if used else 'no copy'}: {spent[0] - spent[1]:.2f} us a round, {begin.elapsed_time(first) * 1000:.0f} us the first time")
    assert copied.state.tolist()[3] == 0


def main():
    a = argparse.ArgumentParser()
    a.add_argument("library")
    a.add_argument("kind", choices=("cpu", "cuda"))
    a.add_argument("--texts", type=int, default=300)
    a.add_argument("--law")
    a.add_argument("--today", action="store_true")
    a.add_argument("--chain", type=int, default=400)
    a.add_argument("--full", action="store_true")
    a.add_argument("--times", action="store_true")
    a.add_argument("--expect-broken", action="store_true")
    o = a.parse_args()
    library, good = bind.load(Path(o.library).resolve()), {}
    if o.texts:
        good["texts"] = texts(library, o.kind, o.texts, o.full)
    if o.law:
        count = 32_320 if o.full else 2500
        block_check.DEAD = max_coupling.DEAD = copied_guesses.DEAD = 4 * count - 1
        good["law"] = law(library, o.law, o.kind, count, o.chain, o.today)
    if o.times:
        times(library)
    ok = all(good.values())
    print("RESULT", ("OK broken and caught" if not ok else "FAIL a broken library passed") if o.expect_broken else ("OK" if ok else "FAIL"), good)
    raise SystemExit(ok if o.expect_broken else not ok)


if __name__ == "__main__":
    main()
