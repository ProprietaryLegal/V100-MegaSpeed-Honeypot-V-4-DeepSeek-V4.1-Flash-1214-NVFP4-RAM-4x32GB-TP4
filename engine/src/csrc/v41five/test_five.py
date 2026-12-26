# SPDX-License-Identifier: Apache-2.0
"""five.cu through the engine's own class (block_check.BlockCheck), four cards or four CPU shards.

    test_five.py LIB cpu|cuda [--rounds N] [--chain N] [--full] [--times [--today v41emc.so]] [--expect-broken]

1. Rounds: random base logits, Markov tables, target logits, request slots taking turns; guesses that were cut off, not drawn here, drawn for the
   keyed choice, or the placeholder itself. In every other round the drafter scores a few words only, all others stand at minus infinity. Every
   token, count and kept score against the rule written out below in double precision, on every card.
2. Chain: a toy language of eight words in which target and drafter each know the last token only, live rows on; some words are out of the drafter's
   reach at some guesses. One text of N rounds, counted three ways against the target's law (chi-square): the first word of every round, every pair,
   every word given the two before it. Noise used twice shows in the last two.
--expect-broken: a library broken on purpose; the run passes if 1 or 2 fails.
"""

import argparse
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import torch

from vllm.model_executor.kernels import v41emc_bind as emc
from vllm.model_executor.kernels import v41five_bind as five
from vllm.models.deepseek_v41 import block_check, max_coupling
from vllm.models.deepseek_v41.draft_tokens import pack_embedding, pack_rows

torch.set_grad_enabled(False)
M = 0xFFFFFFFF
ACCEPT, LAST = 0x5D588B656C078965, 0x27BB2EE687B0B0FD
KEYED = 0.6  # the draft temperature of the rounds the keyed choice checks


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & M
    x = ((x ^ (x >> 15)) * 0x846CA68B) & M
    return x ^ (x >> 16)


def seed(key, place):
    key &= (1 << 64) - 1
    return mix(mix((key & M) ^ mix((key >> 32) ^ 0x9E3779B9)) ^ (place & M))


def round_seed(key, start, s):
    return mix((seed(key, start) + 0x9E3779B9 * (s + 1)) & M)


def uniform(s, v):
    return (float(mix(mix(s ^ v) ^ ((s + 0x6A09E667) & M)) >> 9) + 0.5) / (1 << 23)


def tensor_mix(x):
    low = lambda a, c: ((a * (c & 0xFFFF)) + (((a * (c >> 16)) & 0xFFFF) << 16)) & M  # noqa: E731
    x = low(x ^ (x >> 16), 0x7FEB352D)
    x = low(x ^ (x >> 15), 0x846CA68B)
    return x ^ (x >> 16)


def gumbel(s, n):
    v = torch.arange(n, dtype=torch.int64)
    h = tensor_mix(tensor_mix(s ^ v) ^ ((s + 0x6A09E667) & M))
    return -torch.log(-torch.log(((h >> 9).double() + 0.5) / (1 << 23)))


class Cards:
    def __init__(self, lib, kind, count, slots, scale, seed_, trust=None, spread=0.4, today=False):
        self.kind, self.count, self.vocab = kind, count, 4 * count
        self.gate, self.one = threading.Barrier(4, timeout=60), threading.Lock()  # one: a capture forbids most calls of the other threads
        self.dev = [torch.device("cpu" if kind == "cpu" else f"cuda:{r}") for r in range(4)]
        g = torch.Generator().manual_seed(seed_)
        weight = (torch.randn(self.vocab, 256, generator=g) * spread).to(torch.bfloat16)
        self.embed = (torch.randn(self.vocab, 256, generator=g) * 0.4).half()
        self.table, _ = pack_embedding(self.embed)
        self.code, self.row = pack_rows(weight)
        library = (emc if today else five).load(Path(lib).resolve())
        self.mail = [torch.zeros(max(five.MAIL_BYTES, emc.MAIL_BYTES) + 64, dtype=torch.uint8, device=d) for d in self.dev]
        if kind == "cuda":  # a copy opens the road between two cards
            for x in self.mail:
                for y in self.mail:
                    y.copy_(x)
        boxes = [(b.data_ptr() + 15) & ~15 for b in self.mail]
        self.trust = trust
        self.at = []
        for r, d in enumerate(self.dev):
            part = slice(r * count, (r + 1) * count)
            picks = SimpleNamespace(weight=weight[part].to(d), embed=self.embed.to(d), table=self.table.to(d), code=self.code[part].contiguous().to(d),
                                    row=self.row[part].contiguous().to(d), start=r * count, rank=r, trust=None)
            if trust is not None:
                picks.trust, picks.trust_embed = torch.zeros(10, device=d), trust[1].to(d)
                picks.row_cost = torch.full((1,), trust[0], device=d)
            with self.on(d):
                self.at.append(max_coupling.MaxCoupling(picks, slots, scale, boxes, library) if today else block_check.BlockCheck(picks, slots, scale, KEYED, boxes, library))

    def on(self, d):
        return torch.cuda.device(d) if self.kind == "cuda" else torch.no_grad()

    def meet(self, d):
        """All four threads here and every card at rest. torch keeps Python's lock while a new stream, a graph's begin or a memory release waits
        for a card, and a card may wait for a launch another thread has yet to make: so none of these beside a launch."""
        if self.kind == "cuda":
            torch.cuda.synchronize(d)
            self.gate.wait()

    def each(self, work):
        """work(rank, check, device) on the four cards at once."""
        out, wrong = [None] * 4, []

        def run(r):
            try:
                with self.on(self.dev[r]):
                    out[r] = work(r, self.at[r], self.dev[r])
            except BaseException as e:  # noqa: BLE001
                wrong.append(e)

        threads = [threading.Thread(target=run, args=(r,)) for r in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if wrong:
            raise wrong[0]
        return out


def live_rows(trust, cost):
    chain = tokens = 1.0
    best, n = 1 / (1 - 5 * cost), 0
    for k in range(5):
        chain /= 1 + math.exp(-trust[k])
        tokens += chain
        rate = tokens / (1 - (4 - k) * cost)
        if rate <= best:
            break
        best, n = rate, k + 1
    return n


def judge(lp, lq, guesses, key, start):
    """The rule: lp [n + 1, V] and lq [n, V] log laws in double precision, the n guesses that count. (guesses kept, the word behind them, how)."""
    n, c = len(guesses), [1.0]
    for i, x in enumerate(guesses):
        c.append(min(1.0, c[-1] * math.exp(float(lp[i, x] - lq[i, x]))))
    for i in range(n, -1, -1):
        rest = lp[n].exp() if i == n else (c[i] * lp[i].exp() - lq[i].exp()).clamp(min=0)
        chance = c[n] if i == n else 1.0 if c[i] == 1 else float(rest.sum() / (rest.sum() + 1 - c[i]))
        if i == 0 or uniform(round_seed(key ^ ACCEPT, start, i), 0) < chance:
            return i, int((rest.log() + gumbel(round_seed(key ^ LAST, start, 0), len(rest))).argmax()), "all" if i == n else "rest"


def rounds(lib, kind, count, n, scale, dead_id):
    g = torch.Generator().manual_seed(7)
    trust = (0.03, torch.randn(256, generator=g) * 0.3)
    cards = Cards(lib, kind, count, 3, scale, 11, trust)
    V, bad, seen = cards.vocab, [], {}
    rnd = lambda k: int(torch.randint(0, k, (1,), generator=g))  # noqa: E731
    waiting = {}
    e8 = (cards.embed.float() * cards.table[:, 1:2]).round().double()
    shift = torch.arange(0, 32, 4)
    nibble = (cards.code.view(V, 32, 1) >> shift & 15)[..., [0, 2, 4, 6, 1, 3, 5, 7]].reshape(V, 256).double() - 8
    for trial in range(n):
        slot, request = rnd(3), trial + 1
        key, place = rnd(1 << 62) - (1 << 61), rnd(500000)
        T = (1.0, 0.6, 1.3)[trial % 3]
        base = (torch.randn(5, V, generator=g) * 2.5).half()
        if trial % 7 == 3:
            base[1, dead_id] = 40.0  # the drafter draws the placeholder
        if trial % 2:  # a drafter that scores a few words only, on one card in four none
            few = torch.zeros(5, V, dtype=torch.bool)
            few.scatter_(1, base.float().topk(200).indices, True)
            few[:, count * (trial % 4) : count * (trial % 4 + 1)] = False
            few[1, dead_id] = trial % 7 == 3
            base[~few] = -torch.inf
        anchor, keyed = rnd(V), trial % 6 == 5
        own = torch.randn(5, generator=g) * 1.5 + 1.0

        def propose(r, c, d):
            if keyed:
                c.checked_elsewhere(slot, request)
            c.select(slot, request)
            c.picks.trust[:5] = own.to(d)
            return c.draw(base[:, r * count : (r + 1) * count].contiguous().to(d), torch.tensor([anchor], device=d), torch.tensor([T], device=d),
                          torch.tensor([key], device=d), torch.arange(place, place + 5, device=d))

        got = [x.cpu() for x in cards.each(propose)]
        scores = torch.cat([c.score[slot, :, :count].cpu() for c in cards.at], 1).double()
        prev, want, sure, heat = anchor, [], [], T * (KEYED if keyed else scale)
        for s in range(5):
            sure.append(float(own[s]) + float(cards.embed[prev].double() @ trust[1].double()))
            exact = base[s].double() + cards.row[:, 0].double() * float(cards.table[prev, 0]) * (nibble @ e8[prev])
            some = exact > -torch.inf
            if not torch.equal(some, scores[s] > -torch.inf) or (exact - scores[s])[some].abs().max() > 2e-4:
                bad.append(f"round {trial} guess {s}: scores off by {float((exact - scores[s])[some].abs().max()):.1e}")
            prev = int((scores[s] / heat + gumbel(seed(key, place + s) if keyed else round_seed(key, place, s), V)).argmax())
            want.append(prev)
        live = live_rows(sure, 0.03)
        show = [0 if x == dead_id else x for x in want]
        show[live:] = [dead_id] * (5 - live)
        tagged = [[x, place + s + (0 if keyed else 1 << 40)] for s, x in enumerate(want)]
        if any(x.tolist() != show for x in got) or any(c.drawn[slot].tolist() != tagged for c in cards.at):
            bad.append(f"round {trial}: guesses {[x.tolist() for x in got]} want {show}")
        waiting[slot] = (scores / heat, want, show, key, place, T, scores, keyed)
        slot = list(waiting)[rnd(len(waiting))]
        q, drawn, shown, key, place, T, near, keyed = waiting.pop(slot)
        rows = 6 if trial % 4 else 1 + rnd(6)
        shown = shown[: rows - 1]
        strange = 5
        if trial % 11 == 5 and rows > 2:
            shown[1], strange = (shown[1] + 1) % (V - 1), 1  # not the drafter's
        if keyed or trial % 13 == 6:
            strange = 0  # another round's guesses, or drawn for the keyed choice
        target = (torch.cat([near, near[:1]])[:rows].nan_to_num(neginf=-3.0) + torch.randn(rows, V, generator=g).double() * (0.4, 1.5, 0.0)[trial % 5 % 3]).half()
        if trial % 7 == 3 or trial % 7 == 4:
            target[1:2, dead_id] = 42.0
        at = place - 1 + (1 if trial % 13 == 6 else 0)
        before = int(cards.at[0].state[2])

        def verify(r, c, d):
            return c.check(target[:, r * count : (r + 1) * count].contiguous().to(d), slot, torch.tensor([T], device=d), torch.tensor([key], device=d),
                           torch.arange(at, at + rows, device=d), torch.tensor([0, *shown], dtype=torch.int32, device=d), 6)

        out = [(t[0].tolist(), int(k)) for t, k in cards.each(verify)]
        lp, lq = (target.double() / T).log_softmax(1), q.log_softmax(1)
        count_of, odd = 0, False
        while count_of < rows - 1 and shown[count_of] != dead_id and count_of != strange and not odd:
            odd = drawn[count_of] == dead_id
            count_of += 1
        foreign = count_of == strange < rows - 1 and not odd and shown[count_of] != dead_id
        kept, word, how = judge(lp, lq, drawn[:count_of], key, at + 1)
        if odd and kept == count_of:
            kept, word, how = kept - 1, dead_id, "given"
        right = (shown[:kept] + [word] + [0] * (5 - kept), kept + 1)
        seen[how, count_of, kept] = seen.get((how, count_of, kept), 0) + 1
        if any(x != right for x in out):
            bad.append(f"round {trial} ({how}, rows {rows}, {count_of} guesses): {out} want {right}")
        if int(cards.at[0].state[2]) - before != foreign:
            bad.append(f"round {trial}: the count of foreign guesses")
        if any(c.drawn[slot, :, 1].tolist() != [-1] * 5 or slot in c._elsewhere for c in cards.at):
            bad.append(f"round {trial}: the draws are not used up")
        if trial % 3 == 0:  # the same check again: its draws are used up, so no guess counts, and the first live one is foreign
            before = int(cards.at[0].state[2])
            right = ([judge(lp, lq, [], key, at + 1)[1]] + [0] * 5, 1)
            again = [(t[0].tolist(), int(k)) for t, k in cards.each(verify)]
            if any(x != right for x in again) or int(cards.at[0].state[2]) - before != (rows > 1 and shown[0] != dead_id):
                bad.append(f"round {trial}: a second check of the same draws gave {again[0]}, want {right}")
    ends = {h: sum(v for (how, _, _), v in seen.items() if how == h) for h in ("all", "rest", "given")}
    longer = sum(v for (how, m, k), v in seen.items() if how == "rest" and k)
    print("ROUNDS", n, "ends", ends, "guesses kept", {k: sum(v for (_, _, j), v in seen.items() if j == k) for k in range(6)}, "wrong", len(bad), bad[:3])
    return not bad and all(ends.values()) and longer > 0


def fits(seen, law):
    """Counts against law x the row's total: chi-square's p-value over the cells that expect at least 5."""
    want = law * seen.sum(-1, keepdim=True)
    keep = want >= 5
    square = ((seen - want).square() / want)[keep].sum().item()
    free = int((keep.sum(-1) - 1).clamp(min=0).sum())
    return square, free, float(torch.special.gammaincc(torch.tensor(free / 2.0, dtype=torch.float64), torch.tensor(square / 2.0, dtype=torch.float64)))


def chain(lib, kind, count, n):
    """`words` tokens spread over the four shards; every other token is out of reach."""
    words, V = 8, 4 * count
    g = torch.Generator().manual_seed(21)
    ids = torch.tensor([3, count - 1, count, 2 * count - 5, 2 * count + 9, 3 * count - 1, 3 * count, V - 2])
    head = torch.randn(256, generator=g) * 0.25
    cards = Cards(lib, kind, count, 2, 1.0, 5, (0.08, head), spread=0.1)
    # The drafter's Markov part is what its table gives; the target is that drafter's law pushed about.
    e8 = (cards.embed.float() * cards.table[:, 1:2]).round().double()
    nibble = (cards.code.view(V, 32, 1) >> torch.arange(0, 32, 4) & 15)[..., [0, 2, 4, 6, 1, 3, 5, 7]].reshape(V, 256).double() - 8
    bias = torch.stack([cards.row[ids, 0].double() * float(cards.table[i, 0]) * (nibble[ids] @ e8[i]) for i in ids])
    base = torch.full((5, V), -60.0)
    base[:, ids] = torch.randn(5, words, generator=g) * 0.7
    base[:3, ids[2]] = base[1:, ids[5]] = -torch.inf
    base = base.half()
    near = bias + torch.randn(words, words, generator=g) * 0.9
    rows = torch.full((words, V), -60.0)
    rows[:, ids] = near.float()
    rows = rows.half()
    lookup = torch.zeros(V, dtype=torch.int64)
    lookup[ids] = torch.arange(words)
    p = (rows[:, ids].double()).softmax(1)
    own = torch.tensor([1.5, 0.5, 1.0, 0.0, 0.3])

    def walk(r, c, d):
        b, w, look, tr = base[:, r * count : (r + 1) * count].contiguous().to(d), rows[:, r * count : (r + 1) * count].contiguous().to(d), lookup.to(d), own.to(d)
        T, key = torch.ones(1, device=d), torch.tensor([0x1234567890ABCDE], device=d)
        anchor, before, place = torch.tensor([3], device=d), torch.tensor([3], device=d), torch.zeros(1, dtype=torch.int64, device=d)
        three, first = torch.zeros(words**3, dtype=torch.int64, device=d), torch.zeros(words**2, dtype=torch.int64, device=d)
        step, at, six = torch.zeros(3, dtype=torch.int64, device=d), torch.arange(5, device=d), torch.arange(6, device=d)

        def once():
            c.picks.trust[:5] = tr
            guess = c.draw(b, anchor, T, key, place + 1 + at)
            ids_in = torch.cat((anchor, guess)).to(torch.int32)
            tokens, kept = c.check(w[look[ids_in.long()]], 0, T, key, place + six, ids_in, 6)
            text = look[torch.cat((before, anchor, tokens[0]))]
            on = (six < kept).long()
            three.scatter_add_(0, (text[:6] * words + text[1:7]) * words + text[2:], on)
            first.scatter_add_(0, text[1:2] * words + text[2:3], on[:1])
            step.add_(torch.stack((kept.long()[0], (guess != block_check.DEAD).sum(), kept.long()[0] * 0 + 1)))
            whole = torch.cat((before, anchor, tokens[0]))
            before.copy_(whole[kept.long()]), anchor.copy_(whole[kept.long() + 1])
            place.add_(kept)

        if kind == "cpu":
            for _ in range(n):
                once()
        else:
            cards.meet(d)
            for _ in range(3):
                once()
            cards.meet(d)
            three.zero_(), first.zero_(), step.zero_()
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
        return three.view(words, words, words).cpu(), first.view(words, words).cpu(), step.tolist()

    out = cards.each(walk)
    same = all(torch.equal(x[0], out[0][0]) and torch.equal(x[1], out[0][1]) and x[2] == out[0][2] for x in out)
    three, first, (written, guessed, done) = out[0][0].double(), out[0][1].double(), out[0][2]
    tests = {"first": fits(first, p), "pairs": fits(three.sum(0), p), "after two": fits(three, p)}
    print(f"CHAIN {done} rounds, {written} tokens ({written / done:.3f} a round, {guessed / done:.2f} guesses looked at); cards agree {same};",
          "; ".join(f"{k}: chi-square {a:.1f} of {b}, p-value {c:.3g}" for k, (a, b, c) in tests.items()))
    return same and all(c > 0.001 for _, _, c in tests.values()) and int(three.sum()) == written


def times(lib, today=False):
    cards = Cards(lib, "cuda", 32320, 8, 1.0, 5, (0.03, torch.randn(256) * 0.1), today=today)

    def go(r, c, d):
        b, w = (torch.randn(5, 32320, device=d) * 3).half(), (torch.randn(6, 32320, device=d) * 3).half()
        T, key, place, one = torch.ones(1, device=d), torch.zeros(1, dtype=torch.int64, device=d), torch.arange(1, 6, device=d), torch.zeros(1, dtype=torch.int64, device=d)
        spent = []
        got = c.draw(b, one, T, key, place)
        for what in ("draw", "round"):
            cards.meet(d)
            graph = torch.cuda.CUDAGraph()
            with cards.one, torch.cuda.graph(graph, stream=torch.cuda.Stream(d)):
                for _ in range(40):
                    got = c.draw(b, one, T, key, place)
                    if what == "round":  # a check uses its draws up: only behind its own draw does it judge five guesses
                        c.check(w, 0, T, key, torch.arange(6, device=d), torch.cat((one, got)).to(torch.int32), 6)
            x, y = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            x.record(), y.record()
            cards.meet(d)
            graph.replay()
            x.record()
            for _ in range(10):
                graph.replay()
            y.record()
            cards.meet(d)
            spent.append(round(x.elapsed_time(y) * 1000 / 400, 2))
        return spent

    print("TODAY" if today else "TIMES", "us [draw, draw and check] by card (with three small copies of the test's own):", cards.each(go))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("library")
    a.add_argument("kind", choices=("cpu", "cuda"))
    a.add_argument("--rounds", type=int, default=120)
    a.add_argument("--chain", type=int, default=300)
    a.add_argument("--full", action="store_true")
    a.add_argument("--times", action="store_true")
    a.add_argument("--today", help="v41emc.so, whose launches these take the place of: its times beside them")
    a.add_argument("--expect-broken", action="store_true")
    o = a.parse_args()
    count = 32320 if o.full else 2500
    block_check.DEAD = 4 * count - 1
    good = {}
    if o.rounds:
        good["rounds"] = rounds(o.library, o.kind, count, o.rounds, 1.0, block_check.DEAD) and rounds(o.library, o.kind, count, max(40, o.rounds // 4), 0.8, block_check.DEAD)
    if o.chain:
        good["chain"] = chain(o.library, o.kind, count, o.chain)
    if o.times:
        block_check.DEAD = 129279
        max_coupling.DEAD = block_check.DEAD
        for _ in range(2):  # by turns
            times(o.library)
            if o.today:
                times(o.today, True)
    ok = all(good.values())
    print("RESULT", ("OK broken and caught" if not ok else "FAIL a broken library passed") if o.expect_broken else ("OK" if ok else "FAIL"), good)
    raise SystemExit(ok if o.expect_broken else not ok)


if __name__ == "__main__":
    main()
