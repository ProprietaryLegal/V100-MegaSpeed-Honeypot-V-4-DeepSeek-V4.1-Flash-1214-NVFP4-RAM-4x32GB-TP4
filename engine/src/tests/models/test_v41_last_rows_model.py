# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LAST_ROWS in the model: what a slot keeps of a prompt, against the build without it.

Four processes play the four cards of the second board, over gloo. The model's own forward, layer
loop, attention, ring record and cut run; only the arithmetic is a stand-in, made so that a row
does not depend on how many rows stand beside it (on a card it may, in the last bit). A chat goes
through one slot: long and short turns, one-row turns, rounds, a rewind, a fork at the last
prompt's end, a new chat, a read left early. Behind every step the ring rows that must never be
read again are overwritten with NaN, so whoever reads one is found out.

"cone": the rings behind the source, the drafter's taps, the sampled row and every later step are
the same bytes as without the switch. A number: other answers by design; here nothing behind the
source reads a row before the first one run, and a prompt as short as the number is untouched.
"512+cone": the same bytes as with 512 alone, in everything that is read later."""

import dataclasses
import hashlib
import inspect
import textwrap
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from tests.models.test_exl3_hc_quarter import CONFIG, Card, Trade
from vllm.models.deepseek_v41 import hc_quarter, index_blocks, last_rows, model, prefill_fused_attn

C = CONFIG.hidden_size
WIDE = 12288  # positions of the longest chat
SCRATCH = 268435456 * C // 5120
TURN_ROWS = 641  # as the served arm has it: behind LAST_ROWS=512 a step's 576 rows are divided in the residual, whole in the projections
STAGE = next(v for v in vars(model).values() if isinstance(v, type) and "_fused_parts" in vars(v))
SKIP = 3072
PLACES = (0, 1, 2, 3, 7, 15, 31, 47, 63, 64, 95, 111, 120, 125, 126, 127)  # of a window's 128: 0 is 127 rows back
ROUNDED = False  # the build under test is a cone
LANES = []  # the row counts whose attention went through ATTN_LANE


@dataclasses.dataclass(frozen=True)
class Form:
    """The switches of a build that touch what the cut touches."""

    hc_rows: bool = True
    edges: bool = True
    quarter: bool = True  # HC_QUARTER, with PP_IN_PLACE and PP_OWN_QUARTER's hand-in
    let_go: bool = True
    exchange: bool = True
    own_norms: bool = True  # NORM_ROWS and QKV_ROWS, shared from TURN_ROWS rows on
    angles: bool = True
    reuse: bool = True
    skip_keys: bool = True
    own_inputs: bool = True  # OWN_INPUTS: a half's input is not gathered where a layer reads its own rows alone
    in_place: bool = True  # ATTEND_IN_PLACE
    lane: bool = True  # ATTN_LANE: the attention's launch turns queries and answers itself
    tap_rows: bool = True  # TAP_ROWS: of a chunk's taps the last 320 rows alone


FORMS = {
    "all on": Form(),
    "all off": Form(*[False] * 13),
    "rows": Form(True, False, False, False, False, True, True, True, False, True, False, True, False),
    "edges": Form(True, True, False, False, True, False, False, False, True, False, False, False, True),
}


# -- arithmetic that works row by row, bit by bit -------------------------------------------
def bend(x):
    return x / (1 + x.abs())


def mixes(hidden, fn, scale, base, part=None):
    h = hidden if part is None else hidden[part]
    pre = bend((h * fn).sum(-1) * scale)
    return pre, pre + base, pre[:, :, None] * 0.25 + base[None, None]


def collapse(hidden, pre, norm):
    return bend((hidden * pre[..., None]).sum(1) * norm).half()


def expand(y, hidden, post, comb, inplace=False):
    new = bend((hidden[:, None] * comb[..., None]).sum(2) + y[:, None].float() * post[..., None])
    return hidden.copy_(new) if inplace else new


def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
    assert len(hidden) == len(y) == len(post) == len(comb) == len(pre)
    expand(y, hidden, post, comb, inplace=True)
    return collapse(hidden, pre, norm), None if fn is None else mixes(hidden, fn, scale, base)


def by_row(x, row):
    """Rope and its inverse: a row's own factor. ``row`` may be longer, as a kernel would not see."""
    row = row[: len(x)].to(x.dtype)
    return x * row.view(-1, *[1] * (x.ndim - 1))


class Exchange:
    """RowsExchange: between open and close a sum is good on this card's rows alone, and counted."""

    def __init__(self, card):
        self.card, self.tokens, self.calls = card, None, 0

    def open(self, tokens):
        assert self.tokens is None
        self.tokens, self.calls = tokens, 0

    def close(self, calls):
        assert self.calls == calls and self.tokens is not None, (self.calls, calls)
        self.tokens = None

    def carries(self, local, tokens):
        return False

    def sum(self, y):
        # Every card's share counts in every row: a row that one card has wrong is wrong on all four.
        shares = y.float()
        dist.all_reduce(shares)
        y = (shares / 4).half()  # four equal shares give y back, bit by bit
        if self.tokens is None:
            return y
        self.calls += 1
        assert len(y) == self.tokens
        out = torch.full_like(y, float("nan"))
        part = model._PrefillRows.split(len(y)).part
        out[part] = y[part]
        return out


class Store:
    """The packed store of layer 20: its rows by position, and every call that wrote them."""

    def __init__(self):
        self.rows, self.keys = (torch.full((WIDE, 4), float("nan"), dtype=torch.float16) for _ in range(2))
        self.calls = []

    def _log(self, *what):
        h = hashlib.sha256()
        for t in what:
            h.update(repr(t).encode() if not torch.is_tensor(t) else t.contiguous().view(torch.uint8).numpy().tobytes())
        self.calls.append(h.hexdigest())

    def insert_compressed(self, layer, rows, positions, valid):
        assert layer == 20 and valid.all()
        self._log("rows", rows, positions)
        self.rows[positions] = rows

    def put_keys(self, keys, positions):
        self._log("keys", keys, positions)
        self.keys[positions] = keys

    def stage(self, layer, positions):
        self._log("stage", layer, positions)

    def fill_selected(self, source, topk, positions):
        assert source == 20 and len(topk) == len(positions) <= 8


def attend(q, positions, valid, cache, table, sink, *, window_block, window_ring, window_values, ratio, topk, packed, floor=0, over_query=False):
    """attend_paged_latents over the engine's own row numbers."""
    assert len(q) == len(positions) == len(valid) == len(window_values)
    if floor and len(q) < last_rows.FUSED:
        raise ValueError("no fused prompt attention")
    ids = prefill_fused_attn.window_ids(positions, valid, 256, 128)
    dead = prefill_fused_attn.dead_window(positions, floor, 128)
    if dead is not None:
        ids[: len(dead)].masked_fill_(dead, -1)
    rows = torch.cat([window_ring, window_values])[:, :4].float()
    query, out = q[:, 0, :4].float(), torch.zeros(len(q), 4)
    for d in PLACES:
        key = rows[ids[:, d].clamp_min(0)]
        out += torch.where(ids[:, d, None] >= 0, key * (0.02 + d / 4096) / (1 + (key - query).abs()), 0.0)
    store, source = packed
    assert source == 20
    for c in range(4):
        key = store.rows[topk[: len(q), c]].float()
        out += key / (3 + (key - query).abs())
    # The rows by which the cone's counts are rounded up may read what was never made: nothing reads them.
    assert out.isfinite().all() or ROUNDED, "read a row that is not there"
    out = out.half()[:, None].repeat(1, 1, 128)
    return q.copy_(out) if over_query else out


def lane(query, positions, valid, sink, angles, *, ring, values, ratio, topk, packed):
    """attn_lane.attend: the queries come not turned, the answer goes turned back; no row is dead to it."""
    LANES.append(len(query))
    out = attend(by_row(query, angles), positions, valid, None, None, sink, window_block=16, window_ring=ring, window_values=values,
                 ratio=ratio, topk=topk, packed=packed)  # fmt: skip
    return NS(view=lambda *_: by_row(out, angles))


class Attention(model.V41Attention):
    """One layer of the second board: the model's forward over the stand-ins."""

    def __init__(self, i, shared, slot, exchange):
        torch.nn.Module.__init__(self)
        self.layer, self.shared, self.slot, self.exchange = i, shared, slot, exchange
        self.ratio, self.heads, self.groups, self.rank, self.source = 1, 1, 1, exchange.card.rail, 20
        self.ring_window, self.anchor_ring, self.export_rows = i > 20, i == 20, False
        self.window_ring = torch.full((256, 512), float("nan"), dtype=torch.float16)
        w = torch.randn(12, C, generator=torch.Generator().manual_seed(500 + i))
        low = lambda x, a: bend(sum(x[:, j : j + 1].float() * w[a : a + 4, j] for j in range(0, C, 3))).half()  # noqa: E731
        self.wq_a, self.wkv = lambda x: low(x, 0), lambda x: low(x, 4).repeat(1, 128)
        self.wq_b = lambda q: (q * 1.5).repeat(1, 128)
        self.q_norm, self.kv_norm = Norm(0.875), Norm(1.125)
        self.attn_sink = None
        if i == 20:
            self.compressor = lambda x, positions: low(x, 8)
            self.window_cache = NS(kv_cache=None, metadata=lambda: slot.metadata)
            shared.layers[20] = self
        if i in CONFIG.index_source_layer_ids:
            self.indexer = Indexer()

    def _write_window(self, window, positions, valid, metadata):
        self.shared.store._log("paged", window, positions)

    def _project_quantized(self, output, *, local_wo=False):
        y = output.view(len(output), -1)[:, :4].repeat(1, C // 4)
        return self.exchange.sum((y * (1 + self.layer / 64)).half())

    project_output = _project_quantized


class Norm:
    eps = None

    def __init__(self, weight):
        self.weight = weight

    def __call__(self, x):
        return x * self.weight


class Indexer:
    k_cache = None

    def prepare_keys(self, latent, positions, valid, table, ratio, store, layer):
        store.put_keys(latent * 0.5, positions)
        return latent * 0.5

    def __call__(self, x, qr, positions, valid, table, cache, ratio, store, source, angles, asked, limit):
        assert asked is None
        if limit.makes:  # VLLM_V41_INDEX_BLOCKS: a row's pool is here the row's position
            limit.pools._made(positions, index_blocks.Pools(positions.clone(), positions) if len(x) > 8 else index_blocks.Kept())
        else:
            made = limit.pools.made(positions)
            assert made == index_blocks.Kept() if len(x) <= 8 else torch.equal(made.lists, positions)
        assert len(x) == len(qr) == len(positions) == len(valid)
        turned = by_row(qr.float(), table[positions] if angles is None else angles)
        return (turned[:, :4].abs() * 4096).long() * 7 % (positions[:, None] + 1)


def install(card, form, set_=setattr):
    exchange = Exchange(card)

    def reuse(output, positions, table, groups, angles):
        return by_row(output, table[positions] if angles is None else angles)

    for name, value in dict(
        _HC_ROWS=form.hc_rows, _EDGE_ROWS=form.edges, _LET_GO=form.let_go, _SKIP_SPLIT=form.edges, _SKIP_KEYS=form.skip_keys,
        _ROWS_EXCHANGE=form.exchange, _NORM_ROWS=form.own_norms, _QKV_ROWS=form.own_norms, _PREFILL_SCRATCH_REUSE=form.reuse,
        FUSE_ATTN_PREP=True, FUSE_ATTN_POST=form.reuse, _HC_FUSED=True, _LEAN_HANDOFF=True, _PUSH_HC6=False, _PRED_STATS=False,
        _PREFETCH_HINTS=False, _EMPTY_CACHE_TOKENS=0, _GRAPH_SETTINGS="",
        hc_mixes=mixes, collapse_hc=collapse, expand_hc=expand, hc_transition=transition,
        attend_paged_latents=attend, attn_prep=lambda *_: None, attn_post=lambda *_: None, reuse_attention_output=reuse,
        turn=by_row, apply_rope=lambda x, positions, table, inverse=False: by_row(x, table[positions]),
        attention_qdq=lambda x, inplace=False: (x * 64).round() / 64, insert_window_ring=insert,
        _split_projections=lambda x: isinstance(x, model._OwnRows) or len(x) >= TURN_ROWS, _splits_count=lambda rows: rows >= TURN_ROWS,
        _OWN_INPUTS=form.own_inputs, _ATTEND_IN_PLACE=form.in_place, _ATTN_LANE=form.lane,
        tensor_model_parallel_all_gather=card.gather, get_tensor_model_parallel_rank=lambda: card.rail,
        get_tensor_model_parallel_world_size=lambda: 4,
    ).items():  # fmt: skip
        assert hasattr(model, name), name
        set_(model, name, value)
    set_(model.dense_tm, "fused", lambda *_: None)
    set_(hc_quarter, "ON", form.quarter)
    set_(model.attn_lane, "attend", lane)
    set_(model.draft_context, "_kept", 320 if form.tap_rows else None)
    set_(torch.cuda, "is_current_stream_capturing", lambda: False)
    import vllm.distributed as distributed

    group = NS(device_communicator=NS(pynccl_comm=Trade(card), rows_exchange=exchange))
    set_(distributed, "get_tp_group", lambda: group)
    return exchange


def insert(ring, values, positions, valid):
    assert len(values) == len(positions) == len(valid) and valid.all()
    ring[positions[-256:] % 256] = values[-256:]


class Slot:
    """One chat slot on one card, as the worker keeps it."""

    def __init__(self, card, form, rule):
        from vllm.models.deepseek_v41.contract import stage_plans
        from vllm.v1.core.sched.v41_multi_seq import RingTrack

        self.card, self.form, self.rule = card, form, rule
        exchange = install(card, form)
        self.track, self.snap = RingTrack(SKIP, rule), None
        shared = model._SharedAttention()
        shared.store = Store()
        g = torch.Generator().manual_seed(7)
        self.text = torch.randn(4099, 4, C, generator=g), torch.rand(4099, 4, generator=g)
        window, compressed = 1 + torch.arange(WIDE) % 61 / 256.0, 1 - torch.arange(WIDE) % 53 / 256.0
        self.stage = object.__new__(STAGE)
        self.stage.__dict__.update(
            config=CONFIG, stage=stage_plans(CONFIG, (0, 20))[1], start_layer=20, end_layer=40, replica_start=20,
            layers=[self.layer(i, shared, exchange) if i >= 20 else None for i in range(40)],
            aux_hidden_state_layers=(37, 38, 39), window_rope=window, compressed_rope=compressed,
            norm=NS(weight=torch.linspace(-1, 1, C)), tail_engram=None, tail_side=None, start_side=None, engram_io=None,
            step_rope=NS(fill=lambda at, w, c: torch.stack([w[at], c[at]])) if form.angles else None,
            pp_boundary_tap=None, v41_slots=None, hash_state=None, _v41_shared=shared,
            pending_length=torch.zeros(1), pending_position=torch.zeros(1), pending_prefill=torch.zeros(1),
            _v41_skip_eligible=True, _v41_skip_after=20, _v41_skip_steps=0, _v41_last_steps=0, _v41_skip_layer=None,
            _v41_last_rows=None, _v41_opens_text=False, _v41_prev_skips=False, _v41_enters_inside=False,
            _v41_leaves_inside=False, _v41_cut_within=frozenset(),
        )  # fmt: skip
        self.rings = {i: self.stage.layers[i].attn.window_ring for i in range(20, 40)}
        blocks = object.__new__(index_blocks.IndexBlocks)
        blocks.forward = shared
        shared.limits = index_blocks.limits(blocks, 20, [i for i in CONFIG.index_source_layer_ids if i > 20])
        self.store = shared.store
        self.ids = torch.full((WIDE,), -1)

    def layer(self, i, shared, exchange):
        g = torch.Generator().manual_seed(i)
        w = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

        def ffn(x, opens=False):
            y = (bend(x.float()) * 0.5).half()
            if opens:
                assert self.at == 0
                y[0] = 0.25
            self.card.block[self.card.front :] = 0xFF
            return exchange.sum(y)

        return NS(
            engram=None, attn=Attention(i, shared, self, exchange), ffn=ffn,
            attn_norm=NS(weight=w(C)), ffn_norm=NS(weight=w(C)),
            hc_attn_fn=w(4, C), hc_attn_scale=0.25, hc_attn_base=w(4),
            hc_ffn_fn=w(4, C), hc_ffn_scale=0.25, hc_ffn_base=w(4),
        )  # fmt: skip

    def start(self, at):
        path = self.track.start(at).name
        if path == "FRESH":
            for ring in self.rings.values():
                ring.fill_(float("nan"))
        elif path == "RESTORE":
            for i, ring in self.rings.items():
                ring.copy_(self.snap[i])
        return path

    def step(self, start, new, prompt_len):
        """One forward; what anything later may read of it."""
        rows, end = len(new), start + len(new)
        self.at, self.ids[start:end] = start, new
        prompt = start < prompt_len
        cut = None if self.rule is None else last_rows.plan(self.rule, start, rows, prompt_len, self.track.lo)
        skips = prompt and (end <= prompt_len - SKIP or (cut is not None and cut.skips))
        self.metadata = NS(
            slot_mapping=torch.arange(rows), is_prefilling=torch.tensor([prompt]), block_size=16, block_table=None
        )
        positions = torch.arange(start, end)
        which = (new * 31 + positions) % 4099
        hidden, pre = (t[which] for t in self.text)
        edges = hc_quarter.FEWEST <= rows <= 4092 and self.form.quarter
        given = model.IntermediateTensors({"hidden": hidden, "pre": pre})
        if edges:
            part = model._PrefillRows.split(rows).part
            room = hc_quarter.room().rows(part.stop - part.start).copy_(hidden[part])
            given = hc_quarter.OwnRows({"hidden": room, "pre": pre})
        self.stage.opens_text_bind(start == 0)
        self.stage.prefill_skip_bind(skips)
        self.stage.last_rows_bind(None if skips else cut)
        try:
            result, taps = self.stage.forward(None, positions, None, given)
        finally:
            self.stage.last_rows_bind(None)
            self.stage.prefill_skip_bind(False)
        assert result.shape == (rows, C) and all(len(t) == rows for t in taps) and len(taps) == 3
        if self.form.tap_rows and self.form.hc_rows and rows >= max(321, hc_quarter.FEWEST):
            assert all(isinstance(t, model.draft_context.LastRows) and t.kept.shape == (320, C) for t in taps)
        shared = self.stage._v41_shared
        assert shared.floor == 0 and shared.pools is None is shared.topk, "a step's memory may be lent for that step alone"
        if self.track.forward(start, rows, prompt_len):
            self.snap = {i: ring.clone() for i, ring in self.rings.items()}
        out = {"store": self.store.calls[:], "ring 20": self.ring(20, max(0, end - 256))}
        self.store.calls.clear()
        lo = self.track.lo
        for i in range(21, 40):
            # behind a prompt, and with a number always: the rows before the first good one;
            # with a cut also those whose keys this layer did not make
            first = lo
            if end < prompt_len:
                first = self.rule.looks_from(lo, end, prompt_len) if isinstance(self.rule, last_rows.Replay) else 0
            if cut is not None and cut.of(i - 1) < rows:
                first = max(first, end - cut.of(i - 1))
            bad = torch.arange(end)[max(0, end - 256) : min(first, end)]
            self.rings[i][bad % 256] = float("nan")
        for i in range(21, 40):
            out[f"ring {i}"] = lo, self.ring(i, min(lo, end))  # the rows the record calls good
        if end >= prompt_len:
            first = max(start, min(lo, end - 1)) if prompt else start
            # the drafter reads 252 rows before a turn's end (its window and the longest rewind)
            tapped = max(first, end - 252) if prompt else start
            for i, tap in enumerate(taps):
                out[f"tap {i}"] = tap[tapped - start : rows].clone()
            out["result"] = result[-1:].clone() if prompt else result.clone()
        for name, value in out.items():
            for t in value if isinstance(value, tuple) else (value,):
                assert not torch.is_tensor(t) or t.isfinite().all(), (
                    f"{name} of [{start}, {end}), prompt {prompt_len}, {cut}: read a row that is not there"
                )
        return out

    def ring(self, layer, first):
        at = torch.arange(first, self.track.end)
        return self.rings[layer][at % 256][:, :4].clone()


def script(back):
    """One slot's life: (where a request starts, its new rows, the rounds of its answer).
    ``back``: how far before the last row a turn may start."""
    g = torch.Generator().manual_seed(3)
    words = lambda n: torch.randint(0, 4099, (n,), generator=g)  # noqa: E731
    # None: where the last round ended; "snap": the last prompt's end; -1 rounds: the read is left before its last chunk
    lives = [
        (0, 9000, 2), (None, 893, 40), ("snap", 640, 1), (None, 1, 2), (None, 200, 1), (None, 100, 1), (None, 65, 1), (-min(back, 100), 340, 1),
        (0, 500, 1), (None, 17, 0), (None, 4181, 2), (None, 3000, 0), (0, 4500, 1), (0, 9000, -1), (0, 1, 1), (None, 5200, 1),
        (None, 800, 0), (-back, 300, 1), (None, 256, 1),
    ]  # fmt: skip
    return words, lives


def live(card, form, rule, back):
    """Every step of the script, one after the other."""
    global ROUNDED
    ROUNDED = isinstance(rule, last_rows.Cone | last_rows.Both)
    slot = Slot(card, form, rule)
    words, lives = script(back)
    end = snap = 0
    for at, new, rounds in lives:
        start = {None: end, "snap": snap}.get(at, at)
        start = (end + start if start < 0 else start) // 16 * 16
        path = slot.start(start)
        assert path == ("FRESH" if start == 0 else "RESTORE" if at == "snap" else "LIVE"), (path, at)
        prompt_len, text = start + new, words(new)
        chunks = [(p, min(4092, prompt_len - p)) for p in range(start, prompt_len, 4092)]
        for p, rows in chunks if rounds >= 0 else chunks[:-1]:
            yield (at, new, p), slot.step(p, text[p - start :][:rows], prompt_len)
            end = p + rows
        snap = end if rounds >= 0 else snap
        for n in range(rounds):
            yield (at, new, "round", n), slot.step(end, words(6), prompt_len)
            end += 1 + n % 6


def same(want, got):
    """What the second build says is good is the same bytes in the first."""
    assert want.keys() == got.keys()
    for name, a in want.items():
        b = got[name]
        if isinstance(a, tuple):
            (_, a), (_, b) = a, b
        if torch.is_tensor(a):
            a = a[len(a) - len(b) :] if len(b) <= len(a) else a
            a, b = a.contiguous().numpy().tobytes(), b.contiguous().numpy().tobytes()
        assert a == b, f"{name} differs"


# -- builds broken on purpose ----------------------------------------------------------------
def rewrite(owner, name, old, new):
    source = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    assert source.count(old) == 1, (name, old, source.count(old))
    space = {}
    exec(source.replace(old, new), vars(model), space)  # noqa: S102 - our own source with one word changed
    setattr(owner, name, space[name])


def fewer_rows():
    real = last_rows.Cone.need
    last_rows.Cone.need = lambda self, layer: max(1, real(self, layer) - last_rows.PASS)


def leading_keys_lost():
    rewrite(model.V41Attention, "forward", "self.window_ring, window[:lead], positions[:lead], valid[:lead]",
            "self.window_ring, window[:0], positions[:0], valid[:0]")  # fmt: skip


def quarters_one_row_off():
    real = model._PrefillRows._carry

    def carry(self, mine, to, keep, split):
        real(self, mine, to, keep, split)
        if to.ndim == 3:
            to.copy_(to.roll(1, 0))

    model._PrefillRows._carry = carry


def mixes_one_row_off():
    real = model._PrefillRows._carry

    def carry(self, mine, to, keep, split):
        real(self, mine, to, keep, split)
        if to.ndim == 2:
            to.copy_(to.roll(1, 0))

    model._PrefillRows._carry = carry


def topk_not_cut():
    rewrite(model._SharedAttention, "keep_last", "self.topk[lead:]", "self.topk")


def angles_not_cut():
    rewrite(model._SharedAttention, "keep_last", "self.angles[:, lead:]", "self.angles")


def todays_record():
    last_rows.Cone.good_from = lambda self, lo, start, rows, prompt_len: lo


def text_opens_twice():
    rewrite(STAGE, "_fused_parts", "first_split, opens = i, False", "first_split = i")


def taps_not_moved():
    real = model._tap_behind_zeros

    def off(tap, tokens):
        tap = real(tap, tokens)
        whole = model.draft_context.LastRows
        return whole(tap.kept.roll(-1, 0), tokens) if isinstance(tap, whole) else tap.roll(-1, 0)

    model._tap_behind_zeros = off


def positions_not_cut():
    rewrite(STAGE, "_fused_parts", "positions = positions[here - gives :]", "positions = positions[:gives]")


def mask_one_row_late():
    real = prefill_fused_attn.dead_window
    prefill_fused_attn.dead_window = lambda positions, floor, window: real(positions, max(0, floor - 1), window)


def no_mask():
    prefill_fused_attn.dead_window = lambda *_: None


def one_card_has_others_rows_wrong():
    """Its own quarter is right, so nothing of its own shows it."""
    real = attend

    def off(q, *args, **more):
        out = real(q, *args, **more)
        if dist.get_rank() == 2 and len(out) >= 1024:
            own = out[(part := model._PrefillRows.split(len(out)).part)].clone()
            out += 0.5
            out[part] = own
        return out

    globals()["attend"] = off


BROKEN = [
    ("cone", f) for f in (
        fewer_rows, leading_keys_lost, quarters_one_row_off, mixes_one_row_off, topk_not_cut, angles_not_cut,
        todays_record, text_opens_twice, taps_not_moved, positions_not_cut, one_card_has_others_rows_wrong,
    )
] + [("128", f) for f in (mask_one_row_late, no_mask)] + [("512+cone", f) for f in (fewer_rows, taps_not_moved)]  # fmt: skip


def run(rank, path, out, kept, form, text, spoil):
    import os

    os.environ["VLLM_V41_MHC_PREFILL"] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=path, rank=rank, world_size=4)
    front = hc_quarter.room_bytes(C)
    card = Card(rank, NS(cpu_group=None), None, torch.full((front + SCRATCH,), 0xFF, dtype=torch.uint8), front)
    if FORMS[form].quarter:
        hc_quarter.ON = True
        hc_quarter.lay(card.block, C)
    rule = last_rows.parse(text)
    # a turn starts 16 to 31 rows back where the cache found the chat; with 128 rows no earlier
    back = 16 if text == "128" else 124
    before = last_rows.Replay(rule.rows) if isinstance(rule, last_rows.Both) else None  # what the build is held against
    today = kept / f"{form}-{back}-{rank}{'-number' if before else ''}"
    if not today.exists():
        torch.save(list(live(card, FORMS[form], before, back)), today)
    dist.barrier()
    today = torch.load(today)
    if spoil:
        spoil()
    seen = 0
    if isinstance(rule, last_rows.Cone | last_rows.Both):
        for (step, want), (again, got) in zip(today, live(card, FORMS[form], rule, back), strict=True):
            assert step == again
            try:
                same(want, got)
            except AssertionError as e:
                raise AssertionError(f"step {step}: {e}") from None
            seen += len(got)
    else:
        for (step, want), (again, got) in zip(today, live(card, FORMS[form], rule, back), strict=True):
            # what layer 20 stores of every row does not depend on the rows it gives
            assert step == again and want["store"] == got["store"], f"step {step}: the store differs"
            same({"ring 20": want["ring 20"]}, {"ring 20": got["ring 20"]})
            seen += len(got)
    assert bool(LANES) == FORMS[form].lane and all(rows in LANES for rows in (2560, 256) if FORMS[form].lane and text == "cone")
    dist.barrier()
    dist.destroy_process_group()
    (out / f"{rank}").write_text(str(seen))


@pytest.fixture(scope="module")
def kept(tmp_path_factory):
    """What the build without the switch did, once for all tests of a form."""
    return tmp_path_factory.mktemp("today")


@pytest.fixture
def board(tmp_path, kept, monkeypatch):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    def cards(form, text, spoil=None):
        torch.multiprocessing.spawn(run, args=((tmp_path / "store").as_uri(), tmp_path, kept, form, text, spoil), nprocs=4)
        return {p.name: int(p.read_text()) for p in tmp_path.iterdir() if p.name.isdigit()}

    return cards


@pytest.mark.parametrize("form", FORMS)
def test_the_cone_keeps_every_byte_that_is_read_later(board, form):
    seen = board(form, "cone")
    assert len(seen) == 4 and min(seen.values()) > 1000


@pytest.mark.parametrize(("form", "text"), [*((form, "128") for form in FORMS), ("all on", "512")])
def test_a_number_reads_no_row_before_its_first(board, form, text):
    assert len(board(form, text)) == 4


@pytest.mark.parametrize("form", ("all on", "all off"))
def test_the_cone_of_a_number_gives_the_number_s_bytes(board, form):
    seen = board(form, "512+cone")
    assert len(seen) == 4 and min(seen.values()) > 1000


def quarter_of_another_card():
    real = last_rows.held
    model.last_rows.held = lambda rows, rank: real(rows, (rank + 1) % 4 if rows == 576 else rank)


def run_short(rank, path, out, text, spoil):
    """The same number with VLLM_V41_QUARTER_FROM=266 and without: every byte that anything reads."""
    import os

    os.environ["VLLM_V41_MHC_PREFILL"] = "1"
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=path, rank=rank, world_size=4)
    card = Card(rank, NS(cpu_group=None), None, torch.full((hc_quarter.room_bytes(C) + SCRATCH,), 0xFF, dtype=torch.uint8), hc_quarter.room_bytes(C))
    hc_quarter.ON = True
    hc_quarter.lay(card.block, C)
    form, rule, seen, divided = FORMS["all on"], last_rows.parse(text), 0, []
    today = list(live(card, form, rule, 16))
    hc_quarter.FEWEST = 266
    real = model._PrefillRows.keep_last

    def keep_last(self, hidden, mix, keep, split, links, lane=None):
        divided.append((keep, split))
        return real(self, hidden, mix, keep, split, links, lane)

    model._PrefillRows.keep_last = keep_last
    if spoil:
        spoil()
    for (step, want), (again, got) in zip(today, live(card, form, rule, 16), strict=True):
        assert step == again
        try:
            same(want, got)
        except AssertionError as e:
            raise AssertionError(f"step {step}: {e}") from None
        seen += len(got)
    assert text != "512" or (576, True) in divided, divided
    dist.barrier()
    dist.destroy_process_group()
    (out / f"{rank}").write_text(str(seen))


@pytest.mark.parametrize(("text", "spoil"), [("512", None), ("128", None), ("0", None), ("512", quarter_of_another_card)], ids=lambda f: getattr(f, "__name__", f))
def test_shorter_steps_in_quarters_give_the_same_bytes(tmp_path, monkeypatch, text, spoil):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")

    def cards():
        torch.multiprocessing.spawn(run_short, args=((tmp_path / "store").as_uri(), tmp_path, text, spoil), nprocs=4)

    if spoil:
        with pytest.raises(Exception, match="differs|read a row that is not there"):
            cards()
        return
    cards()
    assert min(int(p.read_text()) for p in tmp_path.iterdir() if p.name.isdigit()) > 1000


@pytest.mark.parametrize(("text", "spoil"), BROKEN, ids=lambda f: getattr(f, "__name__", f))
def test_broken_builds_are_caught(board, text, spoil):
    # "has not chosen": INDEX_BLOCKS' own check, which now meets wrong positions before any sum is compared.
    with pytest.raises(Exception, match=r"differs|read a row that is not there|has not chosen for this step"):
        board("all on", text, spoil)
