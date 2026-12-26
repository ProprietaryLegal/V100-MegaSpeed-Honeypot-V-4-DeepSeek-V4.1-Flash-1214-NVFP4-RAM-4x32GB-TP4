# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_LET_GO: how many tensors of every row a prompt chunk holds while each of its parts runs, and the same bytes.

Four threads play the four cards and run the model's own loop, Engram and attention; the arithmetic of the layers is a stand-in. Counted are
storages that somebody still holds (torch's weak references), not lines of code."""

import queue
import threading
from collections.abc import Callable
from types import SimpleNamespace as NS

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.models.deepseek_v41 import model
from vllm.models.deepseek_v41.parts import Progress

C = 16
OWNER = next(v for v in vars(model).values() if isinstance(v, type) and "_fused_parts" in vars(v))


class Card(threading.local):
    """One card: its rank, and every tensor of all rows made on it."""

    rank: int
    made: dict[str, list[StorageWeakRef]]
    between: list[int]

    def note(self, kind: str, tensor: torch.Tensor) -> torch.Tensor:
        self.made.setdefault(kind, []).append(StorageWeakRef(tensor.untyped_storage()))
        return tensor

    def held(self) -> int:
        """Different storages: a view is no second one."""
        return len({ref.cdata for refs in self.made.values() for ref in refs if not ref.expired()})


class Board:
    def __init__(self) -> None:
        self.wall, self.box, self.card = threading.Barrier(4), [None] * 4, Card()
        self.mail = {(a, b): queue.Queue() for a in range(4) for b in range(4)}
        self.disabled, self.wants = False, threading.local()

    def gather(self, local: torch.Tensor, dim: int = 0) -> torch.Tensor:
        self.box[self.card.rank] = local
        self.wall.wait(20)
        full = torch.cat(list(self.box), dim)
        self.wall.wait(20)
        self.box[self.card.rank] = None
        if full.dtype != torch.float16:
            return full
        self.card.between.append(self.card.held())  # the next half's input is made: what else there is
        return self.card.note("gathered", full)

    # NCCL's messages, as _PrefillRows.trade uses them
    def group_start(self) -> None:
        self.wants.list = []

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self.mail[self.card.rank, peer].put(tensor.clone())

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self.wants.list.append((tensor, peer))

    def group_end(self) -> None:
        for tensor, peer in self.wants.list:
            got = self.mail[peer, self.card.rank].get(timeout=20)
            tensor[: len(got)].copy_(got)
        self.wants.list = []

    def run(self, work: Callable[[int], object]) -> list:
        out, errors = [None] * 4, []

        def card(rank: int) -> None:
            self.card.rank, self.card.made, self.card.between = rank, {}, []
            try:
                out[rank] = work(rank)
            except BaseException as e:  # noqa: BLE001 - raised below
                errors.append(e)
                self.wall.abort()

        threads = [threading.Thread(target=card, args=(r,)) for r in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        if errors:
            raise next((e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0])
        return out


def mixes(hidden, fn, scale, base, part=None):
    h = hidden if part is None else hidden[part]
    pre = torch.tanh((h * fn).sum(-1) * scale)
    return pre, pre + base, pre - base


def collapse(hidden, pre, norm):
    return torch.tanh((hidden * pre[..., None]).sum(1) * norm).half()


def expand(y, hidden, post, comb, inplace=False):
    new = torch.tanh(hidden * comb[..., None] * 0.5 + y[:, None].float() * post[..., None])
    return hidden.copy_(new) if inplace else new


def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
    expand(y, hidden, post, comb, inplace=True)
    return collapse(hidden, pre, norm), None if fn is None else mixes(hidden, fn, scale, base)


@pytest.fixture
def board(monkeypatch: pytest.MonkeyPatch) -> Board:
    board = Board()
    monkeypatch.setenv("VLLM_V41_MHC_PREFILL", "1")
    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _SKIP_SPLIT=False, _PUSH_HC6=False, _PRED_STATS=False, _PREFETCH_HINTS=False, _LEAN_HANDOFF=True,
        hc_mixes=mixes, collapse_hc=collapse, expand_hc=expand, hc_transition=transition, _rows_exchange=lambda: None,
        tensor_model_parallel_all_gather=board.gather, get_tensor_model_parallel_rank=lambda: board.card.rank,
        get_tensor_model_parallel_world_size=lambda: 4,
    ).items():  # fmt: skip
        monkeypatch.setattr(model, name, value)
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: NS(device_communicator=NS(pynccl_comm=board)))
    return board


def layer(i: int, card: Card, seen: list, counts: list) -> NS:
    g = torch.Generator().manual_seed(i)
    w = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

    def attn(x, positions, table):
        seen.append(x.clone())
        counts.append((i, "attn", card.held()))
        return card.note("y", torch.cos(x.float().cumsum(0) + i).half())  # every row reads the rows before it

    def ffn(x):
        seen.append(x.clone())
        counts.append((i, "ffn", card.held()))
        return card.note("y", (x.float().tanh() * 0.5).half())

    def engram(hidden, io, valid, edges):
        counts.append((i, "engram", card.held()))
        hidden[edges.part] += i * 0.01
        return hidden

    attn.ratio = 1
    return NS(
        engram=engram if i in (1, 14) else None, attn=attn, ffn=ffn, attn_norm=NS(weight=w(C)), ffn_norm=NS(weight=w(C)),
        hc_attn_fn=w(4, C), hc_attn_scale=0.25, hc_attn_base=w(4), hc_ffn_fn=w(4, C), hc_ffn_scale=0.25, hc_ffn_base=w(4),
    )  # fmt: skip


def loop(board: Board, monkeypatch, on: bool, rows: int, first: int, last: int, halves: bool | None) -> list:
    monkeypatch.setattr(model, "_LET_GO", on)

    def work(rank: int):
        seen, counts = [], []
        stage = object.__new__(OWNER)
        stage.__dict__.update(
            layers=[layer(i, board.card, seen, counts) for i in range(40)], start_layer=first, end_layer=last,
            _v41_skip_layer=None, _v41_has_metadata=True, aux_hidden_state_layers=(), compressed_rope=None, window_rope=None,
            tail_engram=None, engram_io=None, start_side=None, pp_boundary_tap=None, norm=NS(weight=torch.linspace(-1, 1, C)),
            stage=NS(sends=("hidden", "pre"), export_source=None, sends_engram=None, tail_engram=None),
        )  # fmt: skip
        g = torch.Generator().manual_seed(rows)
        hidden, pre = torch.randn(rows, 4, C, generator=g), torch.rand(rows, 4, generator=g)
        parts = stage._fused_parts(hidden, None, pre, object(), None, [], halves)
        while True:
            try:
                assert isinstance(next(parts), Progress)
                counts.append((-1, "between", board.card.held()))
            except StopIteration as end:
                out = end.value
                break
        part = model._PrefillRows.split(rows).part
        result = [out] if last == 40 else [out.tensors["hidden"][part].clone(), out.tensors["pre"].clone()]
        del out
        counts.append((-1, "transition", max(board.card.between)))
        return seen, result, counts

    return board.run(work)


@pytest.mark.parametrize("rows", [768, 877, 4092])
@pytest.mark.parametrize(("first", "last"), [(0, 20), (20, 40)])
def test_the_loop_holds_one_and_the_bytes_stay(board, monkeypatch, rows, first, last):
    off, on = (loop(board, monkeypatch, switch, rows, first, last, None) for switch in (False, True))
    for rank in range(4):
        assert len(on[rank][0]) == 2 * (last - first)
        assert all(torch.equal(a, b) for a, b in zip(on[rank][0], off[rank][0], strict=True))
        assert all(torch.equal(a, b) for a, b in zip(on[rank][1], off[rank][1], strict=True))
        # An attention or a layer's experts read one tensor of all rows; an Engram reads none.
        # Between two halves there is the output of the one, not the input it came from.
        found = {(kind, n) for _, kind, n in on[rank][2]}
        assert found == {("attn", 1), ("ffn", 1), ("transition", 1)} | ({("engram", 0)} if not first else set())
        was = {(i, kind): n for i, kind, n in off[rank][2]}
        assert was[first + 5, "attn"] == 2 and was[first + 5, "ffn"] == 3  # the last output, and the input before it
        assert first or was[14, "engram"] == 2
        assert was[-1, "transition"] == 3  # behind the experts: their output, their input, and the attention's still in ``state``


def test_between_two_pieces_only_what_the_next_one_reads(board, monkeypatch):
    for *_, counts in loop(board, monkeypatch, True, 877, 0, 20, True):
        assert {n for _, kind, n in counts if kind == "between"} <= {0, 1}


@pytest.mark.parametrize("rows", [877, 4092])
def test_the_engram_holds_two_at_most(board, monkeypatch, rows):
    wide = 20  # a rank's columns

    def once(rank: int):
        card = board.card

        def lookup(channel, tokens):
            return card.note("rows", torch.arange(tokens * 6, dtype=torch.float32).view(tokens, 6).sin().half())

        def wkv(embedding):
            return card.note("local", torch.cat([(embedding[:, :5] * (rank + 1 + j)) for j in range(wide // 5)], 1))

        whole = model._PrefillRows.split(rows)

        class Rows(type(whole)):
            def trade(self, local):
                logs[rank].append(("trade", card.held()))
                return card.note("parts", super().trade(local))

        split = Rows(whole.tokens, whole.width, whole.part)
        engram = NS(channel=1, wkv=wkv, q_weight=torch.arange(4.0), k_weight=torch.ones(4))
        x = torch.zeros(rows, 4, C)
        model.V41Engram.forward(engram, x, NS(few=None, runtime=NS(lookup=lookup)), torch.arange(rows) % 2 == 0, split)
        return x[whole.part].clone()

    def gate(x, projected, q, k, valid, *, inplace):
        logs[board.card.rank].append(("gate", board.card.held()))
        assert inplace and len(valid) == len(x) == len(projected)
        x += projected.float().sum(1)[:, None, None] * q[None, :, None] + valid[:, None, None]
        # every rank's columns, in the order of the ranks
        assert torch.equal(projected[:, 0] * 4, projected[:, 3 * wide])

    monkeypatch.setattr(model, "apply_engram_gate", gate)
    results = {}
    for on in (False, True):
        logs = {r: [] for r in range(4)}
        monkeypatch.setattr(model, "_LET_GO", on)
        results[on] = board.run(once)
        # The table's rows and this card's columns; with the switch the columns alone, and at the gate only the joined
        # tensor, which is not counted here.
        for rank in range(4):
            assert logs[rank][0] == ("trade", 1 if on else 2) and (logs[rank][1][1] == 0 if on else logs[rank][1][1] >= 1), logs[rank]
    assert all(torch.equal(a, b) for a, b in zip(results[False], results[True], strict=True))


@pytest.mark.parametrize("indexes", [True, False])
def test_the_query_is_made_behind_the_index_selection(monkeypatch, indexes):
    rows, card = 4092, Card()
    results = {}
    for on in (False, True):
        card.rank, card.made, log = 0, {}, []

        def index(x, qr, *_):
            log.append(("index", card.held()))
            return qr[:, :2] + 1

        def attend(query, positions, valid, *_, **arguments):
            log.append(("attend", card.held()))
            topk = arguments["topk"].float().sum(1)
            return query * 2 + topk[:, None, None].half()

        def wq_b(qr):
            log.append(("query", card.held()))
            return card.note("query", torch.cat([qr * (k + 1) for k in range(8)], 1))

        shared = NS(
            prep_stream=None, far=None, metadata=NS(block_size=16, slot_mapping=torch.arange(rows), block_table=None), valid=None,
            store=NS(), layers={}, topk=torch.ones(rows, 2), step_angles=lambda ratio: None, floor=0, limits={},
        )  # fmt: skip
        layer = NS(
            twice=None, shared=shared, ring_window=True, anchor_ring=False, ring_capable=True, ratio=2, layer=8, source=2, heads=1, groups=1,
            window_ring=None, attn_sink=None, wq_b=wq_b, _turned=lambda q, positions, table: q.add_(positions[:, None, None]),
            _window_rows=lambda x, positions, table, window_only: (x[:, :64], x[:, :4]),
            _project_quantized=lambda out: out, _post_fused=lambda out, *_, **__: out,
        )  # fmt: skip
        if indexes:
            layer.indexer = index
        monkeypatch.setattr(model, "_LET_GO", on)
        monkeypatch.setattr(model, "_NORM_ROWS", True)
        monkeypatch.setattr(model, "_QKV_ROWS", True)
        monkeypatch.setattr(model, "_PREFILL_SCRATCH_REUSE", True)
        monkeypatch.setattr(model, "FUSE_ATTN_POST", False)
        monkeypatch.setattr(model, "_split_projections", lambda x: True)
        monkeypatch.setattr(model, "attend_paged_latents", attend)
        monkeypatch.setattr(model, "insert_window_ring", lambda *_: None)
        monkeypatch.setattr(model, "reuse_attention_output", lambda out, *_: out)
        x = torch.arange(rows * 128, dtype=torch.float32).view(rows, 128).sin().half()
        results[on] = model.V41Attention.forward(layer, x, torch.arange(rows), None)
        order = ["query", "index", "attend"] if not on else ["index", "query", "attend"]
        assert [name for name, _ in log] == [n for n in order if indexes or n != "index"]
        if indexes:
            assert dict(log)["index"] == (0 if on else 1)
        monkeypatch.undo()
    assert torch.equal(results[False], results[True])
