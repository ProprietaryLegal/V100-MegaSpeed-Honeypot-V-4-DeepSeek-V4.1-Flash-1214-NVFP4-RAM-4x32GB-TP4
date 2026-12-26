# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_HC_QUARTER: a card holds its own rows of a prompt chunk's residual and no others.

Eight processes play the eight cards of the two boards, over gloo. Both stages run the
model's own forward, the real hand-off and receipt and the runner's hand-in, the same steps
with the switch off and on. The layers are stand-ins whose every row reads the rows before it;
the mixing is the engine's own (its CPU form), and the multiply that cuBLAS does on a card
depends here, as there, on how many rows it is given. The experts fill their whole scratch
with NaN at every call, as the real ones fill it with their own numbers."""

import hashlib
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
import torch.distributed as dist

from vllm.models.deepseek_v41 import draft_context, hc_quarter, model

C = 32
ROW = 4 * C * 4  # bytes of the residual
SCRATCH = 268435456 * C // 5120  # exl3_scratch(1024), as wide as this test's rows
# Rows of a step, and whether the second board stops after layer 20's attention.
STEPS = [
    (4092, True), (4092, True), (4090, True), (877, False), (6, False), (4092, False),
    (768, True), (769, False), (767, False), (1023, True), (1024, False), (3069, False),
    (4096, False), (512, True), (2168, True), (4091, False), (6, False),
    (494, False), (266, True), (265, False), (321, False), (320, True), (6, False),
]

if os.environ.get("SHORT_STEPS"):
    STEPS = [(767, False), (494, False), (6, False), (321, True), (267, False), (266, False), (512, False)]


def divided(step):
    return hc_quarter.FEWEST <= STEPS[step][0] <= 4092


CONFIG = NS(
    num_hidden_layers=40, hidden_size=C, kv_source_layer_ids=[2, 8, 14, 20],
    index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36], engram_layer_ids=[1, 14],
    compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
)


@dataclass
class Card:
    rank: int  # of eight
    tp: object
    pp: object
    block: torch.Tensor
    front: int
    seen: list = field(default_factory=list)
    step: int = 0

    @property
    def rail(self):
        return self.rank % 4

    def gather(self, local, dim=0):
        assert dim == 0
        # A tensor of one column keeps an odd stride through contiguous() and empty_like().
        local = local.clone(memory_format=torch.contiguous_format)
        parts = [torch.empty_like(local).view(torch.uint8) for _ in range(4)]
        dist.all_gather(parts, local.view(torch.uint8), group=self.tp.cpu_group)
        return torch.cat([p.view(local.dtype) for p in parts])

    def note(self, what, t):
        assert t.isfinite().all(), (self.step, what, "not finite")
        data = t.contiguous().view(torch.uint8).numpy().tobytes()
        self.seen.append((self.step, what, tuple(t.shape), str(t.dtype), hashlib.sha256(data).hexdigest()))


class Trade:
    """PyNccl's grouped sends between the four cards."""

    disabled = False

    def __init__(self, card):
        self.card, self.first = card, card.rank // 4 * 4

    def group_start(self):
        self.open = []

    def send(self, t, peer):
        self.open.append(dist.isend(t.contiguous().view(torch.uint8), self.first + peer))

    def recv(self, t, peer):
        self.open.append(dist.irecv(t.view(torch.uint8), self.first + peer))

    def group_end(self):
        [work.wait() for work in self.open]


def install(card):
    """The kernels that need a card, by the engine's CPU forms or by what matters of them here."""
    from vllm.model_executor.kernels.mhc import deepseek_v41 as mhc

    plain = torch.nn.functional.linear
    counted = [True]

    def linear(x, w):
        # As cuBLAS: another number of rows, another order of sums.
        return plain(x, w) * (1 + counted[0] * len(x) * 2.0**-16)

    mhc.F = NS(linear=linear, softplus=torch.nn.functional.softplus)
    # On a processor the last elements of a tensor, too few for a vector, go through another sigmoid: one step in the last bit, and
    # which row they belong to depends on how many rows there are. The card's kernel takes four numbers a row, always the same way.
    sigmoid = torch.sigmoid
    torch.sigmoid = lambda x: sigmoid(x.double()).to(x.dtype)

    def expand(y, hidden, post, comb, inplace=False):
        new = torch.tanh(mhc.expand_hc(y, hidden, post, comb))
        return hidden.copy_(new) if inplace else new

    def collapse(hidden, pre, norm=None):
        return mhc.collapse_hc(hidden, pre, norm).half()

    def transition(hidden, y, post, comb, pre, norm, fn=None, scale=None, base=None):
        expand(y, hidden, post, comb, inplace=True)
        out = collapse(hidden, pre, norm)
        if fn is None:
            return out, None
        counted[0] = False  # this kernel adds row by row
        mix = mhc.hc_mixes(hidden, fn, scale, base)
        counted[0] = True
        return out, mix

    def gate(residual, projected, q, k, mask, inplace=False):
        assert inplace and len(residual) == len(projected) == len(mask)
        value = projected.float().view(len(residual), 5, C)
        return residual.add_(torch.sigmoid(residual * q) * value[:, :4] * mask[:, None, None])

    for name, value in dict(
        _HC_ROWS=True, _EDGE_ROWS=True, _LEAN_HANDOFF=True, _HC_FUSED=True, _PUSH_HC6=False,
        _PRED_STATS=False, _PREFETCH_HINTS=False, _SKIP_KEYS=False, _EMPTY_CACHE_TOKENS=0,
        collapse_hc=collapse, expand_hc=expand, hc_transition=transition, apply_engram_gate=gate,
        gather_and_gate=lambda local, x, q, k, mask, _: gate(
            x, card.gather(local.t().contiguous()).view(-1, len(x)).t(), q, k, mask, inplace=True
        ),
        tensor_model_parallel_all_gather=card.gather,
        get_tensor_model_parallel_rank=lambda: card.rail,
        get_tensor_model_parallel_world_size=lambda: 4,
        _rows_exchange=lambda: None,
    ).items():
        assert hasattr(model, name), name
        setattr(model, name, value)
    torch.cuda.is_current_stream_capturing = lambda: False  # it asks a driver
    import vllm.distributed as distributed

    distributed.get_tp_group = lambda: NS(device_communicator=NS(pynccl_comm=Trade(card)))


def layer(i, card):
    g = torch.Generator().manual_seed(i)
    w = lambda *s, by=1.0: torch.randn(*s, generator=g) * by  # noqa: E731

    def attn(x, positions, table):
        assert len(x) == len(positions)
        card.note(f"{i} attention", x)
        return torch.cos(x.float().cumsum(0) * 0.01 + i).half()

    def ffn(x):
        card.note(f"{i} experts", x)
        card.block[card.front :] = 0xFF
        return (x.float().tanh() * 0.5).half()

    attn.ratio, attn.window_ring = CONFIG.compress_ratios[i], torch.zeros(3)
    attn.window_cache = NS(metadata=lambda: NS(
        slot_mapping=torch.arange(8192), is_prefilling=torch.ones(1, dtype=torch.bool)
    ))
    attn.shared = NS()
    engram = None
    if i in CONFIG.engram_layer_ids:
        engram = model.V41Engram.__new__(model.V41Engram)
        torch.nn.Module.__init__(engram)
        engram.channel = CONFIG.engram_layer_ids.index(i)
        engram.wkv = lambda e: e[:, card.rail * 5 * C // 4 : (card.rail + 1) * 5 * C // 4].contiguous()
        engram.q_weight, engram.k_weight = w(4, C), w(4, C)
    return NS(
        engram=engram, attn=attn, ffn=ffn,
        attn_norm=NS(weight=w(C)), ffn_norm=NS(weight=w(C)),
        hc_attn_fn=w(24, 4 * C, by=0.2), hc_attn_scale=w(3), hc_attn_base=w(24),
        hc_ffn_fn=w(24, 4 * C, by=0.2), hc_ffn_scale=w(3), hc_ffn_base=w(24),
    )


def stage_of(plan, card):
    start, end = (0, 20) if card.rank < 4 else (20, 40)
    s = object.__new__(model.DeepseekV41Model)
    s.__dict__.update(
        config=CONFIG, stage=plan, start_layer=start, end_layer=end, replica_start=start,
        layers=[layer(i, card) if start <= i < end else None for i in range(40)],
        aux_hidden_state_layers=(37, 38, 39), compressed_rope=None, window_rope=None,
        norm=NS(weight=torch.randn(C, generator=torch.Generator().manual_seed(99))),
        tail_engram=None, tail_side=None, start_side=None, step_rope=None, pp_boundary_tap=None,
        hash_state=lambda ids, positions, valid: ids, v41_slots=None,
        engram_io=NS(few=None, runtime=NS(
            prefetch=lambda hashes: None,
            lookup=lambda channel, n: torch.randn(
                n, 5 * C, generator=torch.Generator().manual_seed(1000 * card.step + channel)
            ).half(),
        )),
        embed_tokens=lambda ids: torch.randn(
            len(ids), C, generator=torch.Generator().manual_seed(card.step)
        ).half(),
        pending_length=torch.zeros(1), pending_position=torch.zeros(1), pending_prefill=torch.zeros(1),
        _v41_skip_layer=None, _v41_prev_skips=False, _v41_skip_after=20,
        _v41_enters_inside=False, _v41_leaves_inside=False, _v41_cut_within=frozenset(),
    )
    return s


# Builds broken on purpose: each must fail the comparison with the switch off.
def one_multiply_in_the_quarter_s_shape(card, wire):
    hc_quarter.Room.whole = lambda self, own, tokens, rank: own
    real = model.hc_mixes
    model.hc_mixes = lambda h, *a, part=None: real(h, *a) if part is None or len(h) < part.stop else real(h, *a, part=part)


def the_quarter_sent_from_the_room(card, wire):
    real = wire.LeanHandoff.quarters

    def quarters(self, step, tensors):
        shards = real(self, step, tensors)
        if hc_quarter.divided(step.rows):
            shards["hidden"] = hc_quarter.room().rows(hc_quarter.width(step.rows)).view(-1)
        return shards

    wire.LeanHandoff.quarters = quarters


def a_scratch_that_begins_in_the_room(card, wire):
    # Of the room's 1,024 rows a step of 767 holds the first 192.
    card.front -= (900 if os.environ.get("SHORT_STEPS") else 64) * ROW


def a_short_card_s_rows_out_of_place(card, wire):
    def whole(self, own, tokens, rank):
        span = self._span(tokens)
        span[rank * len(own) :][: len(own)] = own.clone()
        return span

    hc_quarter.Room.whole = whole


def an_engram_that_asks_for_a_quarter(card, wire):
    real = model.V41Engram.forward

    def forward(self, x, io, valid, rows=None):
        few = NS(few=None, runtime=NS(lookup=lambda c, n: io.runtime.lookup(c, len(x)).repeat(5, 1)[:n]))
        return real(self, x, few, valid, rows)

    model.V41Engram.forward = forward


def taps_of_the_neighbour_s_rows(card, wire):
    real = model._PrefillRows.auxiliary
    model._PrefillRows.auxiliary = lambda self, hidden: real(self, hidden.roll(1, 0) if self.own_only else hidden)


def taps_that_stay_in_the_room(card, wire):
    real = model._PrefillRows.auxiliary

    def auxiliary(self, hidden):
        tap = real(self, hidden)
        room = card.block[card.front :][: tap.nbytes]  # where the experts write
        return room.view(tap.dtype).view(tap.shape).copy_(tap) if self.own_only else tap

    model._PrefillRows.auxiliary = auxiliary


def kept_rows_one_too_early(card, wire):
    real = draft_context.last_rows
    draft_context.last_rows = lambda local, *a: real(local.roll(1, 0), *a)


def a_receipt_one_row_late(card, wire):
    real = wire.PendingReceive._quarter

    def quarter(self):
        got = real(self)
        got["hidden"] = got["hidden"].copy_(got["hidden"].roll(1, 0))
        return got

    wire.PendingReceive._quarter = quarter


BROKEN = [
    one_multiply_in_the_quarter_s_shape, the_quarter_sent_from_the_room,
    a_scratch_that_begins_in_the_room, a_short_card_s_rows_out_of_place,
    an_engram_that_asks_for_a_quarter, taps_of_the_neighbour_s_rows, taps_that_stay_in_the_room,
    a_receipt_one_row_late,
]


def read(card, on, engines, spoil):
    """Every step of STEPS on one card; what each layer was given and what came out."""
    from tests.v1.worker.test_v41_pp_wire import CpuBulk
    from vllm.models.deepseek_v41.contract import stage_plans
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu import v41_pp_handoff as wire
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    class Engines(CpuBulk):  # takes any shape, as the real ones do
        def __call__(self, tensors):
            return super().__call__(tuple(t.reshape(-1) for t in tensors))

    wire.BulkTake = lambda _pp, peer, most: Engines(peer, most)
    wire.BulkSend = lambda _pp, peer: Engines(peer)
    hc_quarter.ON, model._SKIP_SPLIT = on, on
    hc_quarter.FEWEST = 266 if on and "from 266" in engines else 768  # VLLM_V41_QUARTER_FROM
    draft_context._kept = 320 if on and "taps" in engines else None  # VLLM_V41_TAP_ROWS beside it
    drafter_reads = 320 if "taps" in engines else 4096
    spare = on and "spare" in engines  # with the four switches of room that touch the same tensors
    engines, model._LET_GO = engines[0], spare
    card.seen = []
    if on and spoil:
        spoil(card, wire)
    cpu, board = torch.device("cpu"), card.rank // 4
    plan = stage_plans(CONFIG, (0, 20))[board]
    stage = stage_of(plan, card)
    options = wire.HandoffOptions(run_ahead=engines == "1", bulk=engines, own_quarter=spare)
    handoff = wire.LeanHandoff(card.pp, card.tp, plan, cpu, C, 4096, options=options)
    rests = []
    if board == 1:
        buffers = model.DeepseekV41ForCausalLM.make_empty_intermediate_tensors(
            NS(config=CONFIG, model=stage), hc_quarter.ROWS if on else 4096, torch.float16, cpu
        )
        rests = [len(t) for t in buffers.tensors.values()]
        runner = object.__new__(GPUModelRunner)
        runner.intermediate_tensors, runner.v41_in_place = buffers, spare

    def forward(schedule, incoming):
        rows, skipped = STEPS[card.step]
        ids, positions = torch.zeros(rows, dtype=torch.long), torch.arange(rows)
        if board == 0:
            out = stage.forward(ids, positions)
            own = isinstance(out, hc_quarter.OwnRows)
            assert own == (on and divided(card.step))
            if own:
                room = hc_quarter.room().rows(hc_quarter.own_rows(rows, card.rail))
                assert out["hidden"].data_ptr() == room.data_ptr() and out["hidden"].shape == room.shape
            handoff.forward_launched(out)
            return out
        time.sleep(0.05)  # the first board is at its next chunk before this one is taken
        given = runner._hand_in(incoming.for_rows(rows, runner._place(rows)), rows, None)
        stage._v41_skip_layer = 20 if skipped else None
        result, taps = stage.forward(None, positions, None, given)
        if not skipped:
            card.note("result", result)
        # The drafter reads the taps again after the drafts have left (VLLM_V41_DRAFT_WINDOW_FIRST), and
        # by then the next chunk may have come in: nothing this board receives into may hold them.
        for buffer in (card.block, *(t.view(torch.uint8) for t in buffers.tensors.values())):
            buffer.fill_(0xFF)
        for i, tap in enumerate(taps):
            if drafter_reads < rows:
                assert isinstance(tap, draft_context.LastRows) == (on and divided(card.step)) and len(tap) == rows
                tap = tap[rows - drafter_reads : rows]
            card.note(f"tap {i}", tap)
        return None

    posted = handoff._post_send

    def post(step, tensors, *rest):
        if on and hc_quarter.divided(step.rows) and spoil is not the_quarter_sent_from_the_room:
            shard = handoff.quarters(step, tensors)["hidden"]
            assert shard.untyped_storage().nbytes() == hc_quarter.width(step.rows) * ROW
            assert not card.block.data_ptr() <= shard.data_ptr() < card.block.data_ptr() + len(card.block)
        return posted(step, tensors, *rest)

    handoff._post_send = post
    for n, (rows, _) in enumerate(STEPS):
        card.step = n
        call = SchedulerOutput.make_empty()
        call.scheduled_cached_reqs.req_ids = ["0"]
        call.scheduled_cached_reqs.num_output_tokens = [int(rows == 6)]
        call.num_scheduled_tokens, call.total_num_scheduled_tokens = {"0": rows}, rows
        call.v41_slots = {"0": 0}
        handoff.execute(call, forward, lambda n, _: board == 0 and n > 8)
    handoff.close()
    dist.barrier()
    return card.seen, rests


def run(rank, path, out, engines, spoil):
    try:
        play(rank, path, out, engines, spoil)
    except AssertionError as e:
        # Its neighbours lose the connection then, and one of them may be the first to be reported.
        (out / f"wrong-{rank}").write_text(str(e))
        raise


def play(rank, path, out, engines, spoil):
    from vllm.distributed.device_communicators.base_device_communicator import DeviceCommunicatorBase
    from vllm.distributed.parallel_state import GroupCoordinator

    os.environ["VLLM_V41_MHC_PREFILL"] = "1"
    torch.set_num_threads(1)
    cpu = torch.device("cpu")
    dist.init_process_group("gloo", init_method=path, rank=rank, world_size=8)
    pp = GroupCoordinator([[i, i + 4] for i in range(4)], rank, "gloo", False)
    tp = GroupCoordinator([list(range(a, a + 4)) for a in (0, 4)], rank, "gloo", False)
    tp.use_custom_op_call = False  # as in test_v41_pp_wire.py
    tp.device_communicator = DeviceCommunicatorBase(tp.cpu_group, cpu, tp.device_group, tp.unique_name)
    front = hc_quarter.room_bytes(C)
    card = Card(rank, tp, pp, torch.full((front + SCRATCH,), 0xFF, dtype=torch.uint8), front)
    hc_quarter.lay(card.block, C)
    install(card)
    want, before = read(card, False, engines, None)
    got, after = read(card, True, engines, spoil)
    # by hand: an attention and an expert call a layer; layer 20's attention alone where the
    # second board stops; its result and three taps
    calls = 40 * len(STEPS) if rank < 4 else sum(1 + 3 if stops else 40 + 4 for _, stops in STEPS)
    assert len(want) == calls
    wrong = [a[:2] for a, b in zip(want, got, strict=True) if a != b]
    assert not wrong, f"{len(wrong)} of {len(want)} differ, the first {wrong[0]}"
    if rank >= 4:
        assert before == [4096, 4096] and after == [1024, 1024]
    dist.barrier()
    dist.destroy_process_group()
    (out / f"{rank}").write_text("same")


def boards(tmp_path, monkeypatch, engines, spoil=None):
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    torch.multiprocessing.spawn(run, args=((tmp_path / "store").as_uri(), tmp_path, engines, spoil), nprocs=8)
    return sorted(p.name for p in tmp_path.iterdir() if p.name.isdigit())


@pytest.mark.parametrize("engines", ["0", "1", "1 spare", "1 taps", "0 from 266", "1 taps spare from 266"])
def test_both_boards_get_the_same_bytes(tmp_path, monkeypatch, engines):
    assert boards(tmp_path, monkeypatch, engines) == [str(i) for i in range(8)]


@pytest.mark.parametrize("short", ["", " from 266"])
@pytest.mark.parametrize("spoil", [*BROKEN, kept_rows_one_too_early], ids=lambda f: f.__name__)
def test_broken_builds_are_caught(tmp_path, monkeypatch, spoil, short):
    if short:  # the short steps alone, or a longer one would show the fault first
        monkeypatch.setenv("SHORT_STEPS", "1")
    with pytest.raises(torch.multiprocessing.ProcessRaisedException):
        boards(tmp_path, monkeypatch, ("1 taps" if spoil is kept_rows_one_too_early else "0") + short, spoil)
    said = [p.read_text() for p in tmp_path.glob("wrong-*")]
    assert said and all("differ, the first" in s or "not finite" in s for s in said), said


# -- what it refuses, and its sizes ---------------------------------------------------------
def test_from_how_many_rows():
    assert hc_quarter.fewest(0, False) == hc_quarter.fewest(0, True) == 768 and hc_quarter.fewest(266, True) == 266
    for asked in (-1, 1, 265, 768, 4092):
        with pytest.raises(ValueError, match="266 to 767"):
            hc_quarter.fewest(asked, True)
    with pytest.raises(ValueError, match="needs VLLM_V41_HC_QUARTER=1"):
        hc_quarter.fewest(266, False)


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(hc_quarter, "ON", True)
    monkeypatch.setattr(hc_quarter, "_room", None)


def test_the_room_and_the_scratch_span_a_whole_chunk_on_the_card():
    # by hand: 1,024 rows of 4 x 5,120 FP32 are 80 MiB; exl3_scratch(1024) is 1 MiB and
    # 1,024 x 6 x (4 x 5,120 + 10 x 2,304) bytes = 256 MiB; a chunk of 4,092 rows is 319.7 MiB
    assert hc_quarter.room_bytes(5120) == 80 << 20
    assert 1048576 + 1024 * 6 * (4 * 5120 + 10 * 2304) == 256 << 20
    assert 4092 * 4 * 5120 * 4 <= (80 + 256) << 20
    block = torch.empty(336 << 20, dtype=torch.uint8)
    room = hc_quarter.Room(block, 5120)
    own = room.rows(1023)
    span = room.whole(own, 4090, 0)
    assert span.shape == (4090, 4, 5120) and span.data_ptr() == own.data_ptr() == block.data_ptr()
    with pytest.raises(ValueError, match="does not span"):
        hc_quarter.Room(block[: (319 << 20)], 5120)


@pytest.mark.parametrize("rows, rank, own", [(4090, 0, 1023), (4090, 3, 1021), (877, 3, 217), (768, 3, 192), (4092, 3, 1023)])
def test_the_four_shares(rows, rank, own):
    assert hc_quarter.own_rows(rows, rank) == own
    assert sum(hc_quarter.own_rows(rows, r) for r in range(4)) == rows


def test_the_room_refuses_what_does_not_fit(on):
    with pytest.raises(RuntimeError, match="this worker has none"):
        hc_quarter.room()
    hc_quarter.lay(torch.zeros(4300 * ROW, dtype=torch.uint8), C)
    room = hc_quarter.room()
    for rows in (0, 1025, 4092):
        with pytest.raises(ValueError, match="holds 1024 rows"):
            room.rows(rows)
    for rows, tokens, rank in [(1023, 4090, 3), (1021, 4090, 0), (1024, 4096, 0), (191, 764, 0)]:
        with pytest.raises(ValueError, match="are not card"):
            room.whole(room.rows(rows), tokens, rank)


def test_a_warm_up_s_whole_residual_is_cut_and_a_wrong_one_refused(on, monkeypatch):
    hc_quarter.lay(torch.zeros(4300 * ROW, dtype=torch.uint8), C)
    edges = model._PrefillRows(877, 220, slice(220, 440), True)
    stage = NS(_edge_rows=lambda tokens: edges if tokens == 877 else None, start_layer=20, end_layer=40)
    cut = model.DeepseekV41Model._own_residual
    whole = torch.randn(877, 4, C)
    mine = cut(stage, model.IntermediateTensors({"hidden": whole}), whole, 877)
    assert torch.equal(mine, whole[220:440]) and mine.data_ptr() == hc_quarter.room().block.data_ptr()
    given = hc_quarter.OwnRows({"hidden": whole[:220]})
    assert cut(stage, given, whole[:220], 877) is not None
    with pytest.raises(RuntimeError, match="takes 220 rows .* was handed 217"):
        cut(stage, given, whole[:217], 877)
    with pytest.raises(RuntimeError, match="takes 6 rows .* was handed 220"):
        cut(stage, given, whole[:220], 6)


def test_both_stages_must_say_the_same(on, monkeypatch):
    from vllm.v1.worker.gpu.v41_pp_handoff import ForwardStep, Payload

    step = ForwardStep(7, 877, 1234)
    quarter = step.control(Payload.QUARTER)
    assert quarter.tolist() == [7, -877, ~1234] and step.check_control(quarter) is Payload.QUARTER
    with pytest.raises(RuntimeError, match="expected the quarters of 877 rows at step 7, the sender announced 877"):
        step.check_control(step.control())  # the first stage has the switch off
    with pytest.raises(RuntimeError, match="sequence mismatch"):
        ForwardStep(8, 877, 1234).check_control(quarter)
    with pytest.raises(RuntimeError, match="schedule mismatch"):
        ForwardStep(7, 877, 1235).check_control(quarter)
    for rows in (6, 767, 4093, 4096):
        whole = ForwardStep(7, rows, 1)
        assert whole.check_control(whole.control()) is Payload.FULL
        with pytest.raises(RuntimeError, match="are not divided"):
            whole.control(Payload.QUARTER)
    monkeypatch.setattr(hc_quarter, "ON", False)  # the second stage has it off
    with pytest.raises(RuntimeError, match="rows mismatch"):
        step.check_control(quarter)
    with pytest.raises(RuntimeError, match="are not divided"):
        step.control(Payload.QUARTER)


def lean(starts, **options):
    from vllm.models.deepseek_v41.contract import stage_plans
    from vllm.v1.worker.gpu import v41_pp_handoff as wire

    group = lambda n: NS(world_size=n, rank_in_group=0, use_cpu_custom_send_recv=False)  # noqa: E731
    return wire.LeanHandoff(
        group(len(starts)), group(4), stage_plans(CONFIG, starts)[0], torch.device("cpu"), C, 4096,
        options=wire.HandoffOptions(**options),
    )


def test_only_two_stages_with_a_room(on, monkeypatch):
    with pytest.raises(RuntimeError, match="this worker has none"):
        lean((0, 20))
    hc_quarter.lay(torch.zeros(4300 * ROW, dtype=torch.uint8), C)
    lean((0, 20))
    with pytest.raises(ValueError, match="is for two stages"):
        lean((0, 14, 28))
    with pytest.raises(ValueError, match="without chunks beside rounds"):
        lean((0, 20), chunks_apart=True, hop6=True, bulk="1")
    from vllm.models.deepseek_v41 import prompt_tail_pp

    monkeypatch.setattr(prompt_tail_pp, "MODE", 3)
    with pytest.raises(ValueError, match="without VLLM_V41_PROMPT_TAIL"):
        lean((0, 20))


NEEDS = ["VLLM_V41_EDGE_ROWS", "VLLM_V41_SKIP_SPLIT", "VLLM_V41_PP_LEAN_HANDOFF", "VLLM_V41_HC_FUSED"]


def imported(env):
    """What the model says it runs with, or why it does not load."""
    script = "from vllm.models.deepseek_v41 import model; print(model._PROMPT_SWITCHES)"
    return subprocess.run([sys.executable, "-c", script], env={**os.environ, **env}, capture_output=True, text=True)


def test_the_model_loads_with_the_arm_s_switches():
    keys = ["VLLM_V41_HC_ROWS", "VLLM_V41_HC_QUARTER", *(k for k in NEEDS if k != "VLLM_V41_HC_FUSED")]
    done = imported(dict.fromkeys(keys, "1"))
    assert not done.returncode, done.stderr[-2000:]
    assert "'VLLM_V41_HC_QUARTER': True" in done.stdout and "'VLLM_V41_SKIP_SPLIT': True" in done.stdout


@pytest.mark.parametrize("missing", NEEDS)
def test_the_model_does_not_load_without_what_it_needs(missing):
    on = dict.fromkeys([*NEEDS, "VLLM_V41_HC_ROWS", "VLLM_V41_HC_QUARTER"], "1")
    done = imported({**on, missing: "0"})
    said = done.stderr.splitlines()[-1]  # SKIP_SPLIT asks for EDGE_ROWS itself, and before
    assert done.returncode and said.startswith("ValueError") and "requires" in said and missing in said
