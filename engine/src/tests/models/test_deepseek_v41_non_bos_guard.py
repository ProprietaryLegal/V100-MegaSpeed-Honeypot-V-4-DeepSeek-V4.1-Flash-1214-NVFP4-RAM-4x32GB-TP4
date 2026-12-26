# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_NON_BOS_GUARD: on every road a token takes to a router the begin-of-text token at position 0 keeps its
experts and no other token gets them. The real router launches (Triton interpreter), layer loop, model state and runner;
the gate's scores are given, and what a road chose is compared with a choice made here in NumPy. No card."""

import os

os.environ["TRITON_INTERPRET"] = "1"  # before triton is imported

import hashlib
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.mhc import deepseek_v41_router as router
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.models.deepseek_v41 import model, non_bos_guard as guard, prompt_tail
from vllm.models.deepseek_v41.live_rows import DEAD, LiveRows
from vllm.v1.core.sched.v41_store_files import fingerprint_inputs
from vllm.v1.worker.gpu import model_runner
from vllm.v1.worker.gpu.model_states import deepseek_v41 as states

# The list as sgl-project/sglang#58929 prints it, typed from there and not from the module.
SGLANG = {
    (15, 355), (16, 3), (18, 147), (20, 180), (21, 320), (22, 121), (23, 268), (24, 339), (25, 244), (26, 170), (27, 223),
    (28, 7), (29, 18), (29, 243), (30, 50), (31, 370), (33, 332), (34, 344), (35, 282), (35, 316), (35, 364), (37, 290),
}  # fmt: skip
LAYER = 35  # three closed experts
SHUT = [282, 316, 364]


def test_the_list_is_the_published_one():
    assert {(i, e) for i, experts in guard.EXPERTS.items() for e in experts} == SGLANG
    assert guard.EXPERTS.keys() == guard.GATES.keys() and len(set(guard.GATES.values())) == 19


# --- the start ----------------------------------------------------------------------------------------------------
def expert_layer(i):
    """An expert layer as the model builds it, but for the experts: they keep what they were routed to."""
    g = torch.Generator().manual_seed(i)
    moe = object.__new__(model.V41MoE)
    torch.nn.Module.__init__(moe)
    gate = object.__new__(model.V41Gate)
    torch.nn.Module.__init__(gate)
    gate.temperature = 1.0
    gate.weight = torch.nn.Parameter(torch.randn(384, 5120, generator=g).to(torch.bfloat16), requires_grad=False)
    gate.bias = torch.nn.Parameter(30 + torch.randn(384, generator=g) * 0.3, requires_grad=False)
    moe.gate, moe.scale, moe.took = gate, 1.5, []

    class Experts:
        top_k = 6
        router = CustomRoutingRouter(6, 384, moe._route)

        def __call__(self, hidden_states, router_logits):
            weights, ids = self.router.select_experts(hidden_states, router_logits)
            moe.took.append((weights.clone(), ids.clone()))
            return hidden_states

    moe.experts = Experts()
    return moe


def stage(start, end, copies_from=None):
    """``copies_from``: a second stage with VLLM_V41_PROMPT_TAIL also holds copies of the first one's last layers."""
    first = start if copies_from is None else copies_from
    held = {i for i in (14, LAYER, 36) if copies_from is None or i >= start} | set(range(first, start))
    return NS(start_layer=start, end_layer=end, replica_start=first, layers=[NS(ffn=expert_layer(i)) if i in held else None for i in range(40)])


@pytest.fixture
def on(monkeypatch):
    """The switch on, and the guarded layers of these stages with weights the module knows."""
    monkeypatch.setenv("VLLM_V41_NON_BOS_GUARD", "1")
    monkeypatch.setenv("VLLM_V41_HC_FUSED", "1")
    known = (18, LAYER)
    rows = {i: expert_layer(i).gate.weight.data.view(torch.uint8).numpy().tobytes() for i in known}
    monkeypatch.setattr(guard, "EXPERTS", {i: guard.EXPERTS[i] for i in known})
    monkeypatch.setattr(guard, "GATES", {i: hashlib.sha256(rows[i]).hexdigest()[:32] for i in known})


def test_the_start_closes_the_experts_in_place(on):
    m = stage(20, 40)
    before = {i: (m.layers[i].ffn.gate.bias.data.clone(), m.layers[i].ffn.gate.bias.data_ptr()) for i in (LAYER, 36)}
    guard.bind(m)
    bias, place = before[LAYER]
    now = m.layers[LAYER].ffn.gate.bias.data
    assert m.layers[LAYER].ffn.gate.bias.data_ptr() == place  # what a captured launch, or one of a library, has been given
    assert torch.equal(torch.nonzero(now != bias).flatten(), torch.tensor(SHUT)) and (now[SHUT] == -10000).all()
    assert torch.equal(m.layers[LAYER].ffn.published_bias, bias)
    assert torch.equal(m.layers[36].ffn.gate.bias.data, before[36][0]) and m.layers[36].ffn.published_bias is None


def test_a_stage_without_guarded_layers_starts(on):
    guard.bind(stage(0, 15))


def test_the_second_board_s_copies_are_closed_too(on):
    """VLLM_V41_PROMPT_TAIL: layers 17-19 of a prompt's early chunks run on copies there."""
    m = stage(20, 40, copies_from=17)
    before = {i: m.layers[i].ffn.gate.bias.data.clone() for i in (17, 18, 19)}
    guard.bind(m)
    for i, bias in before.items():
        changed = torch.nonzero(m.layers[i].ffn.gate.bias.data != bias).flatten().tolist()
        assert changed == ([147] if i == 18 else [])
    assert torch.equal(m.layers[18].ffn.published_bias, before[18])
    assert (m.layers[LAYER].ffn.gate.bias.data[SHUT] == -10000).all()


def test_other_weights_stop_the_start(on):
    m = stage(20, 40)
    m.layers[LAYER].ffn.gate.weight.data[0, 0] += 1
    with pytest.raises(ValueError, match="do not hold for these weights"):
        guard.bind(m)
    m.layers[LAYER].ffn.gate.weight.data = expert_layer(LAYER).gate.weight.data.float()
    guard.bind(m)  # the same values in FP32
    m = stage(20, 40)
    m.layers[LAYER].ffn.gate.weight.data = expert_layer(LAYER).gate.weight.data.float() + 1e-6
    with pytest.raises(ValueError, match="not BF16 values"):
        guard.bind(m)


def test_the_reference_forward_is_refused(on, monkeypatch):
    monkeypatch.setenv("VLLM_V41_HC_FUSED", "0")
    with pytest.raises(ValueError, match="HC_FUSED"):
        guard.bind(stage(20, 40))


def test_off_touches_nothing(monkeypatch):
    monkeypatch.delenv("VLLM_V41_NON_BOS_GUARD", raising=False)
    m = stage(20, 40)
    before = m.layers[LAYER].ffn.gate.bias.data.clone()
    guard.bind(m)
    assert torch.equal(m.layers[LAYER].ffn.gate.bias.data, before) and m.layers[LAYER].ffn.published_bias is None


# --- the routers --------------------------------------------------------------------------------------------------
def choice(logits, bias, shut=()):
    """Six experts a row by score + bias, the lowest number on a tie, and their weights: NumPy, no code of the engine."""
    g = logits.double().numpy()
    score = np.sqrt(np.log1p(np.exp(g)))
    key = score + bias.double().numpy()
    key[:, list(shut)] = -np.inf
    ids = np.argsort(-key, axis=1, kind="stable")[:, :6]
    w = np.take_along_axis(score, ids, 1)
    return ids, 1.5 * w / w.sum(1, keepdims=True)


ROADS = {
    # name: rows, ROUTE6, ROUTE_FAST, live rows, launch
    "one row": (1, True, True, False, "_route_fast"),
    "a prompt of five": (5, True, True, False, "_route_fast"),
    "six rows": (6, True, True, False, "_astra_pick6"),
    "six rows, live": (6, True, True, True, "_live_pick6"),
    "seven rows": (7, True, True, True, "_route_fast"),
    "a chunk": (40, True, True, True, "_route_fast"),
    "six rows, plain": (6, False, True, False, "_route_fast"),
    "the slow launch": (6, False, False, False, "_route"),
}


@pytest.fixture
def scores(monkeypatch):
    """Scores that send every row to the three closed experts of the layer first."""

    def give(rows):
        logits = torch.randn(rows, 384, generator=torch.Generator().manual_seed(rows)) * 2
        logits[:, SHUT] = 40.0 + torch.arange(3)
        monkeypatch.setattr(model, "_gate_projection", lambda x, w: logits)
        return logits

    return give


@pytest.fixture(params=ROADS)
def road(request, monkeypatch):
    rows, six, fast, live, launch = ROADS[request.param]
    used = []
    for name in ("_route", "_route_fast", "_astra_pick6", "_live_pick6"):
        kernel = getattr(router, name)

        class Seen:
            def __getitem__(self, grid, name=name, kernel=kernel):
                used.append(name)
                return kernel[grid]

        monkeypatch.setattr(router, name, Seen())
    monkeypatch.setattr(router, "_ROUTE6", six)
    monkeypatch.setattr(router, "_FAST", fast)
    monkeypatch.setattr(router, "_FAST_WARPS", 4)
    monkeypatch.setattr(model, "_ROUTER_FUSED", True)
    monkeypatch.setattr(model, "_FFN_SUM", False)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    return NS(rows=rows, live=live, launch=launch, used=used)


def layer_on_a_road(road, shut, drafts=False):
    m = stage(20, 40)
    if shut:
        guard.bind(m)
    moe = m.layers[LAYER].ffn
    if road.live:
        moe.live = LiveRows(torch.arange(5, 5 + max(road.rows, 6), dtype=torch.int32))
        moe.live.expect(drafts)
    return moe


def test_no_row_of_an_ordinary_step_gets_a_closed_expert(on, road, scores):
    logits = scores(road.rows)
    moe = layer_on_a_road(road, True)
    moe(torch.zeros(road.rows, 8))
    ((weights, ids),) = moe.took
    want, share = choice(logits, moe.published_bias, SHUT)
    assert road.used == [road.launch]
    assert np.array_equal(ids.numpy(), want) and not np.isin(ids.numpy(), SHUT).any()
    assert np.allclose(weights.numpy(), share, atol=1e-5)


def test_the_step_that_begins_a_text_leaves_them_to_row_0(on, road, scores):
    logits = scores(road.rows)
    plain, moe = layer_on_a_road(road, False), layer_on_a_road(road, True)
    plain(torch.zeros(road.rows, 8))
    moe(torch.zeros(road.rows, 8), opens=True)
    ((old_weights, old_ids),), ((weights, ids),) = plain.took, moe.took
    assert np.isin(old_ids.numpy(), SHUT).sum(1).tolist() == [3] * road.rows  # the fault: every row goes there
    assert np.array_equal(old_ids.numpy(), choice(logits, moe.published_bias)[0])
    assert torch.equal(ids[0], old_ids[0]) and weights[0].numpy().tobytes() == old_weights[0].numpy().tobytes()
    want, share = choice(logits, moe.published_bias, SHUT)
    assert np.array_equal(ids[1:].numpy(), want[1:]) and np.allclose(weights[1:].numpy(), share[1:], atol=1e-5)
    assert weights.dtype == old_weights.dtype and ids.dtype == old_ids.dtype
    assert moe.routed is None
    moe(torch.zeros(road.rows, 8))  # the next step: closed again for all
    assert not np.isin(moe.took[-1][1].numpy(), SHUT).any()


def test_a_dead_draft_takes_a_route_without_closed_experts(on, monkeypatch, scores):
    scores(6)
    monkeypatch.setattr(router, "_ROUTE6", True)
    monkeypatch.setattr(router, "_FAST", True)
    monkeypatch.setattr(router, "_FAST_WARPS", 4)
    monkeypatch.setattr(model, "_ROUTER_FUSED", True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    moe = layer_on_a_road(NS(rows=6, live=True), True, drafts=True)
    moe.live.input_ids[3] = DEAD
    moe(torch.zeros(6, 8))
    ids = moe.took[0][1]
    assert torch.equal(ids[3], ids[0]) and not torch.equal(ids[2], ids[0]) and not np.isin(ids.numpy(), SHUT).any()


@pytest.mark.parametrize("opens", [False, True])
def test_the_road_without_fused_routers(on, monkeypatch, scores, opens):
    logits = scores(9)
    monkeypatch.setattr(model, "_ROUTER_FUSED", False)
    moe = layer_on_a_road(NS(rows=9, live=False), True)
    moe(torch.zeros(9, 8), opens=opens)
    ids = np.sort(moe.took[0][1].numpy(), 1)
    want = np.sort(choice(logits, moe.published_bias, SHUT)[0], 1)
    if opens:
        want[0] = np.sort(choice(logits, moe.published_bias)[0][0])
    assert np.array_equal(ids, want)


def test_a_layer_without_a_table_entry_is_as_it_was(on, monkeypatch, scores):
    """A target layer the list does not name, and the drafter's layers, which have experts of their own."""
    logits = scores(5)
    monkeypatch.setattr(model, "_ROUTER_FUSED", False)
    m = stage(20, 40)
    guard.bind(m)
    for opens in (False, True):
        m.layers[36].ffn(torch.zeros(5, 8), opens=opens)
        ids = m.layers[36].ffn.took[-1][1].numpy()
        assert np.array_equal(np.sort(ids, 1), np.sort(choice(logits, m.layers[36].ffn.gate.bias.data)[0], 1))


def test_the_library_router_is_handed_the_closed_bias(on, monkeypatch, scores):
    """SLIM_ROUTE6 is a library, not run here: what it is given. ROUTE4 takes the gate's own buffer
    (test_deepseek_v41_route4.py), which the start closes in place; both order a negative sum like the launches above."""
    from vllm.model_executor.kernels import v41slimr_bind

    given = []
    scores(6)
    monkeypatch.setenv("VLLM_V41_SLIM_ROUTE6", "1")
    monkeypatch.setattr(v41slimr_bind, "pick6", lambda logits, bias, live, probs, ids: given.append((bias.data_ptr(), bias.clone())))
    for name, value in (("_ROUTE6", True), ("_FAST", True), ("_FAST_WARPS", 4)):
        monkeypatch.setattr(router, name, value)
    monkeypatch.setattr(model, "_ROUTER_FUSED", True)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    moe = layer_on_a_road(NS(rows=6, live=False), True)
    moe(torch.zeros(6, 8))
    ((place, bias),) = given
    assert place == moe.gate.bias.data_ptr() and (bias[SHUT] == -10000).all()


# --- the layer loop -----------------------------------------------------------------------------------------------
OWNER = next(v for v in vars(model).values() if isinstance(v, type) and "_forward_fused" in vars(v))


def loop(monkeypatch):
    """The model's own loop over four layers of plain arithmetic; ``told`` keeps what each expert layer was told."""
    for name, value in dict(
        _HC_ROWS=False, _EDGE_ROWS=False, _PUSH_HC6=False, _PRED_STATS=False, _PREFETCH_HINTS=False,
        hc_mixes=lambda h, *a: (h.sum(-1), h.sum(-1), h.sum(-1)), collapse_hc=lambda h, pre, n: h.sum(1),
        hc_transition=lambda h, y, post, comb, pre, n, *m: (y, (pre, post, comb)),
    ).items():
        monkeypatch.setattr(model, name, value)
    told = []

    def layer(i):
        def attn(x, positions, table):
            return x

        def ffn(x, opens=False):
            told.append((i, opens))
            return x

        attn.ratio = 1
        w = NS(weight=None)
        return NS(engram=None, attn=attn, ffn=ffn, attn_norm=w, ffn_norm=w, **{f"hc_{b}_{p}": None for b in ("attn", "ffn") for p in ("fn", "scale", "base")})

    m = object.__new__(OWNER)
    m.__dict__.update(
        layers=[layer(i) for i in range(4)], start_layer=0, end_layer=4, aux_hidden_state_layers=(), compressed_rope=None,
        window_rope=None, norm=NS(weight=None), _v41_enters_inside=False, _v41_leaves_inside=False, _v41_cut_within=(),
    )  # fmt: skip
    monkeypatch.setattr(OWNER, "_stage_boundary", lambda self, i: False)
    return m, told


def parts(m, halves):
    return m._fused_parts(torch.zeros(3, 4, 8), None, torch.zeros(3, 4), None, None, [], halves)


def run(part):
    while True:
        try:
            next(part)
        except StopIteration:
            return


@pytest.mark.parametrize("opens", [False, True])
def test_every_expert_layer_is_told(monkeypatch, opens):
    m, told = loop(monkeypatch)
    m.opens_text_bind(opens)
    run(parts(m, None))
    assert told == [(i, opens) for i in range(4)]


@pytest.mark.parametrize("opens", [False, True])
def test_the_second_board_s_copies_are_told(monkeypatch, opens):
    """VLLM_V41_PROMPT_TAIL: the first chunk of a long read passes its last layers of the first stage there."""
    m, told = loop(monkeypatch)
    x, mix = torch.zeros(3, 8), NS(pre=None, post=None, comb=None)
    tail = prompt_tail.Receiver(prompt_tail.Mode.THREE, NS(rail=0), torch.device("cpu"))
    monkeypatch.setattr(tail, "receive", lambda hidden, rings, take: NS(x=x, topk=None, mix=mix, header=None))
    monkeypatch.setattr(tail, "reply", lambda header, rings: None)
    rows = NS(transition=lambda hidden, y, *a: (y, (None, None, None)), finish=lambda y, hidden, mix: (hidden, None))
    monkeypatch.setattr(model._PrefillRows, "split", lambda n: rows)
    monkeypatch.setattr(model, "_rows_exchange", lambda: None)
    for block in m.layers:
        block.attn.window_ring, block.attn.shared = None, NS()
    m.__dict__.update(prompt_replicas=tuple(m.layers[1:]), tail_side=tail, _v41_shared=NS(angles=None), _v41_skip_layer=prompt_tail.STOP)
    arriving = type("Arriving", (dict,), {"take": None})(hidden=x)
    m.opens_text_bind(opens)
    m._run_prompt_tail(arriving, torch.arange(3), object(), True)
    assert told == [(i, opens) for i in (1, 2, 3)]


def test_a_step_between_the_layers_of_a_first_chunk(monkeypatch):
    """READ_SLICES: another request's step runs while a text's first chunk waits between two layers."""
    m, told = loop(monkeypatch)
    m.opens_text_bind(True)
    chunk = parts(m, False)
    next(chunk), next(chunk)
    m.opens_text_bind(False)
    run(parts(m, None))
    run(chunk)
    assert told == [(0, True)] + [(i, False) for i in range(4)] + [(i, True) for i in range(1, 4)]


# --- which step begins a text -------------------------------------------------------------------------------------
def state(on=True):
    s = object.__new__(states.DeepseekV41ModelState)
    said = []
    s.__dict__.update(
        _opens_bind=said.append if on else None, _bos_first=np.zeros(8, dtype=np.bool_), _prompt_logprobs=np.zeros(8, dtype=np.bool_),
        v41_store_worker=None, _paged_store=None, _snapshot_hit=False, _stage_commit=None, _restore_prefix=lambda *a: None,
        temperature_np=np.zeros(8), _prefill_skip=None, _run_ahead=False, _rings_beside=False,
    )  # fmt: skip
    return s, said


def add(monkeypatch, s, index, tokens, computed):
    monkeypatch.setattr(states.DefaultModelState, "add_request", lambda *a: None)
    s.add_request(index, NS(sampling_params=None, prefill_token_ids=tokens, num_computed_tokens=computed, req_id="r", v41_store_restore=None))


def request_states(**computed):
    at = np.full(8, 99, dtype=np.int32)
    for i, n in computed.items():
        at[int(i[1:])] = n
    return NS(num_computed_tokens_np=at, req_id_to_index={f"r{i}": i for i in range(8)}, prompt_len=NS(np=at))


@pytest.mark.parametrize(
    ("tokens", "start", "at", "begins"),
    [
        ([0, 7, 8], 0, 0, True),
        ([0], 0, 0, True),
        ([0] + [9] * 9000, 0, 4096, False),  # the second chunk of a long read
        ([0] + [9] * 9000, 2048, 2048, False),  # a resumed or restored chat
        ([5, 0, 0], 0, 0, False),  # position 0 without the begin-of-text token
        ([5, 5, 0, 5], 2, 2, False),  # its id at a later position
        ([0, 7, 8, 9], 0, 4, False),  # writing
    ],
)
def test_which_step_begins_a_text(monkeypatch, tokens, start, at, begins):
    s, said = state()
    add(monkeypatch, s, 3, [0, 1], 0)  # an earlier request of the slot
    add(monkeypatch, s, 3, tokens, start)
    assert s.opens_text([3], request_states(r3=at)) is begins
    batch = NS(is_dummy_batch=False, num_reqs=1, idx_mapping_np=np.array([3]))
    with s.prefill_skip_context(batch, request_states(r3=at), CUDAGraphMode.NONE):
        assert said == [begins]
    assert said == [begins, False]


def test_a_text_that_starts_again_begins_again(monkeypatch):
    s, _ = state()
    add(monkeypatch, s, 1, [0, 7], 0)
    assert not s.opens_text([1], request_states(r1=2))
    add(monkeypatch, s, 1, [0, 7, 11, 12], 0)  # put back and read again from the start, with its answer so far
    assert s.opens_text([1], request_states(r1=0))


def test_what_is_refused(monkeypatch):
    s, said = state()
    add(monkeypatch, s, 1, [0, 7], 0)
    add(monkeypatch, s, 2, [0, 7], 0)
    with pytest.raises(RuntimeError, match="step of 2 requests"):
        s.opens_text([1, 2], request_states(r1=0, r2=9))
    assert not s.opens_text([1, 2], request_states(r1=9, r2=9))
    batch = NS(is_dummy_batch=False, num_reqs=1, idx_mapping_np=np.array([1]))
    with pytest.raises(RuntimeError, match="captured graph"):
        with s.prefill_skip_context(batch, request_states(r1=0), CUDAGraphMode.FULL):
            pass
    with pytest.raises(KeyError):
        with s.prefill_skip_context(batch, request_states(r1=0), CUDAGraphMode.NONE):
            raise KeyError
    assert said == [True, False]  # taken back after an error too


def test_warm_up_and_off_say_nothing(monkeypatch):
    s, said = state()
    add(monkeypatch, s, 1, [0, 7], 0)
    for dummy, capture in ((True, False), (False, True)):
        batch = NS(is_dummy_batch=dummy, num_reqs=1, idx_mapping_np=np.array([1]))
        with s.prefill_skip_context(batch, request_states(r1=0), CUDAGraphMode.NONE, for_capture=capture):
            pass
    s, _ = state(on=False)
    add(monkeypatch, s, 1, [0, 7], 0)
    assert not s.opens_text([1], request_states(r1=0))
    with s.prefill_skip_context(NS(is_dummy_batch=False, num_reqs=1, idx_mapping_np=np.array([1])), request_states(r1=0), CUDAGraphMode.FULL):
        pass
    assert not said


# --- the runner ---------------------------------------------------------------------------------------------------
class Asked(Exception):
    pass


@pytest.mark.parametrize("rows", [1, 2, 5, 6, 7])
@pytest.mark.parametrize("guarded", [True, False])
@pytest.mark.parametrize("dummy", [False, True])
def test_a_short_prompt_that_begins_a_text_takes_no_graph(monkeypatch, rows, guarded, dummy):
    s, _ = state(on=guarded)
    add(monkeypatch, s, 3, [0] + [7] * (rows - 1), 0)
    runner = object.__new__(model_runner.GPUModelRunner)
    nothing = lambda *a, **k: None  # noqa: E731
    known = request_states(r3=0)
    known.num_computed_prefill_tokens = known.num_computed_tokens_np
    known.prefill_len = NS(np=np.full(8, rows))
    runner.__dict__.update(
        device=torch.device("cpu"), v41_multi_seq=None, inputs_ahead=None, round_ahead=None, turn_ring=nothing, model_state=s, req_states=known, is_encoder_decoder=False,
        cudagraph_manager=None, dp_size=1, dp_rank=0, block_tables=NS(apply_staged_writes=nothing), kv_connector=NS(handle_preemptions=nothing),
        **dict.fromkeys(("update_pp_decode_requests", "finish_requests", "free_states", "add_requests", "update_requests"), nothing),
    )  # fmt: skip

    def dispatch(*a, need_eager, **k):
        raise Asked(need_eager)

    monkeypatch.setattr(model_runner, "dispatch_cg_and_sync_dp", dispatch)
    step = NS(num_scheduled_tokens={"r3": rows}, total_num_scheduled_tokens=rows, new_block_ids_to_zero=None, kv_block_copies=None, scheduled_encoder_inputs=None, v41_begun=False, v41_shadow=None)
    with pytest.raises(Asked) as asked:
        next(runner.execute_parts(step, None, dummy_run=dummy))
    assert asked.value.args == (guarded and not dummy,)


# --- the store ----------------------------------------------------------------------------------------------------
def test_a_chat_stored_without_the_switch_is_not_read_with_it(tmp_path):
    config = NS(
        model_config=NS(model=str(tmp_path)), speculative_config=None, load_config=NS(model_loader_extra_config=None), compute_hash=lambda: "c",
    )  # fmt: skip
    off, on = (fingerprint_inputs(config, {}, {"VLLM_V41_NON_BOS_GUARD": value}) for value in "01")
    assert off != on

