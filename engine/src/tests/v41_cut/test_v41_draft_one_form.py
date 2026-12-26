# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_DRAFT_ONE_FORM: DraftChain's own start over three draft layers, their dense matrices real FP8 bytes of the real shapes.

What is alive is counted by torch's weak references to the storages. The kernels are not called."""

import gc
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from vllm.models.deepseek_v41 import draft_chain, draft_gemv
from vllm.models.deepseek_v41.draft_pack import pack_dense8, unpack_dense8
from vllm.models.deepseek_v41.dspark import DSparkDeepseekV41ForCausalLM, V41DraftModel

MIB = 1 << 20
# output rows, input columns on one of four cards
SHAPES = {
    "attn.wq_a": (1280, 5120), "attn.wkv": (512, 5120), "attn.wq_b": (8192, 1280), "attn.wo_a": (2048, 4096), "attn.wo_b": (5120, 2048),
    "ffn.shared_experts.gate_proj": (576, 5120), "ffn.shared_experts.up_proj": (576, 5120), "ffn.shared_experts.down_proj": (5120, 576),
}  # fmt: skip


def dense(name: str, i: int) -> nn.Module:
    n, k = SHAPES[name]
    g = torch.Generator().manual_seed(1000 * i + n + k)
    m = nn.Module()
    codes = torch.randint(0, 0x7F, (n, k), dtype=torch.uint8, generator=g)  # no NaN code
    m.weight = nn.Parameter(codes.view(torch.float8_e4m3fn), requires_grad=False)
    m.weight_scale_inv = nn.Parameter(
        torch.randint(110, 130, (n // 32, k // 32), dtype=torch.uint8, generator=g).view(torch.float8_e8m0fnu), requires_grad=False
    )
    draft_gemv.register_counters(m.weight)
    return m


def tree(**parts) -> nn.Module:
    m = nn.Module()
    for name, part in parts.items():
        setattr(m, name, part)
    return m


def norm() -> nn.Module:
    return tree(weight=nn.Parameter(torch.ones(4)))


def drafter() -> V41DraftModel:
    model = V41DraftModel.__new__(V41DraftModel)
    nn.Module.__init__(model)
    blocks = []
    for i in range(3):
        attn = tree(q_norm=norm(), kv_norm=norm(), attn_sink=nn.Parameter(torch.ones(4)), **{k[5:]: dense(k, i) for k in SHAPES if k[0] == "a"})
        attn.heads, attn.groups, attn.window_cache = 16, 2, NS(prefix=str(i))
        experts = nn.Module()
        experts.v41_draft_up = experts.v41_draft_down = (torch.zeros(1),) * 3
        ffn = tree(
            experts=experts, gate=tree(weight=nn.Parameter(torch.ones(4)), bias=nn.Parameter(torch.ones(4))),
            shared_experts=tree(**{k.rsplit(".", 1)[1]: dense(k, i) for k in SHAPES if k[0] == "f"}),
        )  # fmt: skip
        ffn.scale, ffn.gate.temperature = 1.5, 1.0
        block = tree(attn=attn, ffn=ffn, attn_norm=norm(), ffn_norm=norm())
        for half in ("attn", "ffn"):
            for k in ("fn", "scale", "base"):
                setattr(block, f"hc_{half}_{k}", nn.Parameter(torch.ones(4)))
        blocks.append(block)
    model.layers, model.norm, model.rope = nn.ModuleList(blocks), norm(), torch.zeros(1)
    model.chain = model.tail = None
    return model


def alive(refs: dict[str, StorageWeakRef]) -> set[str]:
    gc.collect()
    return {name for name, ref in refs.items() if not ref.expired()}


@pytest.fixture
def start(monkeypatch):
    monkeypatch.setattr(draft_gemv, "_STATE", draft_gemv._STATE | dict(starts=[], ranges=[]))
    monkeypatch.setattr(draft_chain, "ops", lambda: NS(mailbox_reset=lambda *_: None))
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.dspark.build_draft_chain", lambda model: draft_chain.DraftChain(model, 0, [16, 32, 48, 64])
    )
    monkeypatch.setenv("VLLM_V41_TAIL6", "0")

    def start(one_form: bool, chain: bool = True) -> tuple[V41DraftModel, dict[str, StorageWeakRef], dict[str, tuple]]:
        monkeypatch.setenv("VLLM_V41_DRAFT_CHAIN", str(int(chain)))
        monkeypatch.setenv("VLLM_V41_DRAFT_ONE_FORM", str(int(one_form)))
        model = drafter()
        refs, was = {}, {}
        for i, block in enumerate(model.layers):
            for name in SHAPES:
                m = block.get_submodule(name)
                refs[f"{i}.{name}"] = StorageWeakRef(m.weight.untyped_storage())
                was[f"{i}.{name}"] = (m.weight.view(torch.uint8).clone(), m.weight_scale_inv.view(torch.uint8).clone())
        DSparkDeepseekV41ForCausalLM.prepare_draft_chain(NS(model=model))
        return model, refs, was

    return start


def packed(layer: draft_chain.Layer) -> dict[str, tuple]:
    whole = tuple(torch.cat(parts) for parts in zip(*layer.wo_a, strict=True))
    return {
        "attn.wq_a": layer.wq_a, "attn.wkv": layer.wkv, "attn.wq_b": layer.wq_b, "attn.wo_a": whole, "attn.wo_b": layer.wo_b,
        "ffn.shared_experts.gate_proj": layer.shared_up[0], "ffn.shared_experts.up_proj": layer.shared_up[1],
        "ffn.shared_experts.down_proj": layer.shared_down,
    }  # fmt: skip


def test_one_form_is_left_and_the_chain_reads_the_same_bytes(start):
    for on in (False, True):
        model, refs, was = start(on)
        assert model.chain is not None
        kept = {name for name in refs if not on or name.endswith("wkv")}
        assert alive(refs) == kept
        gone = sum(n * k + n * k // 1024 for name, (n, k) in SHAPES.items() if not name.endswith("wkv")) * 3
        assert gone / MIB == pytest.approx(128, abs=0.5)  # what the switch is worth
        for i, layer in enumerate(model.chain.layers):
            for name, (codes, scales) in packed(layer).items():
                old = was[f"{i}.{name}"]
                want = pack_dense8(*old)
                assert torch.equal(codes, want[0]) and torch.equal(scales, want[1])
                assert torch.equal(unpack_dense8(codes), old[0])
        # The counters of a matrix that is gone go too: its addresses may be given out again.
        assert len(draft_gemv._STATE["starts"]) == len(draft_gemv._STATE["ranges"]) == len(kept)
        for block in model.layers:
            assert torch.equal(draft_gemv.counters_for(block.attn.wkv.weight), torch.zeros(32, dtype=torch.int32))
            block.attn.wkv.weight_scale_inv  # noqa: B018 - the prompt's keys
        draft_gemv._STATE["starts"].clear(), draft_gemv._STATE["ranges"].clear()


def test_who_still_asks_for_a_matrix_is_told(start):
    model, _, _ = start(True)
    attn, shared = model.layers[2].attn, model.layers[2].ffn.shared_experts
    for module in (attn.wq_a, attn.wq_b, attn.wo_a, attn.wo_b, shared.gate_proj, shared.up_proj, shared.down_proj):
        for name in ("weight", "weight_scale_inv"):
            with pytest.raises(AttributeError, match=name):
                getattr(module, name)


def test_the_model_never_goes_past_the_chain(start):
    """The layers' own forward is the other reader; with a chain no number of rows reaches it."""
    model, _, _ = start(True)
    for block in model.layers:
        block.forward = lambda *_: pytest.fail("a layer's own forward ran")
    for rows in (1, 4, 6, 20):
        with pytest.raises(ValueError, match="takes 5 rows"):
            model(None, torch.arange(rows), inputs_embeds=torch.zeros(rows, 5120))


def test_it_needs_the_chain(start):
    with pytest.raises(ValueError, match="needs VLLM_V41_DRAFT_CHAIN"):
        start(True, chain=False)
