# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ASK6 and VLLM_V41_KEYS6 in the attention's own forward: which launches run, on what, and in which order. No card.

The bytes of the two libraries are in tests/v41_cut/test_v41_ask6.py and test_v41_keys6.py."""

import importlib.util
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

from vllm.model_executor.kernels import v41ask6_bind, v41keys6_bind
from vllm.models.deepseek_v41 import model, prepare_side, six_rows

spec = importlib.util.spec_from_file_location("skip_keys", Path(__file__).with_name("test_deepseek_v41_skip_keys.py"))
skip_keys = importlib.util.module_from_spec(spec)
spec.loader.exec_module(skip_keys)


@pytest.fixture
def layer(monkeypatch):
    """A source layer of six rows in a graph, with recorders for its kernels; .asked and .kept hold what the two launches got."""

    def make(*, ask: bool, keys: bool, rows: int = 6, capturing: bool = True, ratio: int = 2, rank: int = 0, source: bool = True, side: bool = False):
        monkeypatch.setenv("VLLM_V41_ASK6", str(int(ask)))
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
        a, wrote, ran = skip_keys.attention(monkeypatch, norm_rows=False, ratio=ratio)
        a.asked, a.kept, a.wrote, a.ran = [], [], wrote, ran
        a.__dict__["wq_b"] = lambda q: torch.zeros(len(q), 1024)
        a.shared.angles = torch.arange(2 * 4096 * 64.0).view(2, 4096, 64)
        a.shared.step_angles = lambda compressed: a.shared.angles[int(bool(compressed))]
        places = 4096 // ratio
        for name, width in (("index", 68), ("hot", 288), ("host", 288)):
            setattr(a.shared.store, name, {20: torch.zeros(places, width, dtype=torch.uint8), 2: None})
        a.shared.store.rank = rank
        state = NS(partial=torch.zeros(2), candidates=torch.zeros(7), metadata=torch.zeros(3), position=torch.zeros(1))
        old = a.__dict__["compressor"]
        a.__dict__["compressor"] = type("C", (), {"state": state, "__call__": lambda self, *x, **k: ran.append("compressor") or old(*x, **k)})()
        weight = lambda name: NS(weight=name)  # noqa: E731

        class Indexer(type(a.indexer)):
            wq_b, weights_proj = weight("wq"), weight("wp")

            def __call__(self, *given):
                ran.append(("indexer", given[10]))  # `asked`, before the limits of the layer
                return torch.zeros(1)

        a.__dict__["indexer"] = Indexer()

        def ask6(low, wq, angles, x, wp):
            a.asked.append((low, wq, angles, x, wp))
            return "queries", "weights"

        monkeypatch.setattr(v41ask6_bind, "ask6", ask6)
        if keys:
            a.keys6 = lambda *given: a.kept.append(given) or (torch.ones(rows, 512).half(), torch.full((rows, 128), 2.0).half())
        if not source:  # a layer that searches the rows another one keeps
            del a.__dict__["compressor"]
        if side:
            a.shared.prep_stream = "side"
            monkeypatch.setattr(model, "FUSE_ATTN_PREP", True)
            monkeypatch.setattr(model.V41Attention, "_prep_fused", lambda self, n, q, k, *_: ran.append("queries") or (self.wq_b(q).view(n, 2, 512), k))

            def launch(stream, project, prepare, ask=None):
                low, kv = project()
                asked = None if ask is None else ask(low)
                query, window = prepare(low, kv)
                said = lambda what: lambda: ran.append(what)  # noqa: E731
                return NS(normalized=low, query=query, window=window, asked=asked, wait_for_index=said("asked"), wait_for_attention=said("joined"))

            monkeypatch.setattr(prepare_side, "launch", launch)
        x = torch.randn(rows, 5120, generator=torch.Generator().manual_seed(1)).half()
        positions = torch.arange(100, 100 + rows)
        a.forward(x, positions, None)
        return a, x, positions

    return make


def stored(a) -> set[str]:
    return {w[0] for w in a.wrote}


@pytest.mark.parametrize("how", [dict(ask=False, keys=False), dict(ask=True, keys=True, capturing=False), dict(ask=True, keys=True, rows=12)])
def test_the_ordinary_launches_stay(layer, how):
    a, *_ = layer(**how)
    assert not a.asked and not a.kept
    assert {"rows", "keys"} <= stored(a) and "compressor" in a.ran and ("indexer", None) in a.ran


def test_ask6_hands_the_indexer_its_answer(layer):
    a, x, _ = layer(ask=True, keys=False)
    ((low, wq, angles, given, wp),) = a.asked
    assert torch.equal(low, x * 2) and given is x and (wq, wp) == ("wq", "wp")
    assert torch.equal(angles, a.shared.angles[1, :6]) and ("indexer", ("queries", "weights")) in a.ran
    assert {"rows", "keys"} <= stored(a)


@pytest.mark.parametrize("ratio, rank", [(2, 0), (2, 3), (1, 0), (1, 1)])
def test_keys6_gets_the_layers_own_tensors(layer, ratio, rank):
    a, x, positions = layer(ask=False, keys=True, ratio=ratio, rank=rank)
    ((given, at, valid, angles, pair, index, hot, host),) = a.kept
    store, state = a.shared.store, a.compressor.state
    assert given is x and at is positions and valid.all()
    assert torch.equal(angles, a.shared.angles[1, :7])  # row 6: the position before the first
    assert index is store.index[20] and hot is store.hot[20] and host is (store.host[20] if rank == 0 else None)
    assert pair is None if ratio == 1 else all(p is q for p, q in zip(pair, (state.partial, state.candidates, state.metadata, state.position), strict=True))
    assert not {"rows", "keys"} & stored(a) and "compressor" not in a.ran
    compact, key = a.shared.export
    assert float(compact.min()) == 1 and float(key.min()) == 2


@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("source", [False, True], ids=["searches", "keeps rows too"])
def test_high_beside_takes_the_layers_that_only_search(layer, monkeypatch, source, beside):
    """VLLM_V41_HIGH_BESIDE: their queries too are made beside the index search; without it only a source layer's are."""
    monkeypatch.setenv("VLLM_V41_HIGH_BESIDE", str(int(beside)))
    a, *_ = layer(ask=True, keys=False, source=source, side=True)
    ran = [r if isinstance(r, str) else r[0] for r in a.ran]
    searched = ran.index("indexer")
    assert ("asked" in ran, "joined" in ran) == ((source or beside,) * 2)
    if source or beside:
        assert ran.index("queries") < ran.index("asked") < searched < ran.index("joined")
    assert a.ran[searched] == ("indexer", ("queries", "weights")) and len(a.asked) == 1


@pytest.mark.parametrize("how", [dict(rows=12), dict(capturing=False)], ids=["twelve rows", "no graph"])
def test_high_beside_is_for_a_rounds_graph(layer, monkeypatch, how):
    monkeypatch.setenv("VLLM_V41_HIGH_BESIDE", "1")
    a, *_ = layer(ask=False, keys=False, source=False, side=True, **how)
    assert not {"asked", "joined"} & {r for r in a.ran if isinstance(r, str)}


@pytest.mark.parametrize("off", ["PREP_SIDE6", "ASK6", "SEEK6"])
def test_high_beside_needs_what_it_was_measured_with(monkeypatch, off):
    for name in ("HIGH_BESIDE", "PREP_SIDE6", "ASK6", "SEEK6", "STEP_ROPE"):
        monkeypatch.setenv(f"VLLM_V41_{name}", str(int(name != off)))
    with pytest.raises(ValueError, match=f"VLLM_V41_HIGH_BESIDE needs VLLM_V41_{off}$"):
        six_rows.prepare(torch.device("cpu"))


def test_the_side_stream_asks_before_it_says_the_question_is_there(monkeypatch):
    seen = []

    class Stream(NS):
        def wait_stream(self, other):
            seen.append(f"{self.name} waits for {other.name}")

        def record_event(self):
            seen.append("event")
            return "event"

    caller, side = Stream(name="caller"), Stream(name="side")

    @contextmanager
    def stream(s):
        yield

    class Output(NS):
        def record_stream(self, s):
            seen.append(f"{self.name} kept for {s.name}")

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: caller)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    make = lambda *names: seen.append(names[0]) or tuple(Output(name=n) for n in names)  # noqa: E731
    p = prepare_side.launch(side, lambda: make("low", "kv"), lambda q, k: make("query", "window"), lambda q: make("ask", "weights"))
    assert seen[:5] == ["side waits for caller", "low", "ask", "event", "query"]
    assert {f"{n} kept for caller" for n in ("low", "query", "window", "ask", "weights")} == set(seen[5:])
    assert [o.name for o in p.asked] == ["ask", "weights"]
    assert prepare_side.launch(side, lambda: make("low", "kv"), lambda q, k: make("query", "window")).asked is None


@pytest.mark.parametrize("name", ["VLLM_V41_ASK6", "VLLM_V41_KEYS6"])
def test_it_needs_the_steps_angles(monkeypatch, name):
    monkeypatch.setenv(name, "1")
    monkeypatch.setenv("VLLM_V41_STEP_ROPE", "0")
    with pytest.raises(ValueError, match=f"{name} needs VLLM_V41_STEP_ROPE"):
        six_rows.prepare(torch.device("cuda", 0))


def test_only_source_layers_get_the_launch(monkeypatch):
    made = []
    monkeypatch.setattr(v41keys6_bind, "library", lambda: "lib")
    monkeypatch.setattr(v41keys6_bind, "new_work", lambda lib, device: "work")
    monkeypatch.setattr(v41keys6_bind, "Keys6", lambda *a: made.append(a) or NS(pack=torch.zeros(4) if a[2] is not None else None))
    w = lambda name: NS(weight=name)  # noqa: E731
    indexer = NS(wk=w("wk"), k_norm=w("k_norm"))
    two = NS(layer=2, indexer=indexer, compressor=NS(ratio=2, wkv=w("wkv"), wgate=w("wgate"), norm=w("norm")))
    one = NS(layer=20, indexer=indexer, compressor=NS(ratio=1, wkv=w("wkv"), norm=w("norm")))
    plain = NS(layer=24, indexer=indexer)
    six_rows._prepare_keys(torch.device("cpu"), [two, plain, one])
    assert made == [("lib", "wkv", "wgate", "norm", "wk", "k_norm", "work"), ("lib", "wkv", None, "norm", "wk", "k_norm", "work")]
    assert two.keys6 and one.keys6 and not hasattr(plain, "keys6") and model.V41Attention.keys6 is None


@pytest.mark.parametrize("bind", [v41ask6_bind, v41keys6_bind])
def test_a_changed_library_stops_the_boot(monkeypatch, tmp_path, bind):
    name = Path(bind.__file__).stem.removesuffix("_bind")
    (tmp_path / f"{name}.so").write_bytes(b"not what was built")
    (tmp_path / f"{name}.sha256").write_text("0" * 64)
    monkeypatch.setattr(bind, "__file__", str(tmp_path / f"{name}_bind.py"))
    bind.library.cache_clear()
    with pytest.raises(RuntimeError, match="digest"):
        bind.library()
