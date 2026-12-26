# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_IDS_ONCE (vllm/v1/token_i32.py): a request without the lists of its whole chat gives what the lists give. The expected
values are Python's own lists and the request built from them. Eleven builds broken on purpose must be seen."""

import copy
import pickle
import random
import threading
from collections.abc import Sequence
from types import SimpleNamespace

import numpy as np
import pytest

from tests.v1.core.test_v41_token_i32 import BLOCK, HASHER, by_lists, core_request, ids_of
from vllm import envs
from vllm.renderers import prefix_token_cache, span_token_cache
from vllm.v1 import token_i32
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.core.sched.v41_multi_seq import _session_tokens_match, _tokens_of
from vllm.v1.core.sched.v41_twice import Thinking
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.request import Request
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.token_i32 import ROOM, ChainCache, FixedIds, RowIds, TokenRow, as_i32, common_len, common_len_by_parts, wire


def switches(monkeypatch, i32: bool, once: bool) -> None:
    monkeypatch.setenv("VLLM_V41_TOKEN_I32", str(int(i32)))
    monkeypatch.setenv("VLLM_V41_IDS_ONCE", str(int(once)))
    envs.disable_envs_cache() if hasattr(envs, "disable_envs_cache") else None


def through_core(monkeypatch, chains, ids, salt=None, resumable=False) -> Request:
    from vllm.v1.engine.core import EngineCore

    switches(monkeypatch, True, True)
    request = core_request(list(ids), salt)
    request.resumable = resumable
    frames = MsgpackEncoder().encode(wire(request))
    got = MsgpackDecoder(EngineCoreRequest).decode([bytes(f) for f in frames])
    core = EngineCore.__new__(EngineCore)
    core.mm_receiver_cache, core._v41_chains, core.request_block_hasher = None, chains, HASHER
    return core.preprocess_add_request(got)[0]


def the_request_is_the_same(new: Request, old: Request) -> None:
    assert type(new.prompt_token_ids) is RowIds and type(new._all_token_ids) is RowIds
    assert new.block_hashes == old.block_hashes
    assert list(new.prompt_token_ids) == old.prompt_token_ids and list(new.all_token_ids) == old._all_token_ids
    assert new.token_row.view().tolist() == old._all_token_ids
    assert (new.num_tokens, new.num_prompt_tokens, new.num_output_tokens) == (old.num_tokens, old.num_prompt_tokens, old.num_output_tokens)
    a = pickle.loads(pickle.dumps(NewRequestData.from_request(new, ([1],), new._all_token_ids)))
    b = NewRequestData.from_request(old, ([1],), old._all_token_ids)
    assert a.prompt_token_ids.tolist() == b.prompt_token_ids and a.prefill_token_ids.tolist() == b.prefill_token_ids
    n = old.num_tokens
    for end in (None, 0, n // 2, n):
        assert list(_tokens_of(new, end)) == list(_tokens_of(old, end))
    assert _session_tokens_match(new, as_i32(old._all_token_ids), n)
    for a, b in ((n - 3, n), (0, 5), (n // 3, n // 3 + 40)):  # the scheduler's and the hasher's pieces
        assert new.all_token_ids[a:b] == old.all_token_ids[a:b]
    assert Thinking(new.all_token_ids).inside == Thinking(old.all_token_ids).inside


def chats(monkeypatch) -> None:
    chains = ChainCache(BLOCK, chains=3)
    base = ids_of(1, 9003)
    edited = [*base[:2500], (base[2500] + 1) % 129280, *base[2501:]]
    for ids, salt in [
        (base, None), (base + ids_of(2, 877), None), (base + ids_of(3, 5), None), (base[:4000], None), (base[:15], None), (base, "other"),
        (base + ids_of(2, 877), "other"), (edited, None), (ids_of(9, 40), None), (base[:1], None), (base + ids_of(2, 877) + ids_of(4, 900), None),
        (base, None),
    ]:
        new, old = through_core(monkeypatch, chains, ids, salt), by_lists(monkeypatch, ids, salt)
        the_request_is_the_same(new, old)
        answer = ids_of(len(ids), 2 * ROOM + 7)  # the row moves twice
        for piece in (answer[0], answer[1:9], [], answer[9 : ROOM + 20], answer[ROOM + 20 :]):
            switches(monkeypatch, True, True); new.append_output_token_ids(piece)
            switches(monkeypatch, False, False); old.append_output_token_ids(piece)
        switches(monkeypatch, True, True)
        the_request_is_the_same(new, old)
        assert len(chains._chains) <= 3


def test_a_chat_that_grows_branches_shrinks_and_changes_salt(monkeypatch):
    chats(monkeypatch)


def test_a_streamed_request_keeps_its_lists(monkeypatch):
    new = through_core(monkeypatch, ChainCache(BLOCK), ids_of(1, 200), resumable=True)
    assert type(new.prompt_token_ids) is list and type(new._all_token_ids) is list


def reads(ids: Sequence[int], rng: random.Random) -> list:
    """What Python's list answers to; an error by its kind."""
    out = []
    n = len(ids)

    def ask(f):
        try:
            out.append(f())
        except (IndexError, ValueError, TypeError) as e:
            out.append(type(e))

    for _ in range(60):
        i, a, b, k = rng.randrange(-n - 2, n + 2), rng.randrange(-n - 2, n + 2), rng.randrange(-n - 2, n + 2), rng.choice([1, 1, 1, 2, -1, 7])
        x = rng.choice([ids[rng.randrange(n)] if n else 0, 129279, -1])
        for f in (lambda: ids[i], lambda: ids[a:b:k], lambda: ids[a:], lambda: ids[:b], lambda: x in ids, lambda: ids.count(x),
                  lambda: ids.index(x), lambda: ids.index(x, a), lambda: ids.index(x, max(a, 0), max(b, 0))):
            ask(f)
    ask(lambda: list(ids)); ask(lambda: list(reversed(ids))); ask(lambda: len(ids)); ask(lambda: bool(ids)); ask(lambda: ids.copy()); ask(lambda: ids["a"])
    return out


def pieces_differ() -> int:
    wrong = 0
    for n in (0, 1, 2, 50, ROOM - 1, ROOM, ROOM + 1, 3 * ROOM + 5):
        whole = [x % 900 for x in ids_of(n, n + 30)]
        row = TokenRow(np.array(whole[:n], dtype=np.int32))
        prompt, text = RowIds(row, n), RowIds(row)
        row.extend(whole[n:])
        wrong += reads(prompt, random.Random(n)) != reads(whole[:n], random.Random(n))
        wrong += reads(text, random.Random(n)) != reads(whole, random.Random(n))
    return wrong


def test_ids_read_from_a_row_answer_as_a_list_does():
    assert pieces_differ() == 0
    row = TokenRow(np.arange(9, dtype=np.int32))
    ids = RowIds(row, 9)
    assert ids == list(range(9)) and ids == RowIds(row) and ids != list(range(8)) and all(type(x) is int for x in (*ids, ids[3], *ids[2:4]))
    assert not isinstance(ids, list)  # C code that wants a list must fail, not read an empty one
    for wrong in (lambda: [1] + ids, lambda: pickle.dumps(ids), lambda: ids.__setitem__(0, 1), lambda: hash(ids)):
        with pytest.raises((TypeError, AttributeError)):
            wrong()
    with pytest.raises(IndexError):
        RowIds(row, 10)


def first_difference_is_wrong() -> int:
    rng, wrong = random.Random(3), 0
    for n in (0, 1, 2047, 2048, 2049, 18431, 18432, 18433, 60000):
        a = np.array(ids_of(n + 1, n), dtype=np.int32)
        for at in {0, 1, n - 1, n, rng.randrange(n + 1), min(n, 2048), min(n, 18432)}:
            b = np.concatenate((a, a[:5]))
            if 0 <= at < n:
                b[at] += 1
            wrong += common_len_by_parts(a, b) != common_len(a, b)
    return wrong


def test_the_first_difference_by_parts():
    assert first_difference_is_wrong() == 0


def cache_differs(monkeypatch) -> int:
    """The web server's token cache on chats that go on, branch and start again: today's lists against the shared ones. Each
    character is a token of its own, each '|' a control token, so the ids are known without a model."""
    from vllm.tokenizers.deepseek_v41 import Prompt1214

    def encode(prompt):
        spans = {s for s, _ in prompt.special_spans}
        return [ord(c) + (1000 if i in spans else 0) for i, c in enumerate(str(prompt))], [s for s, _ in prompt.special_spans]

    monkeypatch.setattr(span_token_cache, "MIN_REUSE", 4)
    monkeypatch.setattr(span_token_cache, "_PREFIX_RAM", True)
    monkeypatch.setattr(prefix_token_cache, "_PREFIX_RAM", True)
    rng, wrong = random.Random(41), 0
    switches(monkeypatch, True, True)
    cache = span_token_cache.SpanTokenCache(encode, Prompt1214, entries=4)
    chats, held = ["|"], []
    for _ in range(300):
        text = rng.choice(chats)
        text = text[: rng.randrange(1, len(text) + 1)] if rng.random() < 0.3 else text
        text += "".join(rng.choice("abcdefgh|") for _ in range(rng.randrange(1, 30))) + "|"
        chats = [*chats[-5:], text]
        prompt = Prompt1214(text, tuple((i, i + 1) for i, c in enumerate(text) if c == "|"))
        ids, _, _ = cache.tokenize(prompt, lambda: pytest.fail("no truncation here"), None)
        want = encode(prompt)[0]
        wrong += list(ids) != want or as_i32(ids).tolist() != want or type(ids) is not FixedIds
        if rng.random() < 0.5:
            held.append((ids, want))  # its request still runs
        del ids
    assert cache.stats["hits"] > 200
    return wrong + sum(list(ids) != want for ids, want in held)  # what was handed out never changed


def test_the_token_cache_shares_its_lists(monkeypatch):
    assert cache_differs(monkeypatch) == 0


def threads_differ(monkeypatch) -> int:
    """Two renderer threads go on from the same kept chat at the same moment: neither may touch the list the other one reads."""
    from vllm.tokenizers.deepseek_v41 import Prompt1214

    both = threading.Barrier(2)

    def encode(prompt):
        if meet:
            both.wait(10)  # each has found the entry, neither has joined its ids
        return [ord(c) for c in str(prompt)], [s for s, _ in prompt.special_spans]

    monkeypatch.setattr(span_token_cache, "MIN_REUSE", 4)
    switches(monkeypatch, True, True)
    cache, wrong = span_token_cache.SpanTokenCache(encode, Prompt1214, entries=4), 0
    prompt = lambda text: Prompt1214(text, tuple((i, i + 1) for i, c in enumerate(text) if c == "|"))
    for lap in range(40):
        meet, text = False, f"{lap}" + "abc" * 2000 + "|"
        cache.tokenize(prompt(text), None, None)
        meet, out = True, {}
        ask = lambda end: out.__setitem__(end, cache.tokenize(prompt(text + end * 300 + "|"), None, None)[0])
        pair = [threading.Thread(target=ask, args=(end,)) for end in "xy"]
        for thread in pair:
            thread.start()
        for thread in pair:
            thread.join()
        wrong += sum(list(ids) != [ord(c) for c in text + end * 300 + "|"] or as_i32(ids).tolist() != ids for end, ids in out.items()) + (len(out) != 2)
    return wrong


@pytest.mark.parametrize("over", [True, False])
def test_a_list_goes_on_when_its_request_is_over(monkeypatch, over):
    from vllm.tokenizers.deepseek_v41 import Prompt1214

    monkeypatch.setattr(span_token_cache, "MIN_REUSE", 4)
    switches(monkeypatch, True, True)
    encode = lambda prompt: ([ord(c) for c in str(prompt)], [s for s, _ in prompt.special_spans])
    cache, text, held, places = span_token_cache.SpanTokenCache(encode, Prompt1214, entries=4), "abcdefgh|", [], []
    for _ in range(12):
        text += "more|"
        ids = cache.tokenize(Prompt1214(text, tuple((i, i + 1) for i, c in enumerate(text) if c == "|")), None, None)[0]
        assert ids == [ord(c) for c in text] == as_i32(ids).tolist()
        places.append(id(ids))
        if not over:
            held.append(ids)
        del ids
    assert len(set(places)) == (1 if over else 12)


def test_two_threads_of_one_chat(monkeypatch):
    assert threads_differ(monkeypatch) == 0


def test_shared_ids_cannot_be_changed():
    ids = FixedIds([1, 2, 3, 4], np.array([1, 2, 3, 4], dtype=np.int32))
    for change in (lambda: ids.append(1), lambda: ids.extend([1]), lambda: ids.pop(), lambda: ids.clear(), lambda: ids.sort(), lambda: ids.__setitem__(0, 1),
                   lambda: ids.__delitem__(0), lambda: ids.insert(0, 1), lambda: ids.__iadd__([1]), lambda: ids.reverse(), lambda: ids.remove(1)):
        with pytest.raises(TypeError):
            change()
    assert ids == [1, 2, 3, 4] and ids + [5] == [1, 2, 3, 4, 5] and type(ids[1:]) is list
    again = pickle.loads(pickle.dumps(ids))
    assert again == ids and again.i32.tolist() == ids and copy.deepcopy(ids) == ids
    assert FixedIds.grown(ids, 4, []) == [1, 2, 3, 4] and FixedIds.grown(ids, 0, [7]).i32.tolist() == [7]


def test_the_switch_needs_the_arrays(monkeypatch):
    switches(monkeypatch, False, True)
    with pytest.raises(ValueError, match="needs VLLM_V41_TOKEN_I32"):
        token_i32.once()


def test_broken_builds_are_seen(monkeypatch):
    def one_off(self, row, end=None):
        self._row, self._end = row, None if end is None else max(0, end - 1)

    def seen(owner, name, broken, look):
        with monkeypatch.context() as m:
            m.setattr(owner, name, broken)
            try:
                bad = look() or 0
            except (AssertionError, IndexError, RuntimeError):
                bad = 1
        assert bad, f"{name} broken and not seen"

    whole = lambda: chats(monkeypatch)
    seen(RowIds, "__init__", one_off, whole)
    seen(TokenRow, "extend", lambda self, ids: None, whole)
    extend = TokenRow.extend
    seen(TokenRow, "extend", lambda self, ids: (extend(self, ids), extend(self, ids)), whole)  # the answer twice
    seen(token_i32, "common_len_by_parts", lambda a, b: min(len(a), len(b)), whole)  # another chat's hashes taken over
    seen(RowIds, "__reversed__", lambda self: iter(self[::-1][:-1]), pieces_differ)
    grown = FixedIds.grown.__func__
    seen(FixedIds, "grown", classmethod(lambda cls, head, end, tail: grown(cls, head, len(head), tail)), lambda: cache_differs(monkeypatch))

    def in_place(cls, head, end, tail):  # the list that was handed out goes on as the next prompt's
        list.__delitem__(head, slice(end, None)); list.extend(head, tail)
        head.i32 = np.array(head, dtype=np.int32)
        return head

    seen(FixedIds, "grown", classmethod(in_place), lambda: cache_differs(monkeypatch))
    # Nobody asks who else holds the list: the ids of a request that still runs, or of another thread's, are changed.
    nobody_asks = SimpleNamespace(getrefcount=lambda ids: 2)
    seen(span_token_cache, "sys", nobody_asks, lambda: cache_differs(monkeypatch))
    seen(span_token_cache, "sys", nobody_asks, lambda: threads_differ(monkeypatch))
    # The list goes on with yesterday's array beside it.
    seen(FixedIds, "grow", lambda self, end, tail: (list.__delitem__(self, slice(end, None)), list.extend(self, tail), self)[2], lambda: cache_differs(monkeypatch))
