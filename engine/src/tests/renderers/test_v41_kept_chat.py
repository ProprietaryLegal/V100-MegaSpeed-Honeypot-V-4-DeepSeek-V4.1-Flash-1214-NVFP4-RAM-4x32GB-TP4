# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""VLLM_V41_KEPT_CHAT, its parts one by one. The expected value of the body reader is json.loads, that of the kept
template the lean encoder's whole rendering (itself held against the checkpoint's own in test_v41_front_lean.py), and that
of the token cache a character-by-character search. The whole way from a body to the engine's input is compared in
tests/entrypoints/anthropic/test_v41_kept_chat_request.py."""

import copy
import json
import random

import pytest

from vllm.entrypoints.kept_chat import KeptChats
from vllm.renderers import span_token_cache
from vllm.third_party.deepseek_v41 import encoding_1214 as ref
from vllm.third_party.deepseek_v41 import encoding_1214_kept as kept
from vllm.third_party.deepseek_v41 import encoding_1214_lean as lean

WORDS = ["court", "the", "order\n", " of ", "<think>", "</think>", "<｜User｜>", "<｜Assistant｜>", "<tool_result>", "{content}",
         "<｜/box｜>", "é", "漢字", "😀", "\n\n", '"messages"', '"messages": [', "\\", '"', "}, {", "]", "\ud800", "\x7f", "\u2028", ""]


def words(r, most=12):
    return "".join(r.choice(WORDS) for _ in range(r.randrange(most)))


def exact(value):
    """A value and the type of every part of it (1, 1.0 and True are three things, and so is the order of keys)."""
    if isinstance(value, dict):
        return [(exact(k), exact(v)) for k, v in value.items()]
    if isinstance(value, list):
        return [exact(v) for v in value]
    return type(value).__name__, repr(value)


# ---- bodies


def number(r):
    return r.choice([1, 1.0, True, None, -0.0, 1e300, 12345678901234567890, [], {}, [1, [2.5, {"a": False}]]])


def turn(r, k):
    """An assistant message with a call or two, and the user's message with the results."""
    ids = [f"toolu_{k}_{i}" for i in range(r.randrange(3))]
    blocks = [{"type": "thinking", "thinking": words(r), "signature": "x"}] if r.random() < 0.7 else []
    blocks += [{"type": "text", "text": words(r)}] if r.random() < 0.7 or not ids else []
    blocks += [{"type": "tool_use", "id": i, "name": f"f{r.randrange(3)}", "input": {"path": words(r), "n": number(r)}} for i in ids]
    r.shuffle(ids)
    results = [{"type": "tool_result", "tool_use_id": i, "content": r.choice([words(r, 30), [{"type": "text", "text": words(r)}]])} for i in ids]
    results += [{"type": "text", "text": words(r, 30)}] if r.random() < 0.5 or not ids else []
    out = [{"role": "assistant", "content": blocks}, {"role": "user", "content": results}]
    if r.random() < 0.15:
        out.append({"role": "system", "content": r.choice([words(r), [{"type": "text", "text": words(r)}]])})
    return out


class Body:
    """A chat as a client sends it, request after request."""

    def __init__(self, r, k=0):
        self.r, self.k = r, k
        self.members = {"model": "m", "max_tokens": 5, "system": words(r), "x": number(r), "tools": [{"name": words(r)}], "a\\\"b": 1}
        self.messages = [{"role": "user", "content": [{"type": "text", "text": words(r, 60)}, {"type": "text", "text": words(r)}]}]

    def step(self):
        r = self.r
        what = r.random()
        self.k += 1
        if what < 0.75:
            self.messages += turn(r, self.k)
        elif what < 0.80:
            self.messages[r.randrange(len(self.messages))] = {"role": "user", "content": words(r)}
        elif what < 0.85:
            self.messages.insert(r.randrange(len(self.messages) + 1), {"role": "system", "content": words(r)})
        elif what < 0.90 and len(self.messages) > 2:
            del self.messages[r.randrange(1, len(self.messages)) :]
        elif what < 0.95:
            self.members[r.choice(["max_tokens", "system", "x"])] = number(r)
        else:
            items = list(self.members.items())
            r.shuffle(items)
            self.members = dict(items)

    def branch(self):
        other = Body(self.r, self.k + 1000)
        other.members, other.messages = dict(self.members), list(self.messages)
        return other

    def body(self, mark=True, first=None, style=None):
        r = self.r
        messages = self.messages
        if mark and isinstance(messages[-1]["content"], list) and messages[-1]["content"]:
            *rest, last = messages[-1]["content"]
            messages = messages[:-1] + [{**messages[-1], "content": [*rest, {**last, "cache_control": {"type": "ephemeral"}}]}]
        at = r.randrange(len(self.members) + 1) if first is None else first
        items = list(self.members.items())
        members = dict(items[:at] + [("messages", messages)] + items[at:])
        style = r.randrange(4) if style is None else style
        text = json.dumps(members, ensure_ascii=style == 1, indent=1 if style == 2 else None, separators=(",", ":") if style == 3 else None)
        return text.encode("utf-8", "surrogatepass")


def test_a_body_is_read_as_json_reads_it():
    r, bodies, reused, whole = random.Random(1225), 0, 0, []
    for _ in range(60):
        keeper = KeptChats(chats=r.choice([1, 2, 8]))
        chats = [Body(r)]
        style = r.randrange(4)
        for _ in range(40):
            chat = r.choice(chats)
            chat.step()
            if r.random() < 0.05:
                chats.append(chat.branch())
            raw = chat.body(style=style if r.random() < 0.9 else None)
            links = set(keeper._links)
            got, want = keeper.loads(raw), json.loads(raw)
            assert exact(got) == exact(want)
            reused += sum(id(m) in links for m in got["messages"])
            whole.append(all(id(m) in keeper._links for m in got["messages"]))
            bodies += 1
            assert len(keeper._chats) <= keeper._most
            alive = {id(part) for chat_ in keeper._chats for part in chat_}
            assert {id(link.part) for link in keeper._links.values()} == alive  # nothing is kept beside the last bodies
            assert all(part.chats == sum(part is p for chat_ in keeper._chats for p in chat_) for chat_ in keeper._chats for part in chat_)
    assert bodies == 2400 and reused > 10000 and all(whole)


def test_a_broken_body_is_refused_as_json_refuses_it():
    r, refused, odd = random.Random(7), 0, 0
    keeper = KeptChats()
    chat = Body(r)
    for _ in range(6):
        chat.step()
    for number_ in range(6000):
        if number_ % 50 == 0:
            chat.step()
            keeper.loads(chat.body())
        raw = bytearray(chat.body())
        for _ in range(r.randrange(1, 3)):
            at = r.randrange(len(raw))
            kind = r.randrange(4)
            if kind == 0:
                del raw[at:]
            elif kind == 1:
                raw[at] = r.randrange(256)
            elif kind == 2:
                raw[at:at] = r.choice([b",", b"]", b"}", b'"', b" ", b"\n", b"[]", b'"messages":[],', b"\\", b"\0", b"NaN"])
            else:
                del raw[at : at + r.randrange(1, 40)]
            if not raw:
                raw = bytearray(b" ")
        raw = bytes(raw)
        try:
            want = json.loads(raw)
        except Exception as error:  # noqa: BLE001 - which error is the comparison
            with pytest.raises(type(error)) as got:
                keeper.loads(raw)
            assert got.value.args == error.args
            refused += 1
        else:
            assert exact(keeper.loads(raw)) == exact(want)
            odd += 1
    assert refused > 2000 and odd > 200


@pytest.mark.parametrize("raw", [
    b"", b" ", b"[]", b"{}", b"null", b'{"messages": []}', b'{"messages": {}}', b'{"messages": "x"}', b'{"messages": [1, 2]}', b'{"messages": [{}, 1]}',
    b'{"messages": [{"a": 1}], "messages": [{"a": 2}]}', b'{"messages": [{"a": 1}], "messages": 3}', b'{"x": {"messages": [{"a": 1}]}, "messages": [{"a": 2}]}',
    b'{"x": "say \\"messages", "messages": [{"a": 2}]}', b'{"x": "\\"messages\\": [{}]", "messages": [{"a": 2}]}', b'\xef\xbb\xbf{"messages": [{"a": 1}]}',
    '{"messages": [{"a": 1}]}'.encode("utf-16"), '{"messages": [{"a": 1}]}'.encode("utf-16-le"), b'{"messages": [{"a": 1}]} x', b'{"messages": [{"a": 1},]}',
    b'{"messages": [{"a": 1}],}', b'{"messages": [{"a": 1}] "b": 2}', b'{ "b":1 , "messages" : [ {"a": 1} , {"a": NaN} ] , "c" : -1.50e3 } ',
    b'{"messages": [{"a": "\xff"}]}', b'{"messages": [{"a": "\t"}]}', b'{"b": 1 "messages": [{"a": 1}]}', b'{"messages" [{"a": 1}]}', b'{,"messages": [{"a": 1}]}',
])  # fmt: skip
def test_odd_bodies(raw):
    keeper = KeptChats()
    keeper.loads(b'{"messages": [{"a": 1}, {"a": 2}], "b": 1}')
    for _ in range(2):  # the second time an earlier one may be kept
        try:
            want = json.loads(raw)
        except Exception as error:  # noqa: BLE001
            with pytest.raises(type(error)) as got:
                keeper.loads(raw)
            assert got.value.args == error.args
        else:
            assert exact(keeper.loads(raw)) == exact(want)


def test_the_same_bytes_behind_other_messages_are_another_message():
    keeper = KeptChats()
    one = keeper.loads(b'{"messages": [{"role": "user"}, {"role": "system"}]}')["messages"]
    two = keeper.loads(b'{"messages": [{"role": "assistant"}, {"role": "system"}]}')["messages"]
    three = keeper.loads(b'{"messages": [{"role": "user"}, {"role": "system"}, {"role": "x"}]}')["messages"]
    assert one[1] is not two[1] and one[0] is three[0] and one[1] is three[1]


def test_what_a_step_made_goes_with_its_body():
    keeper = KeptChats(chats=1)
    (message,) = keeper.loads(b'{"messages": [{"a": 1}]}')["messages"]
    made = ["x"]
    keeper.keep(message, made, made)
    assert keeper.made(message) is made and keeper.made(made) is None
    keeper.keep(made, "y")
    assert keeper.made(made) == "y"
    keeper.keep({"a": 1}, "stranger")  # equal, but not from a kept body
    assert len(keeper._links) == 2
    keeper.loads(b'{"messages": [{"a": 2}]}')
    assert keeper.made(message) is None and keeper.made(made) is None and len(keeper._links) == 1


# ---- the rendered text


def entry(r, k):
    """What the parser makes of a turn (chat_utils._parse_chat_message_content, arguments as an object)."""
    ids = [f"c{k}_{i}" for i in range(r.randrange(4))]
    out = [{"role": "assistant", "content": words(r)}]
    if r.random() < 0.7:
        out[0]["reasoning"] = out[0]["reasoning_content"] = words(r)
    if ids:
        out[0]["tool_calls"] = [{"id": i, "type": "function", "function": {"name": f"f{r.randrange(3)}", "arguments": {"path": words(r), "n": number(r)}}} for i in ids]
        if r.random() < 0.8:
            r.shuffle(ids)
    out += [{"role": "tool", "tool_call_id": i, "content": words(r, 30)} for i in ids]
    if r.random() < 0.4 or not ids:
        out.append({"role": "user", "content": r.choice([words(r, 30), [{"type": "text", "text": words(r)}, {"type": "text", "text": words(r)}]])})
    if r.random() < 0.15:
        out.append({"role": "system", "content": words(r)})
    if r.random() < 0.1:  # results of the last call that has any, behind an assistant message without calls
        out.append({"role": "assistant", "content": words(r)})
        out += [{"role": "tool", "tool_call_id": f"c{max(k - 1, 0)}_{i}", "content": words(r)} for i in (2, 0, 1)]
    return out


TOOLS = [[{"type": "function", "function": {"name": f"f{k}", "description": "d", "parameters": {"type": "object", "properties": {"n": {"minimum": low}}}}} for k in range(3)] for low in (1, 1.0, True)]


def nothing(entry_):
    return None


def whole(entries, tools, mode, effort):
    return lean.encode_messages([{"role": "system", "tools": tools}, *entries], mode, reasoning_effort=effort)


def grow(r, entries, k):
    what = r.random()
    if what < 0.72:
        entries += entry(r, k)
    elif what < 0.77 and entries:
        entries[r.randrange(len(entries))] = {"role": "user", "content": words(r)}
    elif what < 0.82:
        del entries[r.randrange(1, len(entries) + 1) :]
    elif what < 0.88:  # equal but new objects: the last message without its mark, a whole chat read anew
        at = r.randrange(len(entries) + 1)
        entries[at:] = copy.deepcopy(entries[at:])
    elif what < 0.92 and any("tool_calls" in e for e in entries):  # 1 for True: equal to Python, another text
        e = r.choice([e for e in entries if "tool_calls" in e])
        new = copy.deepcopy(e)
        new["tool_calls"][0]["function"]["arguments"]["n"] = r.choice([1, 1.0, True])
        entries[next(i for i, x in enumerate(entries) if x is e)] = new
    elif what < 0.96:
        entries.insert(r.randrange(1, len(entries) + 1), {"role": "assistant", "content": words(r)})


def test_a_kept_text_is_the_whole_text():
    r, asked, cut = random.Random(1223), 0, 0
    for _ in range(250):
        keeper = kept.KeptTexts(chats=r.choice([1, 3, 8]))
        chats = [[{"role": "system", "content": words(r, 30)}, {"role": "user", "content": words(r, 60)}]]
        tools, mode, effort = TOOLS[0], "thinking", None
        for k in range(30):
            chat = r.choice(chats)
            if r.random() < 0.05:
                chats.append(list(chat))
            grow(r, chat, k)
            if r.random() < 0.05:
                tools, mode, effort = r.choice(TOOLS), r.choice(["thinking", "chat"]), r.choice([None, 75, 100, "high"])
            given = copy.deepcopy(chat)
            got, want = keeper.encode(list(chat), copy.deepcopy(tools), mode, effort, nothing), whole(chat, tools, mode, effort)
            assert type(got) is ref._Prompt and str(got) == str(want) and got.special_spans == want.special_spans
            assert exact(chat) == exact(given), "the caller's messages were changed"
            new = keeper._kept[0]
            assert new.cuts[-1] == (len(chat), len(want), len(want.special_spans), new.cuts[-1].calls)
            assert [c.at for c in new.cuts[:-1]] == [i for i, e in enumerate(chat) if e["role"] == "assistant"]
            for c in new.cuts[:: max(len(new.cuts) // 3, 1)]:  # a cut is the end of the text of what stands before it
                part = whole(chat[: c.at], tools, mode, effort)
                assert want[: c.chars] == part and want.special_spans[: c.spans] == part.special_spans
            asked, cut = asked + 1, cut + (getattr(got, "goes_on_from", None) is not None)
            assert len(keeper._kept) <= keeper._most
    assert asked == 7500 and cut > 4500


def test_messages_of_other_kinds_are_rendered_whole():
    keeper = kept.KeptTexts()
    entries = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]
    keeper.encode(entries, TOOLS[0], "thinking", None, nothing)
    for odd in ({"role": "latest_reminder", "content": "x"}, {"role": "user", "content": "x", "task": "title"}, {"role": "assistant", "content": "x", "wo_eos": True},
                {"role": "user", "content": "x", "tools": TOOLS[0]}, {"role": "system", "content": "x", "response_format": {"a": 1}}):  # fmt: skip
        chat = [*entries, {"role": "assistant", "content": "d"}, odd]
        got, want = keeper.encode(chat, TOOLS[0], "thinking", None, nothing), whole(chat, TOOLS[0], "thinking", None)
        assert str(got) == str(want) and got.special_spans == want.special_spans and len(keeper._kept) == 1


@pytest.mark.parametrize("bad", [
    {"role": "user", "content": "a " + ref.IMAGE_PLACEHOLDER}, {"role": "nobody", "content": "x"}, {"content": "x"},
    {"role": "assistant", "content": "x", "tool_calls": [{"id": "1", "function": {"name": "a::b::c", "arguments": {}}}]},
])  # fmt: skip
def test_a_message_that_is_refused_is_refused_behind_a_kept_chat(bad):
    keeper = kept.KeptTexts()
    entries = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    keeper.encode(entries, TOOLS[0], "thinking", None, nothing)
    with pytest.raises(Exception) as want:  # noqa: B017, PT011 - which error is the comparison
        whole([*entries, bad], TOOLS[0], "thinking", None)
    with pytest.raises(type(want.value)) as got:
        keeper.encode([*entries, bad], TOOLS[0], "thinking", None, nothing)
    assert got.value.args == want.value.args and len(keeper._kept) == 1


def test_only_new_messages_are_checked_and_no_chain_of_prompts_is_held():
    keeper, seen = kept.KeptTexts(), []
    chat = [{"role": "user", "content": "a"}]
    prompts = []
    for k in range(5):
        prompts.append(keeper.encode(list(chat), TOOLS[0], "thinking", None, seen.append))
        chat += [{"role": "assistant", "content": f"b{k}"}, {"role": "user", "content": f"c{k}"}]
    assert len(seen) == 9 and len(keeper._kept) == 1
    assert all(p.goes_on_from is None for p in prompts[1:-1]) and prompts[-1].goes_on_from[0] is prompts[-2]


# ---- the token cache behind it


def one_id_a_character(prompt):
    """(ids, marks) in a tokenizer whose every character is a token of its own, and every control token one id."""
    ids, marks, cursor = [], [], 0
    for start, end in prompt.special_spans:
        ids += map(ord, prompt[cursor:start])
        marks.append(len(ids))
        ids.append(-1 - sum(map(ord, prompt[start:end])))
        cursor = end
    return ids + list(map(ord, prompt[cursor:])), marks


def ids_of_kept_chats(cache_class, seed=1226):
    """Prompts of chats that go on, the ids the cache gives for them, and how often it went by what was taken over."""
    r, by_the_old, wrong, asked = random.Random(seed), 0, 0, 0
    for _ in range(120):
        keeper = kept.KeptTexts(chats=r.choice([1, 3, 8]))
        cache = cache_class(one_id_a_character, ref._Prompt, entries=r.choice([1, 3, 8]))
        direct = cache._continued
        found = []
        cache._continued = lambda *a, direct=direct, found=found: found.append(direct(*a)) or found[-1]
        chats = [[{"role": "system", "content": words(r, 30)}, {"role": "user", "content": words(r, 60)}]]
        for k in range(25):
            chat = r.choice(chats)
            if r.random() < 0.05:
                chats.append(list(chat))
            if r.random() < 0.15:  # another text of the same length: every control token stays where it was
                at = r.randrange(len(chat))
                if type(chat[at]["content"]) is str and chat[at]["content"]:
                    text = chat[at]["content"]
                    chat[at] = {**chat[at], "content": text[:-1] + ("y" if text[-1] == "x" else "x")}
            else:
                grow(r, chat, k)
            if len(chat) < 2:
                chat += [{"role": "user", "content": words(r, 20)}, {"role": "assistant", "content": words(r)}]
            prompt = keeper.encode(list(chat), TOOLS[0], "thinking", None, nothing)
            ids, _, _ = cache.tokenize(prompt, lambda: 1 / 0, None)
            asked += 1
            wrong += list(ids) != one_id_a_character(prompt)[0]
        by_the_old += sum(x is not None for x in found)
    return asked, by_the_old, wrong


def test_the_token_cache_goes_on_from_what_was_taken_over(monkeypatch):
    monkeypatch.setattr(span_token_cache, "MIN_REUSE", 1)
    monkeypatch.setattr(span_token_cache, "_PREFIX_RAM", True)  # VLLM_V41_PREFIX_RAM, as every arm has it: the prompt itself is held
    asked, by_the_old, wrong = ids_of_kept_chats(span_token_cache.SpanTokenCache)
    assert asked == 3000 and by_the_old > 1500 and wrong == 0


@pytest.mark.parametrize(("old", "new"), [
    ("n = chars + common_prefix_len(text[chars:], e.text[chars:])", "n = len(e.text)"),
    ("if e.text is old:", "if True:"),
])  # fmt: skip
def test_a_token_cache_that_trusts_more_is_caught(old, new):
    source = open(span_token_cache.__file__).read()
    assert source.count(old) == 1
    broken = {"__name__": span_token_cache.__name__, "__package__": span_token_cache.__package__}
    exec(compile(source.replace(old, new), span_token_cache.__file__, "exec"), broken)
    broken.update(MIN_REUSE=1, _PREFIX_RAM=True)
    try:
        assert ids_of_kept_chats(broken["SpanTokenCache"])[2] > 0
    except (IndexError, ValueError, TypeError):
        pass  # a cut that does not exist


def ids_where_a_control_token_became_text(cache_class):
    """The same characters twice behind the part taken over: first with a control token among them, then as plain text."""
    text = "one<T>two<T>three<T>"
    old, new = ref._Prompt(text, ((3, 6), (9, 12), (17, 20))), ref._Prompt(text + "four", ((3, 6), (17, 20)))
    cache = cache_class(one_id_a_character, ref._Prompt)
    cache.tokenize(old, lambda: 1 / 0, None)
    new.goes_on_from = (old, 6, 1)
    return list(cache.tokenize(new, lambda: 1 / 0, None)[0]), one_id_a_character(new)[0]


def test_equal_characters_are_not_enough(monkeypatch):
    monkeypatch.setattr(span_token_cache, "MIN_REUSE", 1)
    monkeypatch.setattr(span_token_cache, "_PREFIX_RAM", True)
    got, want = ids_where_a_control_token_became_text(span_token_cache.SpanTokenCache)
    assert got == want
    source, right = open(span_token_cache.__file__).read(), "m = count + common_prefix_len(spans[count:], e.spans[count:])"
    broken = {"__name__": span_token_cache.__name__, "__package__": span_token_cache.__package__}
    exec(compile(source.replace(right, "m = len(e.spans)"), span_token_cache.__file__, "exec"), broken)
    broken.update(MIN_REUSE=1, _PREFIX_RAM=True)
    got, want = ids_where_a_control_token_became_text(broken["SpanTokenCache"])
    assert source.count(right) == 1 and got != want
