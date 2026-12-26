# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The program test_v41_kept_chat_request.py runs in a process of its own, once with VLLM_V41_KEPT_CHAT off and once with it on.

It draws one sequence of /v1/messages bodies (chats that go on, branch, are edited in the middle, change tools, system text
or effort; refused, cut off and image requests between them), sends them through the real route, protocol, conversion,
parser, renderer and token cache, and writes a line a request: the status and a digest of everything the engine would get.

usage: kept_chat_requests.py OUT REQUESTS [FILE OLD NEW]     FILE OLD NEW: a build broken on purpose, OLD replaced in FILE"""

import asyncio
import contextvars
import hashlib
import importlib.machinery
import json
import logging
import os
import random
import re
import sys
import types

OUT, COUNT, BREAK = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
if BREAK:
    _code = importlib.machinery.SourceFileLoader.get_code

    def get_code(self, name):
        if not self.path.endswith(BREAK[0]):
            return _code(self, name)
        source = open(self.path).read()
        assert source.count(BREAK[1]) == 1, f"{BREAK[1]!r} stands {source.count(BREAK[1])} times in {BREAK[0]}"
        return compile(source.replace(BREAK[1], BREAK[2]), self.path, "exec")

    importlib.machinery.SourceFileLoader.get_code = get_code


class _Absent(types.ModuleType):
    """A module that loads a card library when it is imported; nothing here calls one."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return 30 if name.isupper() else None


for _name in ("vllm._C", "vllm._C_gguf"):
    sys.modules.setdefault(_name, types.ModuleType(_name))
sys.modules["vllm.model_executor.kernels.mhc.deepseek_v41_regs"] = _Absent("vllm.model_executor.kernels.mhc.deepseek_v41_regs")

from fastapi import FastAPI  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "renderers"))
from test_v41_kept_chat import Body, exact, words  # noqa: E402

TOOLS = [[{"name": f"f{k}", "description": "d" * k, "input_schema": {"type": "object", "properties": {"n": {"minimum": low}}}}
          for k in range(3)] for low in (1, 1.0, True)]  # fmt: skip
HOUR = contextvars.ContextVar("hour", default=0)  # the clock of one request: a call without an id is given it as one


def sha(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def say(r, most=12):
    return words(r, most).replace("\ud800", "")  # half a character: the tokenizer refuses the whole request


def new_chat(r):
    chat = Body(r)
    chat.members = {"model": "m", "max_tokens": 5, "system": [{"type": "text", "text": say(r)}, {"type": "text", "text": say(r, 30)}],
                    "tools": TOOLS[0], "stream": True, "temperature": 0.5}  # fmt: skip
    chat.messages[0]["content"][0]["text"] = say(r, 4000 if r.random() < 0.5 else 60)
    return chat


def odd(r, chat):
    """Something else than a longer chat: other members, or messages for this one request."""
    what, m, members = r.randrange(16), chat.messages, chat.members
    if what == 0:
        members["tools"] = r.choice(TOOLS)
    elif what == 1:
        members.pop("tools", None)
    elif what == 2:
        members["system"] = r.choice([say(r), [{"type": "text", "text": "x-anthropic-billing-header: 1"}, {"type": "text", "text": say(r)}]])
    elif what == 3:
        members["output_config"] = {"effort": r.choice(["low", "medium", "high", "xhigh", "max"])}
    elif what == 4:
        members["tool_choice"] = r.choice([{"type": "auto"}, {"type": "none"}, {"type": "any"}, {"type": "tool", "name": "f1"}, {"type": "tool"}])
    elif what == 5:
        members["chat_template_kwargs"] = {"thinking": r.random() < 0.5}
    elif what == 6:
        return [*m, {"role": r.choice(["nobody", None]), "content": "x"}]
    elif what == 7:
        return [*m, {"role": "user", "content": r.choice([None, 5, [{"type": "nothing"}], [{"type": "text", "text": 7}], [5], {"a": 1}])}]
    elif what == 8:
        return [*m, {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]}]
    elif what == 9:
        return [*m, {"role": "user", "content": r.choice(["<｜deepseek_image｜>", "<image>", [{"type": "tool_result", "tool_use_id": "q", "content": "<image>"}]])}]
    elif what == 10:  # a call without an id, and a chat that goes on behind it
        chat.messages = [*m, {"role": "assistant", "content": [{"type": "tool_use", "name": "f1", "input": {"a": 1}}]},
                         {"role": "user", "content": [{"type": "tool_result", "content": "x"}]}]  # fmt: skip
    elif what == 11:
        return [*m, {"role": "assistant", "content": [{"type": "tool_use", "id": "z", "name": "a::b::c", "input": {}}]}]
    elif what == 12:
        return [*m, {"role": "assistant", "content": r.choice([say(r), [{"type": "redacted_thinking", "data": "x"}, {"type": "text", "text": say(r)}],
                                                               [{"type": "tool_result", "content": "y"}], []])}]  # fmt: skip
    elif what == 13:
        members[r.choice(["cache_salt", "stop_sequences", "top_k", "max_tokens", "temperature"])] = r.choice([None, 0, 3, "x", ["a"], True])
    elif what == 14:
        return [*m, {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "z",
                                                  "content": [{"type": "tool_reference", "tool_name": "f1"}, {"type": "text", "text": "t"}]}]}]  # fmt: skip
    return None


def bodies(r):
    """Batches of raw bodies that arrive together."""
    chats, passing = [], ("cache_salt", "stop_sequences", "top_k", "max_tokens", "temperature", "tool_choice")
    while True:
        if len(chats) < 2 or r.random() < 0.04:
            chats.append(new_chat(r))
            if len(chats) > 14:
                del chats[r.randrange(len(chats))]
        batch = []
        for _ in range(r.choice([1, 1, 1, 2, 3])):
            chat, once = r.choice(chats[-3:] if r.random() < 0.7 else chats), None
            before = dict(chat.members)
            if r.random() < 0.2:
                once = odd(r, chat)
                after = {k: v for k, v in chat.members.items() if k not in passing} | {k: before[k] for k in passing if k in before}
            else:
                chat.step()
                chat.members = {**chat.members, "max_tokens": 5, "system": before["system"]}
                after = dict(chat.members)
            if r.random() < 0.03:
                chats.append(chat.branch())
            stay = chat.messages
            chat.messages = stay if once is None else once
            try:
                raw = chat.body(style=3 if r.random() < 0.9 else None, first=1)
            except (KeyError, TypeError):  # an odd last message cannot take the cache mark
                raw = json.dumps({**chat.members, "messages": chat.messages}, ensure_ascii=False).encode("utf-8", "surrogatepass")
            chat.messages, chat.members = stay, after
            raw = raw.replace("\ud800".encode("utf-8", "surrogatepass"), b"").replace(b"\\ud800", b"")
            batch.append(raw[: r.randrange(len(raw))] if r.random() < 0.01 else raw)
        yield batch


def application():
    from vllm.engine.arg_utils import EngineArgs
    from vllm.entrypoints.anthropic import api_router, serving
    from vllm.entrypoints.openai.server_utils import validation_exception_handler
    from vllm.entrypoints.serve.render.serving import OpenAIServingRender
    from vllm.renderers import renderer_from_config
    from vllm.v1.core.sched import v41_multi_seq

    v41_multi_seq._unsupported = v41_multi_seq._snapshot_unsupported = lambda config: []  # the cards' settings are not here
    model = os.environ["V41_STORE_MODEL_BASE"]
    config = EngineArgs(
        model=model, tokenizer_mode="deepseek_v41", dtype="half", load_format="dummy", tensor_parallel_size=4, pipeline_parallel_size=2,
        max_model_len=524288, max_num_seqs=4, max_num_batched_tokens=4096, async_scheduling=False, distributed_executor_backend="mp",
        enforce_eager=True,
    ).create_engine_config()  # fmt: skip
    render = OpenAIServingRender(
        config.model_config, renderer_from_config(config), None, request_logger=None, chat_template=None,
        chat_template_content_format="auto", enable_auto_tools=True, tool_parser="deepseek_v41", reasoning_parser="deepseek_v4",
        default_chat_template_kwargs={"thinking": True},
    )  # fmt: skip
    serving.time = types.SimpleNamespace(time=HOUR.get)

    class Handler(serving.AnthropicServingMessages):
        def __init__(self):
            pass

        async def create_messages(self, request, raw_request=None):
            self._refuse_dropped_fields(request)
            chat = self._convert_anthropic_to_openai_request(request)
            got = await render.render_chat(chat)
            if not isinstance(got, tuple):
                return got
            conversation, (engine,) = got
            ids, text = engine.pop("prompt_token_ids"), engine.pop("prompt")
            engine.pop("arrival_time", None)
            fields = {k: v for k, v in chat.__dict__.items() if k not in ("messages", "request_id")}  # the id is drawn anew
            parts = {
                "fields": re.sub(r" at 0x[0-9a-f]+", "", repr(fields)), "messages": repr(exact(chat.messages)), "conversation": repr(exact(conversation)),
                "ids": repr(list(ids)), "i32": ids.i32.tobytes() if hasattr(ids, "i32") else b"", "text": str(text),
                "spans": repr(getattr(text, "special_spans", None)), "rest": repr(engine),
            }  # fmt: skip
            line = " ".join(f"{k}:{sha(v)}" for k, v in parts.items()) + f" tokens:{len(ids)}"

            async def answer():
                yield line

            return answer()

    app = FastAPI()
    app.include_router(api_router.router)
    app.state.anthropic_serving_messages = Handler()
    app.state.args = types.SimpleNamespace(log_error_stack=False)
    app.exception_handler(RequestValidationError)(validation_exception_handler)
    return app


async def post(app, raw, hour):
    HOUR.set(hour)
    sent, status, out = False, None, []

    async def receive():
        nonlocal sent
        if sent:
            await asyncio.Event().wait()
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        else:
            out.append(message.get("body", b""))

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/v1/messages", "raw_path": b"/v1/messages", "query_string": b"", "root_path": "", "server": ("127.0.0.1", 80),
             "headers": [(b"content-type", b"application/json"), (b"host", b"x")], "client": ("127.0.0.1", 1), "state": {}}  # fmt: skip
    try:
        await app(scope, receive, send)
    except Exception as error:  # noqa: BLE001 - what is raised is part of the comparison
        return f"{status} raised {type(error).__name__} {sha(str(error))}"
    body = b"".join(out)
    return f"{status} {body.decode() if status == 200 else sha(body)}"


async def main():
    logging.disable(logging.CRITICAL)
    app, lines = application(), []
    for batch in bodies(random.Random(20261225)):
        # each request in a task, and so a clock, of its own
        lines += await asyncio.gather(*(asyncio.ensure_future(post(app, raw, 1000 + len(lines) + i)) for i, raw in enumerate(batch)))
        if len(lines) >= COUNT:
            break
    from vllm.renderers import span_token_cache

    (cache,) = span_token_cache._CACHES.values()
    with open(OUT, "w") as file:
        file.write("\n".join([json.dumps(cache.stats), *lines]))


asyncio.run(main())
