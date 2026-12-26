#!/usr/bin/env python3
"""bench.py: measure a running server as the figures of this repository were measured. Standard library only; scripts/bench.sh runs it with this build's settings.

    bench.py --url http://127.0.0.1:8000 --out FILE.jsonl [--parts lengths,kinds,turns,chats,beside] [--few] [--temperature 0]
             [--lengths 1,8,32,64,128,256] [--program build/bin/v41ram --ram-dir DIR] [--cards 0,1,2,3]

  lengths  one chat: a prompt of 1K to 256K tokens is read cold, then up to 1,024 tokens are written; code, prose and legal text
  kinds    sixty short prompts (24 prose, 18 legal, 12 reasoning, 6 code), up to 1,024 tokens each; reasoning with thinking on
  turns    a chat of 8K, 32K and 128K tokens goes on: follow-ups of about 20, 900 and 4,000 new tokens
  chats    1, 2 and 3 chats at once
  beside   a chat that writes while another chat's long prompt is read
  full     three chats of 523,000 tokens at once, each with three hidden lines that its answer must name; only when --parts asks for it, it takes minutes

One JSON line a cell goes to FILE: numbers, never a text. Every prompt begins with a line that no other prompt has, so nothing of a cold prompt is in the
cache; the server says how many tokens it found there, and a cell that does not fit stops the bench. Texts: this repository's engine source, and two in the
public domain (tools/texts). tools/speed_tables.py makes the tables. --few: a tenth of it, to see that it runs.
"""
from __future__ import annotations

import argparse
import http.client
import itertools
import json
import lzma
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

HERE = Path(__file__).resolve().parent
LONGEST = 1024  # tokens an answer may have
ENOUGH = 200  # fewer than that say nothing about the speed of writing
FULL = 523_000  # tokens of a chat that fills its place of 524,288 but for its answer
LEVELS = ("ram_places", "ram_live", "ram_shared_quarters")  # what v41ram says beside its counts: places on a card, how many of them hold an expert, the cards' share by the kind of turn
ROUNDS = ("spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens")

ASK = {
    "code": "Write one more Python module in the style of the code above: a bounded priority queue with type hints and docstrings, then unit tests for it. Be complete.",
    "prose": "Write the next chapter in the voice of the text above. Make it long, at least a thousand words.",
    "legal": "Explain the sections above one after the other to a trial lawyer, with what each asks of a party. Be thorough, at least a thousand words.",
}
NEXT = [f"{ask} Answer in a few paragraphs." for ask in (  # what most turns of a chat are: some twenty tokens
    "Which of these points matters most, and to whom?", "Say it again for a reader who has never seen a court.", "What would you ask next, and why?")]
LAW = "Below is part of title 28 of the United States Code. {}\n\n"
PROSE = [f"Write {form} {about}." for form, about in zip(itertools.cycle((
    "a long essay for a general reader on", "a detailed short story about", "a long letter to a friend describing", "a magazine article on")), (
    "how the postal service changed trade between distant towns", "a clockmaker who is asked to repair a clock that runs backwards",
    "a first week at sea on a sailing ship in 1870", "why people keep bees", "how the bicycle changed the lives of women in the 1890s",
    "two sisters who inherit a closed cinema", "a harvest in a mountain village", "the history of paper",
    "the building of the great cathedrals", "a night watchman in a museum of maps", "a long walk across a moor in autumn",
    "how salt shaped roads and cities", "what a town loses when its last bookshop closes", "a baker who can no longer taste",
    "a winter spent in a lighthouse", "the return of the wolf to old forests", "the invention of the weather forecast",
    "a ferry pilot on the last day before the bridge opens", "a market square from dawn to dusk", "how glass is made and what it made possible",
    "the first public libraries", "a surveyor who finds a village that is on no map", "the garden of a house that stood empty for years",
    "tea and the ships that carried it"))]
LEGAL = [LAW.format(ask) + f"@{i}" for i, ask in enumerate((
    "Explain what it provides, section by section, for a trial lawyer.", "Draft a memorandum on the deadlines it sets and what follows when one is missed.",
    "List every duty it places on a court, with the section for each.", "Explain to a client in plain words which of these sections could matter in a contract dispute.",
    "Write an outline for a one-hour lecture on these sections.", "Compare the sections with one another: which are rules of power, which of procedure?"))] + [
    f"{form} {about}." for form, about in zip(itertools.cycle(("Explain, for a first-year law student,", "Draft a memorandum on", "Write a short brief that argues both sides of")), (
        "the elements of negligence, with one worked example for each", "personal jurisdiction over an out-of-state seller", "whether an oral promise to leave land in a will can be enforced",
        "the difference between a condition and a covenant", "the attorney-client privilege and its waiver by e-mail", "the admissibility of a business record made after an accident",
        "the parol evidence rule", "the business judgment rule and its limits", "the enforceability of a non-compete clause for a salesperson",
        "the hearsay rule and five of its exceptions", "a landlord's duty to keep common areas safe", "the discovery of a consulting expert's notes"))]
REASONING = [
    "How many five-digit numbers have digits that never decrease from left to right? Prove your count.", "A clock loses four minutes every hour. It is set right at noon on Monday. When does it next show the right time?",
    "Prove that among any ten points in a square of side 3 there are two at a distance of at most the square root of 2.", "Twelve coins look alike; one is lighter or heavier. Find it, and say which, in three weighings.",
    "A train 180 metres long passes a post in 9 seconds and a bridge in 24 seconds. How long is the bridge, and what if the train slows by a tenth on it?",
    "Find all pairs of whole numbers whose product is ten times their sum.", "Five friends sit in a row; Ann is not beside Bob, Carl sits left of Dana, and Eve sits at an end. How many seatings are there?",
    "What is the expected number of rolls of a fair die until every face has appeared? Derive it.", "Show that the sum of the first n odd numbers is a square, in two different ways.",
    "A will gives half to the eldest, a third to the second and a ninth to the youngest of seventeen horses. Explain what is going on.",
    "Is 2 to the power 61 minus 1 divisible by 3, by 7 or by 11? Give the reasoning for each.", "A contract must be accepted within ten days of receipt. It arrives on a Friday that is a holiday. List each way to count the days."]
CODE = [
    "Write a Python class for a bounded priority queue with type hints and docstrings, then unit tests for it with unittest.", "Write a C function that reverses the words of a sentence in place, then a small test program.",
    "Write a SQL schema for a hotel booking system, then eight queries against it.", "Write a Python script that reads a CSV file and prints the mean and the median of every numeric column, with argparse.",
    "Write a JavaScript debounce function with an option for a leading call, then tests for it.", "Write a Rust function that merges overlapping intervals, with documentation and tests."]
KINDS = {"code": (False, CODE), "prose": (False, PROSE), "reasoning": (True, REASONING), "legal": (False, LEGAL)}


def stop(text: str) -> NoReturn:
    sys.exit(f"bench.py: {text}")


@dataclass
class Answer:
    """One request as its reader saw it. Seconds count from the moment it was sent."""
    prompt: int = 0
    cached: int = 0
    marks: list[tuple[float, int]] = field(default_factory=list)  # (second, tokens written by then), one a piece that arrived
    text: str = ""
    began: float = 0.0

    @property
    def written(self) -> int:
        return self.marks[-1][1]

    @property
    def first_s(self) -> float:
        return self.marks[0][0]

    @property
    def rate(self) -> float | None:
        """Tokens after the first piece over the time they took."""
        (a, n), (b, m) = self.marks[0], self.marks[-1]
        return (m - n) / (b - a) if m >= ENOUGH and b > a else None

    @property
    def longest_gap_s(self) -> float:
        return max((b[0] - a[0] for a, b in itertools.pairwise(self.marks)), default=0.0)


class Server:
    def __init__(self, url: str) -> None:
        at = urllib.parse.urlsplit(url)
        self.host, self.port = at.hostname or stop(f"no host in {url}"), at.port or 80
        self.model = self.get("/v1/models")["data"][0]["id"]

    def _ask(self, method: str, path: str, body: dict | None = None) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        line = http.client.HTTPConnection(self.host, self.port, timeout=1800)
        line.request(method, path, None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        got = line.getresponse()
        if got.status != 200:
            stop(f"{path}: the server says {got.status}: {got.read(400).decode(errors='replace')}")
        return line, got

    def get(self, path: str) -> dict:
        line, got = self._ask("GET", path)
        try:
            return json.loads(got.read())
        finally:
            line.close()

    def post(self, path: str, body: dict) -> dict:
        line, got = self._ask("POST", path, {"model": self.model, **body})
        try:
            return json.loads(got.read())
        finally:
            line.close()

    def tokens(self, text: str) -> list[int]:
        return self.post("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]

    def text(self, tokens: list[int]) -> str:
        return self.post("/detokenize", {"tokens": tokens})["prompt"]

    def counters(self) -> dict[str, float]:
        line, got = self._ask("GET", "/metrics")
        found = dict.fromkeys(ROUNDS, 0.0)
        for row in got.read().decode().splitlines():
            name = row.partition("{")[0].removeprefix("vllm:").removesuffix("_total")
            if name in found and not row.startswith("#"):
                found[name] += float(row.rsplit(" ", 1)[1])
        line.close()
        return found

    def chat(self, messages: list[dict], thinking: bool, temperature: float, longest: int, first: threading.Event, past_end: bool = False) -> Answer:
        out = Answer(began=time.perf_counter())
        line, got = self._ask("POST", "/v1/chat/completions", {
            "model": self.model, "messages": messages, "temperature": temperature, "max_tokens": longest, "ignore_eos": past_end, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}, "chat_template_kwargs": {"thinking": thinking}})
        ended = False
        for raw in got:
            if not raw.startswith(b"data: "):
                continue
            now = time.perf_counter() - out.began
            if raw.strip() == b"data: [DONE]":
                ended = True
                break
            piece = json.loads(raw[6:])
            if "error" in piece:
                stop(f"the server broke off an answer: {str(piece['error'])[:300]}")
            use = piece.get("usage") or {}
            out.prompt = use.get("prompt_tokens") or out.prompt
            out.cached = (use.get("prompt_tokens_details") or {}).get("cached_tokens") or out.cached
            if piece["choices"]:
                out.text += piece["choices"][0]["delta"].get("content") or ""
            n = use.get("completion_tokens") or 0
            if n > (out.marks[-1][1] if out.marks else 0):
                out.marks.append((now, n))
                first.set()
        line.close()
        if not ended or not out.marks:
            stop("an answer ended without its end mark or without a token")
        return out


@dataclass(frozen=True)
class Job:
    messages: list[dict]
    thinking: bool = False
    longest: int = LONGEST
    past_end: bool = False  # it writes `longest` tokens even if its text is over before


class Asked(threading.Thread):
    """A request on its way, in a thread of its own."""

    def __init__(self, server: Server, job: Job, temperature: float, gate: threading.Barrier | None = None) -> None:
        super().__init__(daemon=True)
        self.first = threading.Event()  # its first token is there, or it has failed
        self._ask = lambda: server.chat(job.messages, job.thinking, temperature, job.longest, self.first, **({"past_end": True} if job.past_end else {}))
        self._gate, self._answer, self._failed = gate, None, None
        self.start()

    def run(self) -> None:
        try:
            if self._gate:
                self._gate.wait()
            self._answer = self._ask()
        except BaseException as error:  # noqa: BLE001: answer() raises it where it is waited for
            self._failed = error
        finally:
            self.first.set()

    def answer(self) -> Answer:
        self.join()
        if self._failed:
            raise self._failed
        assert self._answer is not None
        return self._answer


class Bench:
    def __init__(self, server: Server, out: Path, temperature: float, program: list[str], few: bool) -> None:
        self.server, self.out, self.temperature, self.program, self.few = server, out, temperature, program, few
        self.stock: dict[str, list[int]] = {}
        self.used: dict[str, int] = {}

    # ---- texts ------------------------------------------------------------------------------------------------------------

    def long_text(self, kind: str, tokens: int) -> str:
        """So many tokens of a kind, each call another stretch of the text."""
        if kind not in self.stock:
            if kind == "code":
                files = sorted((HERE.parent / "engine/src/vllm/v1").rglob("*.py"))
                text = "\n\n".join(f"# {f.relative_to(HERE.parent / 'engine/src')}\n{f.read_text()}" for f in files)[:1_600_000]
            else:
                text = lzma.decompress((HERE / "texts" / {"prose": "moby-dick.txt.xz", "legal": "us-code-title-28.txt.xz"}[kind]).read_bytes()).decode()
            self.stock[kind], self.used[kind] = self.server.tokens(text), 0
        stock, at = self.stock[kind], self.used[kind]
        self.used[kind] = (at + tokens) % len(stock)
        return self.server.text((stock[at:] + stock * (1 + tokens // len(stock)))[:tokens])

    def long_prompt(self, kind: str, tokens: int, ask: str | None = None) -> list[dict]:
        return [{"role": "user", "content": f"Copy {uuid.uuid4().hex[:12]}.\n\n{self.long_text(kind, max(64, tokens - 96))}\n\n{ask or ASK[kind]}"}]

    # ---- one cell -----------------------------------------------------------------------------------------------------------

    def counts(self) -> dict[str, float | list[int]]:
        """The server's own counters of rounds and guesses, and what v41ram has counted, if it was named."""
        ours = json.loads(subprocess.run(self.program, check=True, capture_output=True, text=True).stdout) if self.program else {}
        return self.server.counters() | {f"ram_{k}": v for k, v in ours.items()}

    def run(self, jobs: list[Job]) -> tuple[list[Answer], dict[str, dict[str, float | list[int]]]]:
        """All jobs released together. Also what the counters rose by until the last first token, and from there to the end."""
        gate = threading.Barrier(len(jobs) + 1)
        before = self.counts()
        asked = [Asked(self.server, job, self.temperature, gate) for job in jobs]
        gate.wait()
        for a in asked:
            a.first.wait()
        middle = self.counts()
        done = [a.answer() for a in asked]
        time.sleep(0.5)  # the server's counters follow its answers
        after = self.counts()
        rise = lambda a, b: {k: b[k] - a[k] for k in b if k not in LEVELS}
        return done, {"reading": rise(before, middle), "writing": rise(middle, after), "all": rise(before, after), "now": {k: v for k, v in after.items() if k in LEVELS}}

    def row(self, part: str, answers: list[Answer], counted: dict[str, dict[str, float | list[int]]], **more: object) -> None:
        line = {"part": part, **more, "chats": len(answers), "temperature": self.temperature, "prompt": [a.prompt for a in answers], "cached": [a.cached for a in answers],
                "first_s": [round(a.first_s, 4) for a in answers], "written": [a.written for a in answers],
                "rate": [None if a.rate is None else round(a.rate, 2) for a in answers], "longest_gap_s": [round(a.longest_gap_s, 4) for a in answers],
                "write_s": [round(a.marks[-1][0] - a.marks[0][0], 4) for a in answers], "counted": counted, "utc": datetime.now(UTC).isoformat(timespec="seconds")}
        with self.out.open("a") as f:
            f.write(json.dumps(line) + "\n")
        rates = ", ".join("too short" if a.rate is None else f"{a.rate:.1f}" for a in answers)
        print(f"{part:8} {' '.join(str(v) for v in more.values()):24} first token {max(a.first_s for a in answers):7.2f} s   writing {rates} tok/s", flush=True)

    def cold(self, answers: list[Answer]) -> None:
        if any(a.cached > 64 for a in answers):
            stop(f"a cold prompt was partly in the cache ({[a.cached for a in answers]} tokens): this cell does not say how fast a prompt is read")

    # ---- the parts ----------------------------------------------------------------------------------------------------------

    def lengths(self, sizes: list[int]) -> None:
        for kind in ("code", "prose", "legal"):
            for n in sizes[:2] if self.few else sizes:
                answers, counted = self.run([Job(self.long_prompt(kind, n))])
                self.cold(answers)
                self.row("lengths", answers, counted, kind=kind, context=n)

    def kinds(self) -> None:
        for kind, (thinking, prompts) in KINDS.items():
            for i, text in enumerate(prompts[:2] if self.few else prompts):
                if text.endswith(f"@{i}"):
                    text = text.removesuffix(f"@{i}") + self.long_text("legal", 4000)
                answers, counted = self.run([Job([{"role": "user", "content": text}], thinking)])
                self.row("kinds", answers, counted, kind=kind, number=i)

    def turns(self, sizes: list[int]) -> None:
        for n in sizes[:1] if self.few else sizes:
            chat = self.long_prompt("legal", n, "Say in one sentence what this is.")
            answers, counted = self.run([Job(chat, longest=64)])
            self.cold(answers)
            self.row("opening", answers, counted, context=n)
            for i, new in enumerate((20, 900, 4000) * (1 if self.few else len(NEXT))):
                before = answers[0].prompt
                ask = NEXT[i // 3] if new == 20 else self.long_text("prose", new - 32) + "\n\nWhat has this passage to do with what we read before? Answer in a few paragraphs."
                chat += [{"role": "assistant", "content": answers[0].text},
                         {"role": "user", "content": ask}]
                answers, counted = self.run([Job(chat, longest=384)])
                if answers[0].cached < 0.98 * before - 64:
                    stop(f"the server did not go on with the chat: {answers[0].cached} of {before} tokens came from the cache")
                self.row("turns", answers, counted, context=n, new=new)

    def chats(self, sizes: list[int]) -> None:
        for kind in ("code", "prose"):
            for n in sizes[:1] if self.few else sizes:
                for together in (1, 2, 3):
                    answers, counted = self.run([Job(self.long_prompt(kind, n)) for _ in range(together)])
                    self.cold(answers)
                    self.row("chats", answers, counted, kind=kind, context=n)

    def full(self) -> None:
        """Three chats that fill their places, sent together. Each hides three lines in its text and is asked for them: a chat that lost a part of its prompt cannot name them."""
        jobs, hidden, quarter = [], [], ((8192 if self.few else FULL) - 200) // 4
        for kind in ("code", "prose", "legal"):
            words = [uuid.uuid4().hex[:8] for _ in range(3)]
            notes = [f"Note: the word of drawer {i} is {word}." for i, word in enumerate(words, 1)]
            parts = [part for note in notes for part in (self.long_text(kind, quarter), note)] + [self.long_text(kind, quarter)]
            ask = "Three notes in this text each give the word of a drawer. Write the words of drawers 1, 2 and 3, one a line, and nothing else."
            jobs.append(Job([{"role": "user", "content": "\n\n".join([f"Copy {uuid.uuid4().hex[:12]}.", *parts, ask])}], longest=96))
            hidden.append(words)
        answers, counted = self.run(jobs)
        self.cold(answers)
        found = [sum(word in a.text for word in words) for a, words in zip(answers, hidden, strict=True)]
        self.row("full", answers, counted, found=found)
        if found != [3, 3, 3]:
            stop(f"of the three lines hidden in each chat the answers name {found}")

    def beside(self, size: int) -> None:
        """A chat in the middle of an answer; then another chat's long prompt arrives. How fast it is read, what the writer does meanwhile."""
        size = 8192 if self.few else size
        writing = Asked(self.server, Job([{"role": "user", "content": PROSE[0] + " Write at least six thousand words."}], longest=6000, past_end=True), self.temperature)
        writing.first.wait()
        time.sleep(4)
        reader = Asked(self.server, Job(self.long_prompt("code", size), longest=16), self.temperature).answer()
        writer = writing.answer()
        self.cold([reader])
        begin, end = reader.began, reader.began + reader.first_s

        def part(low: float, high: float) -> tuple[float, float]:
            """Rate and longest pause of the writer between two moments."""
            inside = [(t + writer.began, n) for t, n in writer.marks if low <= t + writer.began <= high]
            if len(inside) < 2:
                stop("the writer had ended before the long prompt was read; nothing can be said")
            return (inside[-1][1] - inside[0][1]) / (inside[-1][0] - inside[0][0]), max(b[0] - a[0] for a, b in itertools.pairwise(inside))

        (alone, _), (during, pause) = part(0, begin), part(begin, end)
        line = {"part": "beside", "context": size, "writers": 1, "prompt": reader.prompt, "read_s": round(reader.first_s, 3), "rate_before": [round(alone, 2)],
                "rate_during": [round(during, 2)], "longest_gap_s": [round(pause, 3)], "utc": datetime.now(UTC).isoformat(timespec="seconds")}
        with self.out.open("a") as f:
            f.write(json.dumps(line) + "\n")
        print(f"beside   one chat writing: read in {reader.first_s:.1f} s, the writer {alone:.1f} -> {during:.1f} tok/s, longest pause {pause:.2f} s", flush=True)


def machine(cards: str, server: Server) -> dict:
    """What it was measured on: no names, no serial numbers."""
    info = {k: v for k, _, v in (row.partition(":") for row in Path("/proc/meminfo").read_text().splitlines())}
    model = next(row.partition(": ")[2] for row in Path("/proc/cpuinfo").read_text().splitlines() if row.startswith("model name"))
    cores = len({p.read_text() for p in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/topology/thread_siblings_list")})
    out = {"part": "machine", "utc": datetime.now(UTC).isoformat(timespec="seconds"), "engine": server.get("/version")["version"], "processor": model, "cores": cores,
           "ram_gib": int(info["MemTotal"].split()[0]) >> 20, "ram_shared_gib": int(info["Shmem"].split()[0]) >> 20, "ram_available_gib": int(info["MemAvailable"].split()[0]) >> 20}
    if cards:
        said = subprocess.run(["nvidia-smi", "-i", cards, "--query-gpu=name,driver_version,power.limit,clocks.max.memory,clocks.mem,memory.used", "--format=csv,noheader,nounits"],
                              check=True, capture_output=True, text=True).stdout
        rows = [row.split(", ") for row in said.splitlines()]
        out |= {"cards": [r[0] for r in rows], "driver": rows[0][1], "power_limit_w": [float(r[2]) for r in rows], "memory_clock_mhz": [int(r[4]) for r in rows], "card_used_mib": [int(r[5]) for r in rows]}
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", default="lengths,kinds,turns,chats,beside")
    p.add_argument("--lengths", default="1,8,32,64,128,256", help="in 1,024 tokens")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--program", help="the program v41ram, whose counters say how many experts a round did not find on the cards")
    p.add_argument("--ram-dir")
    p.add_argument("--cards", default="", help="as nvidia-smi numbers them; for the line that says what was measured")
    p.add_argument("--few", action="store_true")
    a = p.parse_args()
    parts, sizes = a.parts.split(","), [1024 * int(n) for n in a.lengths.split(",")]
    if unknown := set(parts) - {"lengths", "kinds", "turns", "chats", "beside", "full"}:
        stop(f"no such part: {', '.join(sorted(unknown))}")
    if bool(a.program) != bool(a.ram_dir):
        stop("--program and --ram-dir belong together")
    server = Server(a.url)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("a") as f:
        f.write(json.dumps(machine(a.cards, server) | {"temperature": a.temperature, "few": a.few}) + "\n")
    bench = Bench(server, a.out, a.temperature, [a.program, "counts", "--dir", a.ram_dir] if a.program else [], a.few)
    bench.run([Job([{"role": "user", "content": "Count from one to two hundred in words."}])])  # not written down: it wakes the processor's threads
    for part in parts:
        match part:
            case "lengths":
                bench.lengths(sizes)
            case "kinds":
                bench.kinds()
            case "turns":
                bench.turns([n for n in (8192, 32768, 131072) if n <= max(sizes)])
            case "chats":
                bench.chats([n for n in (8192, 32768, 131072) if n <= max(sizes)])
            case "beside":
                bench.beside(131072)
            case "full":
                bench.full()
    print(f"written to {a.out}. Tables: tools/speed_tables.py {a.out}")


if __name__ == "__main__":
    main()
