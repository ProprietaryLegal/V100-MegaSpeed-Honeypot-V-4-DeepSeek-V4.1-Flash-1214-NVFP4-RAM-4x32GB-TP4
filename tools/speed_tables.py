#!/usr/bin/env python3
"""speed_tables.py BENCH.jsonl [MORE.jsonl ...] [--sampled WARM.jsonl ...] [--quality QUALITY.json] [--provisional] [--svg-dir DIR] [--no-repo]

Write the figures of this repository from what tools/bench.py measured (standard library only; nothing is typed here):
  README.md                            the block between <!-- speed:begin --> and <!-- speed:end -->
  docs/speed.md                        every table, and how to repeat them
  docs/img/speed-{light,dark}.svg
Several files are one bench in parts; a cell that two of them have counts from the later file, a kind's prompts all count.
--sampled: the same bench with scripts/bench.sh --temperature 1; its speeds stand beside the others.
--quality: {"text": "one sentence", "rows": [["Kind", kl, same_first_choice_in_percent], ...]} fills the block between <!-- quality:begin --> and <!-- quality:end -->.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KINDS = ("code", "prose", "legal")  # of long prompts, in the order of their colours
SHORT = ("code", "prose", "reasoning", "legal")
EXPERTS, LAYERS = 15360, 40
FONT = "system-ui,-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
THEMES = {"light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6", "series": ("#257de0", "#f47230", "#00b894")},
          "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#333333", "series": ("#338ced", "#e76624", "#00a888")}}
Row = dict[str, object]


def inconclusive(text: str) -> None:
    sys.exit(f"speed_tables.py: INCONCLUSIVE: {text}")


# ---- the file --------------------------------------------------------------------------------------------------------------


class Bench:
    def __init__(self, files: Sequence[Path]) -> None:
        self.machine: Row = {}
        self.cells: dict[tuple, Row] = {}
        self.turns: list[Row] = []
        for path in files:
            for line in path.read_text().splitlines():
                r = json.loads(line)
                match r["part"]:
                    case "machine":
                        if self.machine and any(self.machine.get(k) != r.get(k) for k in ("engine", "processor", "cards", "temperature")):
                            inconclusive(f"{path} was measured on another machine, engine or temperature than the file before it")
                        self.machine = self.machine | r
                    case "lengths":
                        self.cells["lengths", r["kind"], r["context"]] = r
                    case "chats":
                        self.cells["chats", r["kind"], r["context"], r["chats"]] = r
                    case "kinds":
                        self.cells["kinds", r["kind"], r["number"]] = r
                    case "beside":
                        self.cells["beside", r["writers"]] = r
                    case "turns":
                        self.turns.append(r)
                    case "full":
                        self.cells["full", r["chats"]] = r
                    case "opening":
                        pass
                    case other:
                        inconclusive(f"{path}: unknown part {other}")
        if not self.machine:
            inconclusive("no line says which machine was measured")

    def of(self, part: str) -> list[Row]:
        return [r for k, r in self.cells.items() if k[0] == part]


def writing(rows: Sequence[Row]) -> tuple[float, float] | None:
    """Tokens a round and milliseconds a round over cells of one chat: all tokens over all rounds, all time over all rounds."""
    rounds = sum(r["counted"]["all"]["spec_decode_num_drafts"] for r in rows)
    if not rounds:
        return None
    return sum(r["written"][0] - 1 for r in rows) / rounds, 1000 * sum(r["write_s"][0] for r in rows) / rounds


def missing(rows: Sequence[Row]) -> str:
    """Experts a round that were not on the cards and that the processor computed, while the answers were written; "88 of 870" when the keeper has
    counted how many different ones the rounds asked for."""
    counted = [r["counted"]["writing"] for r in rows]
    rounds = sum(c["spec_decode_num_drafts"] for c in counted)
    if not rounds or any("ram_experts" not in c for c in counted):
        return "-"
    said, seen = f0(sum(c["ram_experts"] for c in counted) / rounds), sum(c.get("ram_card_layers", 0) for c in counted) / LAYERS
    return f"{said} of {f0(sum(c['ram_card_experts'] for c in counted) / seen)}" if seen else said


# ---- tables ------------------------------------------------------------------------------------------------------------------

K = lambda n: f"{n // 1024}K"
f0 = lambda v: f"{v:,.0f}"
f1 = lambda v: f"{v:,.1f}"
f2 = lambda v: f"{v:,.2f}"


def say(value: float | None, form: Callable[[float], str] = f1) -> str:
    return "-" if value is None else form(value)


def span(values: Sequence[float], form: Callable[[float], str] = f1) -> str:
    low, high = form(min(values)), form(max(values))
    return low if low == high else f"{low} to {high}"


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    return "\n".join(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)] + ["| " + " | ".join(r) + " |" for r in rows])


def rates(rows: Sequence[Row]) -> list[float]:
    return [v for r in rows for v in r["rate"] if v is not None]


def conditions(b: Bench) -> str:
    m = b.machine
    cards = f"{len(m['cards'])} x {m['cards'][0]} at {span(m['power_limit_w'], f0)} W, memory clock {span(m['memory_clock_mhz'], str)} MHz, driver {m['driver']}; " if "cards" in m else ""
    places = [r["counted"]["now"]["ram_places"] for r in b.cells.values() if "ram_places" in r.get("counted", {}).get("now", {})]
    share = [100 * n / EXPERTS for n in places]
    on = f"; {span(places, f0)} of the {f0(EXPERTS)} experts on the cards ({span(share, f0)} %), fewer the longer the chats" if places else ""
    return (f"{cards}{m['processor']}, {m['cores']} cores, {m['ram_gib']} GiB of memory{on}; temperature {m['temperature']:g}, thinking off but for reasoning, up to 1,024 tokens written, "
            f"prompts read cold, one run a cell, {m['utc'][:10]}")


def by_kind(b: Bench, warm: Bench | None = None) -> str:
    """warm: the same prompts at temperature 1, one column of them."""
    out = []
    for kind in SHORT:
        rows = [r for r in b.of("kinds") if r["kind"] == kind]
        if got := rates(rows):
            pace = writing([r for r in rows if r["rate"][0] is not None])
            other = [] if warm is None else [say(statistics.median(w) if (w := rates([r for r in warm.of("kinds") if r["kind"] == kind])) else None)]
            out.append([kind.capitalize(), str(len(got)), f1(statistics.median(got)), span(got), *other, *(("-", "-") if pace is None else (f2(pace[0]), f1(pace[1]))), missing(rows)])
    beside_it = [] if warm is None else [f"at temperature {warm.machine['temperature']:g}"]
    return table(["Text", "Prompts", "Writing, tok/s (median)", "lowest to highest", *beside_it, "Tokens a round", "One round, ms", "Experts a round not on the cards"], out)


def by_length(b: Bench) -> str:
    out = []
    for n in sorted({r["context"] for r in b.of("lengths")}):
        got = [b.cells.get(("lengths", k, n)) for k in KINDS]
        have = [r for r in got if r]
        read = [r["prompt"][0] / r["first_s"][0] for r in have]
        out.append([K(n), f0(statistics.mean(read)), span([r["first_s"][0] for r in have], f1 if n >= 8192 else f2) + " s", *(say(r["rate"][0]) if r else "-" for r in got)])
    return table(["Prompt", "Reading, tok/s", "First token after", *(f"Writing {k}, tok/s" for k in KINDS)], out)


def follow_ups(b: Bench) -> str:
    sizes = sorted({r["new"] for r in b.turns})
    out = []
    for n in sorted({r["context"] for r in b.turns}):
        cell = [[r for r in b.turns if (r["context"], r["new"]) == (n, s)] for s in sizes]
        got = rates([r for rows in cell for r in rows])
        out.append([K(n), *(f2(statistics.median(r["first_s"][0] for r in rows)) + " s" if rows else "-" for rows in cell), f1(statistics.median(got)) if got else "-"])
    return table(["Chat so far", *(f"First token after a turn of {f0(s)} tokens" for s in sizes), "Writing, tok/s"], out)


def passed(r: Row) -> float:
    """What the chats of a cell wrote, all of them, over the time from the first answer's first words to the last one's end. The prompts that are read
    in that time are in it; the sum of the chats' own speeds would count minutes twice in which one writes and another waits."""
    ends = [first + took for first, took in zip(r["first_s"], r["write_s"], strict=True)]
    return sum(n - 1 for n in r["written"]) / (max(ends) - min(r["first_s"]))


def together(b: Bench, context: int) -> str:
    kinds = [k for k in KINDS if any(r["kind"] == k for r in b.of("chats"))]
    out = []
    for c in sorted({r["chats"] for r in b.of("chats") if r["context"] == context}):
        cells = [b.cells.get(("chats", k, context, c)) for k in kinds]
        row = [str(c)]
        for r in cells:
            whole = r is not None and None not in r["rate"]
            row += [span(r["rate"]), f0(passed(r))] if whole else ["-", "-"]
        out.append([*row, span([t for r in cells if r for t in r["first_s"]]) + " s", f1(max(t for r in cells if r for t in r["longest_gap_s"])) + " s"])
    return table(["Chats", *(w for k in kinds for w in (f"{k.capitalize()}: each, tok/s", "all")), "First tokens after", "Longest pause in an answer"], out)


def beside(b: Bench) -> str:
    alone = [r["first_s"][0] for r in b.of("lengths") if r["context"] == b.of("beside")[0]["context"] and r["kind"] == "code"]
    return table(["Read in", "alone", "The other chat writes before, tok/s", "during the read", "Longest pause in it"],
                 [[f1(r["read_s"]) + " s", (f1(alone[0]) + " s") if alone else "-", span(r["rate_before"]), span(r["rate_during"]), f1(max(r["longest_gap_s"])) + " s"] for r in b.of("beside")])


def full(b: Bench) -> str:
    """Chats that fill their places: the prompts over the time until the last of them was read."""
    return table(["Chats at once", "Tokens each", "All read after", "Reading in sum, tok/s", "Hidden lines named, in each"],
                 [[str(r["chats"]), f0(statistics.mean(r["prompt"])), f1(max(r["first_s"])) + " s", f0(sum(r["prompt"]) / max(r["first_s"])), f"{span(r['found'], str)} of 3"] for r in b.of("full")])


def memory(b: Bench) -> str:
    m = b.machine
    out = [["Host memory", f"{m['ram_gib']} GiB"], ["of it shared (the experts are in it)", f"{m['ram_shared_gib']} GiB"]]
    if "card_used_mib" in m:
        out.insert(0, ["Each card, of 32,768 MiB", span(m["card_used_mib"], f0) + " MiB"])
    return table(["Memory while the server runs", ""], out)


SHARED = ("They share the speed of one. *All* is every token of the answers over the time from the first answer's first words to the last one's end; the prompts that are read in that time "
          "slow it down. The chats write in turns of up to 400 rounds (`RAM_BURST` in config/engine.env), so an answer can pause for seconds")


def readme(b: Bench, warm: Bench | None = None) -> str:
    parts = [f"Conditions: {conditions(b)}."]
    if b.of("kinds"):
        parts += ["**Writing, by kind of text** (short prompts; a round is one pass through the model, which keeps one token and as many of the drafter's five guesses as hold):", by_kind(b, warm)]
    if b.of("lengths"):
        parts += ["**By length of the prompt**, one chat:", by_length(b)]
    if b.turns:
        parts += ["**A chat that goes on** (thinking off): the server reads what is new and the chat's last 17 to 37 tokens again. With thinking on, and no tools in use, it reads its last answer again too.", follow_ups(b)]
    if sizes := {r["context"] for r in b.of("chats")}:
        n = 32768 if 32768 in sizes else max(sizes)
        parts += [f"**Chats at once**, {K(n)} tokens each, sent in the same moment. {SHARED}:", together(b, n)]
    if b.of("full"):
        parts += ["**Full chats**, sent in the same moment; each has three lines hidden in its text and is asked for them:", full(b)]
    return "\n\n".join(parts)


def page(b: Bench, warm: Bench | None = None) -> str:
    parts = ["# Speed, every table", "Written by `tools/speed_tables.py` from the file that `scripts/bench.sh` makes; do not edit it by hand. To measure your own machine: "
             "`scripts/bench.sh`, then `tools/speed_tables.py state/bench/<file>.jsonl`.", f"Conditions: {conditions(b)}.",
             "*Writing* is a request's own tokens after the first piece over the time they took. *Reading* is the prompt over the time to the first token. A *round* is one pass through the model."]
    if b.of("kinds"):
        parts += ["## Writing, by kind of text", by_kind(b, warm)]
    if b.of("lengths"):
        parts += ["## By length of the prompt, one chat", by_length(b)]
        rows = []
        for n in sorted({r["context"] for r in b.of("lengths")}):
            cells = [r for k in KINDS if (r := b.cells.get(("lengths", k, n)))]
            pace = writing(cells)
            rows.append([K(n), say(pace and pace[1]), say(pace and pace[0], f2), missing(cells)])
        parts += [table(["Prompt", "One round of writing, ms", "Tokens a round", "Experts a round not on the cards"], rows)]
    if b.turns:
        parts += ["## A chat that goes on", follow_ups(b), "Thinking off; median of three turns each."]
    for i, n in enumerate(sorted({r["context"] for r in b.of("chats")})):
        parts += [f"## Chats at once, {K(n)} tokens each", *([] if i else [f"Sent in the same moment. {SHARED}."]), together(b, n)]
    if b.of("beside"):
        size = K(b.of("beside")[0]["context"])
        parts += [f"## One chat writes while another's prompt of {size} tokens is read", beside(b)]
    if b.of("full"):
        parts += ["## Full chats, sent in the same moment", full(b), "Each chat has three lines hidden in its text and is asked for them."]
    if warm:
        parts += [f"## At temperature {warm.machine['temperature']:g}", "The same prompts, their answers sampled. The time to read a prompt does not depend on the temperature."]
        parts += [t for part, t in (("kinds", by_kind(warm)), ("lengths", by_length(warm))) if warm.of(part)]
    return "\n\n".join([*parts, "## Memory", memory(b)]) + "\n"


# ---- pictures ------------------------------------------------------------------------------------------------------------------


def text(x: float, y: float, words: str, size: float, fill: str, anchor: str = "start", weight: int = 400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">'
            + words.replace("&", "&amp;").replace("<", "&lt;") + "</text>")


def ticks(high: float) -> list[float]:
    step = next(s for s in (0.5, 1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000) if high / s <= 5)
    return [i * step for i in range(int(high / step) + 1)]


class Picture:
    def __init__(self, theme: dict, title: str, under: str, foot: str, provisional: bool, height: int = 380) -> None:
        self.th, self.height, self.foot = theme, height, foot
        self.out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="880" height="{height}" viewBox="0 0 880 {height}" role="img" aria-label="{title}">',
                    f'<rect width="880" height="{height}" fill="{theme["surface"]}"/>', text(24, 34, title, 18, theme["ink"], weight=600), text(24, 56, under, 13, theme["ink2"])]
        if provisional:
            self.out.append(text(856, 34, "PROVISIONAL", 16, theme["ink"], "end", 700))

    def legend(self, names: Sequence[str]) -> None:
        x = 24.0
        for name, colour in zip(names, self.th["series"], strict=False):
            self.out += [f'<rect x="{x:.1f}" y="73" width="12" height="12" rx="2" fill="{colour}"/>', text(x + 18, 83, name.capitalize(), 12, self.th["ink2"])]
            x += 38 + 7 * len(name)

    def axis(self, x: float, w: float, top: float, bottom: float, title: str, high: float, under: str) -> Callable[[float], float]:
        y = lambda v: bottom - (bottom - top) * v / high
        self.out.append(text(x, top - 16, title, 13, self.th["ink"], weight=600))
        for v in ticks(high):
            self.out += [f'<line x1="{x}" x2="{x + w}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{self.th["grid"]}"/>', text(x - 6, y(v) + 4, f"{v:,g}", 11, self.th["ink2"], "end")]
        self.out.append(text(x + w / 2, bottom + 38, under, 11, self.th["ink2"], "middle"))
        return y

    def bars(self, x: float, w: float, top: float, bottom: float, title: str, labels: Sequence[str], series: Sequence[Sequence[float]], under: str, high: float) -> None:
        y = self.axis(x, w, top, bottom, title, high * 1.14, under)
        band = w / len(labels)
        thick = min(24.0, (band - 12) / len(series) - 2)
        for i, name in enumerate(labels):
            middle = x + band * (i + 0.5)
            self.out.append(text(middle, bottom + 18, name, 11, self.th["ink2"], "middle"))
            left = middle - (thick * len(series) + 2 * (len(series) - 1)) / 2
            for j, values in enumerate(series):
                at, tall = left + j * (thick + 2), bottom - y(values[i])
                r = min(4.0, tall)
                self.out.append(f'<path fill="{self.th["series"][j]}" d="M{at:.1f},{bottom} v{-(tall - r):.1f} q0,{-r} {r},{-r} h{thick - 2 * r:.1f} q{r},0 {r},{r} v{tall - r:.1f} z"/>')
                self.out.append(text(at + thick / 2, y(values[i]) - 6, f0(values[i]), 11, self.th["ink"], "middle", 600).replace("<text ", f'<text stroke="{self.th["surface"]}" stroke-width="4" paint-order="stroke" ', 1))

    def lines(self, x: float, w: float, top: float, bottom: float, title: str, labels: Sequence[str], series: Sequence[Sequence[float | None]], colours: Sequence[str], under: str) -> None:
        y = self.axis(x, w, top, bottom, title, max(v for s in series for v in s if v is not None) * 1.14, under)
        at = lambda i: x + w * i / max(1, len(labels) - 1)
        self.out += [text(at(i), bottom + 18, name, 11, self.th["ink2"], "middle") for i, name in enumerate(labels)]
        for values, colour in zip(series, colours, strict=True):
            points = [(at(i), y(v)) for i, v in enumerate(values) if v is not None]
            self.out.append(f'<polyline fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="' + " ".join(f"{a:.1f},{b:.1f}" for a, b in points) + '"/>')
            self.out += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4" fill="{colour}" stroke="{self.th["surface"]}" stroke-width="2"/>' for a, b in points]

    def svg(self) -> str:
        return "\n".join([*self.out, text(24, self.height - 12, self.foot, 10, self.th["ink2"]), "</svg>"]) + "\n"


def pictures(b: Bench, provisional: bool) -> dict[str, str]:
    m, out = b.machine, {}
    foot = f"Measured {m['utc'][:10]} with scripts/bench.sh; all conditions beside the tables"
    sizes = sorted({r["context"] for r in b.of("lengths")})
    short = [k for k in SHORT if rates([r for r in b.of("kinds") if r["kind"] == k])]
    for name, th in THEMES.items():
        if sizes and short:
            p = Picture(th, "DeepSeek-V4.1-Flash-1214 on four V100 cards, one chat", "Tokens per second", foot, provisional)
            p.legend(KINDS)
            single = Picture(th, "", "", "", False)
            single.out.clear()
            medians = [statistics.median(rates([r for r in b.of("kinds") if r["kind"] == k])) for k in short]
            single.bars(56, 200, 128, 308, "Writing, by kind of text", [k.capitalize() for k in short], [medians], "short prompts, median", max(medians))
            for j, k in enumerate(short):  # a kind has one colour in the whole picture; reasoning has no line, so it is grey
                single.out = _recolour(single.out, j, th["series"][KINDS.index(k)] if k in KINDS else th["ink2"])
            p.out += single.out
            p.lines(330, 220, 128, 308, "Writing, by length of the prompt", [K(n) for n in sizes],
                    [[r["rate"][0] if (r := b.cells.get(("lengths", k, n))) else None for n in sizes] for k in KINDS], th["series"], "prompt, tokens")
            read = [statistics.mean(r["prompt"][0] / r["first_s"][0] for k in KINDS if (r := b.cells.get(("lengths", k, n)))) for n in sizes]
            p.lines(630, 220, 128, 308, "Reading, by length of the prompt", [K(n) for n in sizes], [read], [th["ink2"]], "prompt, tokens; mean of the three kinds")
            out[f"speed-{name}.svg"] = p.svg()
    return out


def _recolour(lines: list[str], which: int, colour: str) -> list[str]:
    seen, out = -1, []
    for line in lines:
        if line.startswith("<path "):
            seen += 1
            if seen == which:
                line = re.sub(r'fill="#[0-9a-f]+"', f'fill="{colour}"', line, count=1)
        out.append(line)
    return out


# ---- writing it down ---------------------------------------------------------------------------------------------------------


def replace(path: Path, name: str, body: str) -> None:
    words = path.read_text()
    begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
    if words.count(begin) != 1 or words.count(end) != 1:
        inconclusive(f"{path} must hold exactly one block {begin} ... {end}")
    path.write_text(words[: words.index(begin) + len(begin)] + f"\n{body}\n" + words[words.index(end):])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bench", nargs="+", type=Path)
    p.add_argument("--sampled", nargs="+", type=Path, help="the same bench at another temperature")
    p.add_argument("--quality", type=Path)
    p.add_argument("--provisional", action="store_true", help="stamp tables and pictures PROVISIONAL")
    p.add_argument("--svg-dir", type=Path, help="write the pictures there too")
    p.add_argument("--no-repo", action="store_true", help="print the README's block and write nothing here")
    a = p.parse_args()
    b, warm = Bench(a.bench), Bench(a.sampled) if a.sampled else None
    head = "**PROVISIONAL.** " if a.provisional else ""
    made = pictures(b, a.provisional)
    if a.no_repo:
        print(head + readme(b, warm))
    else:
        replace(ROOT / "README.md", "speed", head + readme(b, warm))
        (ROOT / "docs/speed.md").write_text(page(b, warm).replace("\n\nConditions: ", f"\n\n{head}Conditions: ", 1))
        (ROOT / "docs/img").mkdir(parents=True, exist_ok=True)
        for name, svg in made.items():
            (ROOT / "docs/img" / name).write_text(svg)
        if a.quality:
            q = json.loads(a.quality.read_text())
            replace(ROOT / "README.md", "quality", q["text"] + "\n\n" + table(["Text", "KL", "Same first choice"], [[r[0], f"{r[1]:.4f}", f"{r[2]:.1f} %"] for r in q["rows"]]))
        print(f"README.md, docs/speed.md and {len(made)} pictures from {len(b.cells) + len(b.turns)} cells")
    if a.svg_dir:
        a.svg_dir.mkdir(parents=True, exist_ok=True)
        for name, svg in made.items():
            (a.svg_dir / name).write_text(svg)


if __name__ == "__main__":
    main()
