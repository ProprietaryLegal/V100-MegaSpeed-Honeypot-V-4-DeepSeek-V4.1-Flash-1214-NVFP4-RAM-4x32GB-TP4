# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_RAM_PLACES=<P>: one stage of four cards; every routed expert lies in the host's RAM, P of them on the cards too.

A place holds one card's quarter of one expert, 4,538,368 bytes, on each of the four cards. The other switches:
VLLM_V41_RAM_MISS   what a layer does about an expert it does not hold: "fetch" brings it over PCIe while the layer waits
                    (fetch.py), "ask" has the processor compute it (ask.py).
VLLM_V41_RAM_KEEPER 1: the experts on the cards follow the chat (mover.py; the program needs --keeper); "ask" only. Off, a set stays as the
                    last prompt left it.
VLLM_V41_RAM_PAUSE  N: the keeper's records come in pieces of N KiB, none of which begins while a round's layer waits for the program (mover.py).
VLLM_V41_RAM_PIECES N or N,US: so many of these pieces are under way at once (2), and in the first US microseconds of an ask one may still begin (0).
VLLM_V41_RAM_FORGET X: what an expert's use still counts a row later, for the keeper (tools/four/launch.py tells the program) and for prompts alike; between
                    0.9 and 1, needs KEEPER=1. Not said: 0.998 and 0.997. ESTIMATE on public texts, a table of uses for every chat: 0.996 misses 2.6 %
                    more than 0.998 for more copies.
VLLM_V41_RAM_HURRY  ROWS or ROWS,PLACES: a move that is likely to be used once more than what it drives out within so many rows does not stand still for
                    PAUSE, and while there are such moves up to PLACES (96) are empty, not 24. The program's alone (tools/four/launch.py); needs KEEPER=1.
VLLM_V41_RAM_CHATS  1: and it knows the chats apart (chats.py); with the keeper only, and only with VLLM_V41_RAM_BURST, so many rounds of a chat in one
                    go. MEASURED on public texts, three chats, 26 % of the experts on the cards: 5 % fewer misses at 400 rounds in one go, 22 % more when
                    the chats take turns round by round, for then the experts come and go with every round.
VLLM_V41_RAM_TURNS  1: the processor also computes a prompt's experts with few rows, while those with many come over PCIe (turn_side.py; the
                    program needs /turns=1 behind its --lane); "ask" only.
VLLM_V41_RAM_TURNS_AHEAD 1: between two layers PCIe brings the experts of the next one that the text before used most; needs _TURNS=1.
VLLM_V41_RAM_SWEEP  K, 2 to 8: a lone read takes up to K prompt chunks a step, layer by layer, and a missing expert crosses PCIe once for all of
                    them (sweep.py; models/deepseek_v41/sweep.py cuts the steps). Needs KEEPER=1; "ask" only.
VLLM_V41_RAM_GUESS  1: in a round's every layer the cards tell the program which experts the next layer will probably ask; it reads them ahead.
VLLM_V41_RAM_SHARE  K, or K,N,S: of every expert that a round asks the cards compute the first K of 18 parts themselves, over PCIe, the program
                    the rest. The first N names of a guess, 0 to 2, that pass by S or more it computes whole. K = learn: as many of each expert as
                    the program says, which learns by the number of missing experts who waits for whom. Both "ask" only (round.py).
VLLM_V41_RAM_DIR    the folder of the files `store` and `box` (csrc/v41ram/mailbox.h).
VLLM_V41_RAM_PACKS  the packed576 pack, read in the store's place; "fetch" only.
VLLM_V41_RAM_LIBS   the folder of the kernels' libraries; "fetch" only.
VLLM_V41_RAM_TRACE  a folder: for a search only, how the first card's memory came to be what it is (trace.py).
"fetch" cuts a round's graph at every expert layer (segments.py), and nothing may run across a cut on a stream of its own: it wants the shared
experts on the round's stream, VLLM_DISABLE_SHARED_EXPERTS_STREAM=1.
What a card has beyond its P places holds experts too, "ask" only (stock.py):
VLLM_V41_RAM_SPARE_MIB    at the end of the start the pool takes all the memory below VLLM_V41_CARD_LIMIT_MIB but so many MiB; needs CHAT_PAGES=1.
VLLM_V41_RAM_CHAT_PAGES   1: so do the pages that the chats do not need at the moment.
VLLM_V41_RAM_PROMPT_ROOM  1: a prompt's tensors lie in the pool's last places while it is read.
VLLM_V41_RAM_MORE_MIB     so many MiB beside what the first prompts of PROMPT_ROOM took, 136 if it is not said; fewer than none for a test of what
                          a prompt does that needs more than its room.
VLLM_V41_RAM_HOLES        1: and so do the pages between the weights on which no tensor lies (holes.py).
VLLM_V41_RAM_EMBED        1: the embedding table lies in host memory, and the cards read its rows there (host_embed.py).
VLLM_V41_RAM_QUARTERS     1: of wq_a and wkv a card holds the quarter that a round reads (deepseek_v41/quarter_qkv.py).
VLLM_V41_RAM_KNOWN        N: the last N rows of a prompt, or fewer, are read six at a time by a round's recorded graph (deepseek_v41/known_rows.py).
VLLM_V41_RAM_ROUND_GRAPHS 1: a chat's place has one recorded graph, for a whole round; the seldom steps of fewer rows run without one
                          (v1/worker/gpu/v41_multi_seq.py).
VLLM_V41_RAM_AUDIT        a file, for tests: whenever somebody writes a new word into it, every worker compares each expert that its card's table names with
                          the record in RAM, byte for byte (audit.py).
VLLM_V41_RAM_BARE         a file, for tests: while it is there, a prompt begins with no expert on the cards. Then nothing that came before decides in what
                          order a row's parts are added, and two readings of a text must be the same to the bit.
VLLM_V41_RAM_NAME_TENSORS 1: for a search only: torch notes who makes every tensor, so that the refusal of a prompt's tensor that lives on names it
                          (lent.py), and so does the list of half-empty segments at the end of the start (account.py).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import NamedTuple

from vllm.models.deepseek_v41 import sweep

from .layout import EXPERTS, LAYERS, LEARNED, PARTS, RECORD

PREFIX = "VLLM_V41_RAM_"
MORE_MIB = 136  # 40 for other streams than the model's (lent.SIDE), 64 for a block of scores of an index search in a long text, 32 for gaps
FEWEST_IN_ONE_GO = 200  # rounds, for CHATS: the cards need some fifty to change over


class Miss(Enum):
    FETCH = "fetch"
    ASK = "ask"


@dataclass(frozen=True, slots=True)
class Store:
    """The files of the program v41ram."""

    folder: Path


@dataclass(frozen=True, slots=True)
class Packs:
    folder: Path


class Split(NamedTuple):
    """Of an expert that is not on the cards (round.Share)."""

    blocks: int  # the cards' part, 1 to 18; or LEARNED
    alone: int = 0  # so many names of the guess before are the program's alone,
    sure: float = 0.0  # if they pass a row's sixth score by so much


@dataclass(frozen=True, slots=True)
class RamConfig:
    places: int  # of one record each, on every card
    miss: Miss
    records: Store | Packs
    libraries: Path | None  # of "fetch"
    keeper: bool = False
    turns: bool = False
    turns_ahead: bool = False
    spare_mib: int | None = None  # None: the pool keeps the places it starts with
    chat_pages: bool = False
    prompt_room: bool = False
    name_tensors: bool = False
    guess: bool = False
    split: Split | None = None  # None: the program computes the missing experts whole
    pause: int = 0  # KiB of a piece of the keeper's copies; 0: whole records, at any time
    forget: float | None = None  # what a use still counts a row later; None: the keeper and the prompts each by their own constant
    holes: bool = False
    embed: bool = False
    chats: bool = False
    more_mib: int = MORE_MIB
    sweep: int = 0  # the most chunks of a prompt step; 0: one, as ever
    audit: Path | None = None
    bare: Path | None = None
    pieces: tuple[int, float] = (2, 0.0)  # of `pause` under way at once; microseconds of an ask in which one may still begin

    @property
    def root(self) -> Path:
        return self.records.folder


def _folder(environ: Mapping[str, str], name: str) -> Path | None:
    text = environ.get(PREFIX + name, "")
    if not text:
        return None
    if not Path(text).is_absolute() or not Path(text).is_dir():
        raise ValueError(f"{PREFIX}{name} needs an absolute folder that exists, got {text!r}")
    return Path(text)


def _file(environ: Mapping[str, str], name: str, miss: Miss) -> Path | None:
    """A file that a test writes and takes away; it need not be there yet."""
    if not (text := environ.get(PREFIX + name, "")):
        return None
    if miss is not Miss.ASK or not Path(text).is_absolute() or not Path(text).parent.is_dir():
        raise ValueError(f"{PREFIX}{name} is a file in an absolute folder that exists, for {PREFIX}MISS=ask, got {text!r}")
    return Path(text)


def _flag(environ: Mapping[str, str], name: str, miss: Miss) -> bool:
    if (text := environ.get(PREFIX + name, "") or "0") not in ("0", "1") or (text == "1" and miss is not Miss.ASK):
        raise ValueError(f"{PREFIX}{name} must be 0 or 1, and 1 needs {PREFIX}MISS=ask, got {text!r}")
    return text == "1"


def _on(environ: Mapping[str, str], name: str, instead_of: str) -> bool:
    """A switch that takes over what the engine's ``instead_of`` does with the same memory."""
    if (text := environ.get(PREFIX + name, "") or "0") not in ("0", "1"):
        raise ValueError(f"{PREFIX}{name} is 0 or 1, not {text!r}")
    if text == "1" and environ.get(instead_of, "") not in ("", "0"):
        raise ValueError(f"{PREFIX}{name} needs {instead_of} off")
    return text == "1"


def _split(environ: Mapping[str, str], guess: bool) -> Split | None:
    if (text := environ.get(PREFIX + "SHARE", "") or "0") == "0":
        return None
    m = re.fullmatch(r"(\d+|learn)(?:,([012]),(-?\d+(?:\.\d+)?))?", text)
    blocks = 0 if m is None else LEARNED if m[1] == "learn" else int(m[1])
    if m is None or not 1 <= blocks <= (LEARNED if m[1] == "learn" else PARTS):
        raise ValueError(f"{PREFIX}SHARE is K or K,N,S with K up to {PARTS} or learn and N up to 2, not {text!r}")
    split = Split(blocks) if m[2] is None else Split(blocks, int(m[2]), float(m[3]))
    if split.alone and not guess:
        raise ValueError(f"{PREFIX}SHARE={text} leaves the guess's first names to the program: it needs {PREFIX}GUESS=1")
    return split


def _pause(environ: Mapping[str, str], keeper: bool) -> int:
    text = environ.get(PREFIX + "PAUSE", "") or "0"
    if not text.isdigit() or int(text) % 4 or int(text) << 10 > RECORD or (int(text) and not keeper):
        raise ValueError(f"{PREFIX}PAUSE is a number of KiB, whole pages of a record of {RECORD} bytes, and needs {PREFIX}KEEPER=1, got {text!r}")
    return int(text)


def _pieces(environ: Mapping[str, str]) -> tuple[int, float]:
    if not (text := environ.get(PREFIX + "PIECES", "")):
        return 2, 0.0
    if not (found := re.fullmatch(r"(\d+)(?:,(\d+))?", text)) or not 1 <= int(found[1]) <= 16 or int(found[2] or 0) > 1000 or not int(environ.get(PREFIX + "PAUSE", "") or 0):
        raise ValueError(f"{PREFIX}PIECES is how many pieces of {PREFIX}PAUSE are under way at once, 1 to 16, and behind a comma up to 1000 microseconds of grace, got {text!r}")
    return int(found[1]), float(found[2] or 0)


def _forget(environ: Mapping[str, str], keeper: bool) -> float | None:
    if not (text := environ.get(PREFIX + "FORGET", "")):
        return None
    if not re.fullmatch(r"0\.\d+", text) or float(text) <= 0.9 or not keeper:
        raise ValueError(f"{PREFIX}FORGET is what a use still counts a row later, between 0.9 and 1, and needs {PREFIX}KEEPER=1, got {text!r}")
    return float(text)


def parse(environ: Mapping[str, str]) -> RamConfig | None:
    text = environ.get(PREFIX + "PLACES", "0")
    if not text.isdigit():
        raise ValueError(f"{PREFIX}PLACES must be a whole number, got {text!r}")
    named = sorted(key for key, value in environ.items() if key.startswith(PREFIX) and key != PREFIX + "PLACES" and value)
    if not int(text):
        if named:
            raise ValueError(f"{', '.join(named)} need {PREFIX}PLACES")
        return None
    miss = Miss(environ.get(PREFIX + "MISS", ""))
    store, packs, libraries = (_folder(environ, name) for name in ("DIR", "PACKS", "LIBS"))
    if (libraries is None) == (miss is Miss.FETCH):
        raise ValueError(f"{PREFIX}LIBS belongs to {PREFIX}MISS=fetch, which needs it")
    if miss is Miss.FETCH and environ.get("VLLM_DISABLE_SHARED_EXPERTS_STREAM", "0") != "1":
        raise ValueError(f"{PREFIX}MISS=fetch cuts the graphs between the shared experts' start and their end: VLLM_DISABLE_SHARED_EXPERTS_STREAM=1")
    if (store is None) == (packs is None):
        raise ValueError(f"the experts come from {PREFIX}DIR or from {PREFIX}PACKS: name one")
    records = Store(store) if store is not None else Packs(packs)
    if miss is Miss.ASK and isinstance(records, Packs):
        raise ValueError(f"{PREFIX}MISS=ask needs the store: the processor computes from it")
    keeper, turns, turns_ahead, guess = (_flag(environ, name, miss) for name in ("KEEPER", "TURNS", "TURNS_AHEAD", "GUESS"))
    if turns_ahead and not turns:
        raise ValueError(f"{PREFIX}TURNS_AHEAD=1 needs {PREFIX}TURNS=1: the workers agree through its box")
    places = int(text)
    if places > LAYERS * EXPERTS:
        raise ValueError(f"{PREFIX}PLACES={places}: there are {LAYERS * EXPERTS} experts")
    spare = environ.get(PREFIX + "SPARE_MIB", "")
    if spare and not (spare.isdigit() and environ.get("VLLM_V41_CARD_LIMIT_MIB")):
        raise ValueError(f"{PREFIX}SPARE_MIB is a whole number of MiB below VLLM_V41_CARD_LIMIT_MIB, got {spare!r}")
    shares = int(spare) if spare else None, _on(environ, "CHAT_PAGES", "VLLM_V41_PROMPT_CACHE"), _on(environ, "PROMPT_ROOM", "VLLM_V41_ALLOC_GROW")
    if miss is not Miss.ASK and shares != (None, False, False):
        raise ValueError(f"{PREFIX}SPARE_MIB, _CHAT_PAGES and _PROMPT_ROOM belong to {PREFIX}MISS=ask")
    if shares[0] is not None and not shares[1]:  # the pool takes the rest behind the first prompts, which are short: a longer chat would find none
        raise ValueError(f"{PREFIX}SPARE_MIB gives the pool the memory that chats grow into: it needs {PREFIX}CHAT_PAGES=1, with which they take it back")
    if (names := _flag(environ, "NAME_TENSORS", miss)) and not shares[2]:
        raise ValueError(f"{PREFIX}NAME_TENSORS names the tensors of {PREFIX}PROMPT_ROOM=1")
    if (holes := _on(environ, "HOLES", "VLLM_V41_LOAD_GROW")) and shares[0] is None:
        raise ValueError(f"{PREFIX}HOLES gives memory to the pool that takes what is left: it needs {PREFIX}SPARE_MIB")
    if (embed := _flag(environ, "EMBED", miss)) and environ.get("VLLM_V41_OPEN6") != "1":
        raise ValueError(f"{PREFIX}EMBED moves the table that VLLM_V41_OPEN6=1 reads")
    if (chats := _flag(environ, "CHATS", miss)) and not keeper:
        raise ValueError(f"{PREFIX}CHATS tells the keeper whose rounds it sees: it needs {PREFIX}KEEPER=1")
    burst = environ.get(PREFIX + "BURST", "") or "0"
    if chats and not (burst.isdigit() and int(burst) >= FEWEST_IN_ONE_GO):
        raise ValueError(f"{PREFIX}CHATS=1 changes the experts over with the chat: it needs {PREFIX}BURST of {FEWEST_IN_ONE_GO} or more, not {burst!r}")
    split = _split(environ, guess)
    if miss is not Miss.ASK and split is not None:
        raise ValueError(f"{PREFIX}SHARE belongs to {PREFIX}MISS=ask")
    if (more := environ.get(PREFIX + "MORE_MIB", "")) and not (shares[2] and re.fullmatch(r"-?\d+", more)):
        raise ValueError(f"{PREFIX}MORE_MIB is a whole number of MiB beside what the first prompts of {PREFIX}PROMPT_ROOM=1 took, got {more!r}")
    lanes = sweep.parse(environ.get(sweep.KNOB, ""))
    if lanes and not keeper:
        raise ValueError(f"{sweep.KNOB}={lanes} leaves places empty behind a read: it needs {PREFIX}KEEPER=1 to fill them")
    audit, bare = (_file(environ, name, miss) for name in ("AUDIT", "BARE"))
    return RamConfig(
        places, miss, records, libraries, keeper, turns, turns_ahead, *shares, names, guess, split, _pause(environ, keeper), _forget(environ, keeper), holes, embed, chats, int(more or MORE_MIB), lanes,
        audit, bare, pieces=_pieces(environ),
    )
