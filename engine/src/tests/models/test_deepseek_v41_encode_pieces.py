# SPDX-License-Identifier: Apache-2.0
"""VLLM_V41_ENCODE_THREADS: a long text encoded in pieces has the ids of the whole."""

import glob
import json
import os
import random
import re
import sysconfig
from pathlib import Path

import pytest

from vllm.tokenizers import encode_pieces
from vllm.tokenizers.encode_pieces import PieceEncoder, pieces

BASE = os.environ.get("V41_STORE_MODEL_BASE")
needs_tokenizer = pytest.mark.skipif(BASE is None, reason="V41_STORE_MODEL_BASE names the checkpoint's tokenizer")


@pytest.fixture(scope="module")
def plain():
    from tokenizers import Tokenizer

    rules = json.loads(Path(BASE, "tokenizer.json").read_text())
    rules["added_tokens"] = []
    return Tokenizer.from_str(json.dumps(rules))


def whole(plain, text):
    return plain.encode(text, add_special_tokens=False).ids


def public_texts():
    code = "\n".join(Path(f).read_text(errors="ignore") for f in sorted(glob.glob(sysconfig.get_paths()["stdlib"] + "/*.py"))[:60])
    law = "\n".join(Path(f).read_text(errors="ignore") for f in sorted(glob.glob("/usr/share/common-licenses/*")))
    assert len(law) > 100_000 and len(code) > 500_000
    return {"code": code, "licences": law, "licences with \\r\\n": law.replace("\n", "\r\n")}


# Every class the splitting rules name, and the borders between them; short pieces of real spelling beside single characters.
ALPHABET = ["\n", "\n", "\n", "\r\n", "\r", " ", "  ", "\t", "\u3000", "\u00a0", "\u2028", "\x0b", "\x0c", "a", "B", "the", "Section", "I", "é", "ß", "Ω",
            "\u0301", "\u0308", "1", "42", "1789", "²", "Ⅷ", "٣", "中", "文書", "ひ", "カ", "ー", "한", "ا", ".", ",", ";", "\"", "'", "(", ")", "§", "$", "€",
            "—", "…", "“", "”", "_", "<", ">", "|", "｜", "😀", "\u200d", "\u200b", "\ufeff", "\x00", "`", "~", "^", "\ue000"]


def drawn(count, seed):
    rng = random.Random(seed)
    for _ in range(count):
        parts = rng.choices(ALPHABET, k=rng.randint(1, 60))
        # A place to cut in most of them, with whatever was drawn on both sides of it.
        parts.insert(rng.randint(0, len(parts)), rng.choice(["\nthe", "\nI", "\r\na", "\n\nSection"]))
        yield "".join(parts)


def differing(plain, texts, size):
    bad = cut = 0
    for text in texts:
        parts = pieces(text, size)
        cut += len(parts) > 1
        assert "".join(parts) == text
        bad += [i for p in parts for i in whole(plain, p)] != whole(plain, text)
    return bad, cut


@needs_tokenizer
def test_public_texts_have_the_same_ids(plain):
    encoder = PieceEncoder(plain, 3)
    for name, text in public_texts().items():
        assert len(pieces(text)) > 5, name
        assert encoder.ids(text) == whole(plain, text), name
        assert encoder.ids(text[:900]) == whole(plain, text[:900]), name
    assert encoder.ids("") == []


@needs_tokenizer
def test_drawn_texts_cut_at_every_place_the_rule_allows(plain):
    bad, cut = differing(plain, drawn(20_000, 1), 0)
    assert bad == 0 and cut > 10_000, cut


@needs_tokenizer
@pytest.mark.parametrize("rule", [r"\n", r"[a-z](?=[a-z])", r" (?=[A-Za-z])", r"\n(?=\s)", r"\r(?=\n)"])
def test_a_wrong_cut_rule_is_seen(plain, monkeypatch, rule):
    monkeypatch.setattr(encode_pieces, "CUT", re.compile(rule))
    bad, _ = differing(plain, drawn(2_000, 2), 0)
    assert bad > 0


@needs_tokenizer
def test_another_tokenizer_is_refused(plain):
    from tokenizers import Tokenizer

    rules = json.loads(plain.to_str())
    rules["pre_tokenizer"]["pretokenizers"][2]["pattern"]["Regex"] += "|x"
    with pytest.raises(RuntimeError, match="VLLM_V41_ENCODE_THREADS"):
        PieceEncoder(Tokenizer.from_str(json.dumps(rules)), 2)
    with pytest.raises(ValueError, match="0 threads"):
        PieceEncoder(plain, 0)


def test_a_text_without_a_place_to_cut_stays_whole():
    text = "one line " * 9_000
    assert pieces(text) == [text]


@needs_tokenizer
def test_a_chat_has_the_same_ids_and_marks(monkeypatch):
    from transformers import PreTrainedTokenizerFast

    from vllm.tokenizers import deepseek_v41
    from vllm.tokenizers.deepseek_v41 import Prompt1214, encode_1214_with_marks

    tokenizer = PreTrainedTokenizerFast(tokenizer_file=str(Path(BASE, "tokenizer.json")))
    names = [t.content for t in tokenizer.added_tokens_decoder.values() if t.content.startswith("<｜")][:2]
    texts = list(public_texts().values())
    text, spans = "", []
    for k, part in enumerate(["", texts[0][:200_000], texts[1][:90_000] + names[0], "short"]):
        spans.append((len(text), len(text) + len(names[k % 2])))
        text += names[k % 2] + part
    prompt = Prompt1214(text, tuple(spans))
    before = encode_1214_with_marks(prompt, tokenizer)
    monkeypatch.setattr(deepseek_v41, "ENCODE_THREADS", 4)
    calls = []
    ids = PieceEncoder.ids
    monkeypatch.setattr(PieceEncoder, "ids", lambda self, text: calls.append(len(text)) or ids(self, text))
    assert encode_1214_with_marks(prompt, tokenizer) == before
    assert len(calls) == 3
