#!/usr/bin/env python3
"""switches.py [--check]: write docs/switches.md, one line for every switch of config/engine.env.

The words come from the engine's own table of settings (engine/src/vllm/envs.py). A few switches are read elsewhere; their lines stand below.
--check changes nothing and ends with 1 if the page is not up to date."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs/switches.md"
HEAD = """# The switches

What [`config/engine.env`](../config/engine.env) sets, in its order. Written by `tools/switches.py` from the engine's own table of settings; do not edit it by hand.
Most of them put a kernel of ours in the place of several launches of the plain engine. Off, or not set, the engine takes the plain way.
Where a line ends with a word on the answer: "the same" is the same to the last bit; "last bits" are sums rounded in another order; "guesses only" changes what the
drafter offers or how many of its guesses are kept, never the probabilities the text is drawn from; anything else is said.
"""
HERE = {
    "CUDA_DEVICE_ORDER": "Card numbers follow the PCI bus, as nvidia-smi shows them.",
    "NCCL_P2P_LEVEL": "NCCL copies straight between two cards only over NVLink or below one PCIe switch.",
    "NCCL_BUFFSIZE": "Size of NCCL's buffers in bytes. NCCL is not started here (BOARD), so this does nothing; it counts with BOARD=0 or `check` only.",
    "TM_GEMM_TUNE": "TurboMind's dense multiply does not cut a multiply into parts by its row count, so that the same rows give the same bits.",
    "OMP_NUM_THREADS": "One thread for each worker's own arithmetic; the processor's cores belong to the experts.",
    "OPENBLAS_NUM_THREADS": "The same for OpenBLAS.",
    "TOKENIZERS_PARALLELISM": "The tokenizer starts no threads of its own.",
    "HF_HUB_OFFLINE": "Nothing is looked up at Hugging Face; the model lies in MODEL_DIR.",
    "VLLM_NO_USAGE_STATS": "vLLM sends no usage statistics.",
    "VLLM_USE_V2_MODEL_RUNNER": "The newer of vLLM's two model runners; the V4.1 path needs it.",
    "CUDA_DEVICE_MAX_CONNECTIONS": "A process has so many queues to its card (CUDA's own: 8), so that a launch that waits for the processor's answer holds up nothing that runs beside it.",
    "NCCL_LL128_BUFFSIZE": "The same for NCCL's other way to send.",
    "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": "Up to so many rows, a round of eight chats, the shared experts compute beside the routed ones on a stream of their own. A prompt's rows stay on one stream: memory that two streams used comes back too late for its room.",
    "VLLM_V41_EXL3_SUM_IN_PLACE": "Prompts: what the shared experts give is added into the routed ones' output, not into a third tensor; 36 MiB less for a chunk of 3,675 rows.",
    "VLLM_V41_ATTN_CHAIN": "Writing: the attention's two multiplies by one kernel that gives cuBLAS's bytes.",
    "VLLM_V41_BOARD": "What no kernel of a round sends itself, the four cards trade through one kernel of ours and a box of 8 MiB a card. NCCL is not started: with the smaller stacks (THREAD_STACK) that leaves 428 MiB more of each card to the experts (MEASURED). `check` starts NCCL too and compares every call outside a round.",
    "VLLM_V41_RAM_PIECES": "N,US: so many pieces of a copy (RAM_PAUSE) are under way at once, and in the first so many microseconds of a layer's wait one more may still begin.",
    "VLLM_V41_RAM_READ_AHEAD": "Writing: while a kernel runs, spare blocks of it read the first MiB of the matrix that the next kernel needs into the card's cache: NAME=MiB@microseconds behind the start.",
    "VLLM_V41_RAM_ROUND_READY": "Writing: everything the processor has to prepare for the next round but its launch is done while the card still chooses this round's words.",
    "VLLM_V41_CARD_LIMIT_MIB": "What one worker may hold on its card, in MiB.",
    "VLLM_V41_DETOK_TAIL": "Prime the fast detokenizer's DecodeStream with a short prompt tail instead of the whole prompt (vllm#67153 and Jozkah's #1824, [CREDITS.md](../CREDITS.md)).",
    "VLLM_V41_MULTI_SEQ_PREFILL_CHUNK": "DS-V4.1 VLLM_V41_MULTI_SEQ=1, prefill beside decoders: while another running request is decoding, a prefill step schedules at most this many tokens. 0 (default) = the full max_num_batched_tokens: on SM70 each prefill step pays a large fixed cost (yangzhuxinyzx's #1295, [CREDITS.md](../CREDITS.md)), so small chunks lower prefill speed.",
    "VLLM_V41_DRAFT_GEMV2": "The drafter's block-scaled FP8 multiply, unrolled; the same bits.",
    "VLLM_V41_DRAFT_MP_SHARD": "The drafter's first projection is split over the four cards.",
    "VLLM_V41_INDEX_FUSE": "Prompts: the scores of the sparse index in one kernel; the value names the order of its sum.",
    "VLLM_V41_INDEX_TC": "Writing: the scores of the sparse index on the tensor cores; the same bits.",
    "VLLM_V41_INDEX_TILED": "Writing: the scores of the sparse index with the keys held in registers.",
    "VLLM_V41_KEYS_SHARE": "Writing: layers that read the same keys unpack them once.",
    "VLLM_V41_KV_DIRECT_SCRATCH": "A prompt's packed keys and values are written straight to host memory, without a second buffer.",
    "VLLM_V41_KV_PAGES": "A chat's keys and values take card memory page by page as it grows, not for its longest length at once.",
    "VLLM_V41_MULTI_SEQ_PROMPT_END_HOLD": "A chat whose prompt has just been read writes so many tokens before another long read goes on.",
    "VLLM_V41_PREFILL_FUSED_ATTN": "Prompts: a layer's attention in one kernel.",
    "VLLM_V41_PREFILL_FUSED_MODE": "Which arithmetic that kernel uses; 3 is FP16 on the tensor cores.",
    "VLLM_V41_PREFIX_RAM": "The cache of tokenized prompts lies in memory only, not on the drive.",
    "VLLM_V41_PREFIX_TOKEN_CACHE": "Of a chat that goes on, only the new text is tokenized.",
    "VLLM_V41_RAM_PLACES": "Places for experts that each card sets aside before the start has seen what is free; RAM_SPARE_MIB, RAM_HOLES, RAM_CHAT_PAGES and RAM_PROMPT_ROOM add the rest. All experts lie in host memory.",
    "VLLM_V41_RAM_MISS": "What a round does about an expert that is not on the cards: `ask` has the processor compute it; `fetch`, which brings it over PCIe while the layer waits, is in the engine and not built here.",
    "VLLM_V41_RAM_PAUSE": "The keeper copies an expert to the cards in pieces of so many KiB. While a layer waits for the processor none begins but for what RAM_PIECES and RAM_HURRY allow: the copy and the waiting layer need the same way to memory.",
    "VLLM_V41_RAM_FORGET": "How much of an expert's old uses still counts after each further row, one number for the keeper and for prompts. Lower: the set on the cards follows a chat sooner and copies more.",
    "VLLM_V41_RAM_ROUND_GRAPHS": "One recorded graph for each of the three chats, for a whole round of six rows. The seldom steps of fewer rows run without one, and what their graphs held on every card holds experts.",
    "VLLM_V41_RAM_SHARE": "The cards compute a part of every missing expert themselves, from bytes they read over PCIe, while the processor computes the rest. `learn`: the program measures who waits for whom and sets the part.",
    "VLLM_V41_RAM_SWEEP": "Prompts: a long read takes up to so many chunks of 4,092 rows in one step, layer by layer, so that a missing expert crosses PCIe once for all of them and not once a chunk; 0 is off.",
    "VLLM_V41_RAM_TURNS": "Prompts: the processor also computes the missing experts that few rows ask for, while those that many rows ask for come over PCIe.",
    "VLLM_V41_RAM_CHATS": "The keeper counts the uses of every chat's experts apart, so that two chats that write in turns do not take each other's experts away; with VLLM_V41_RAM_BURST only.",
    "VLLM_V41_RAM_HURRY": "ROWS,PLACES: an expert that is worth one more use within so many rows is copied to the cards even while a layer waits for the processor (RAM_PAUSE lets the others stand), and up to so many places are kept empty for such copies. `scripts/ram.sh` hands it to the program.",
    "VLLM_V41_RAM_KEEPER": "The experts on the cards follow the chat: the ones that a round missed are brought over PCIe behind the rounds and take the place of the least useful. Off, the set stays as the last prompt left it.",
    "VLLM_V41_SNAPSHOT_HIT": "A chat that comes back after another one starts from its saved place instead of being read again.",
    "VLLM_V41_SYSTEM_IN_PLACE": "Anthropic API: a system message in the middle of a chat keeps its place, so that the text before it stays the same.",
    "VLLM_V41_TOPK_SEG": "Writing: width of the segments in which the best 512 keys are chosen.",
    "VLLM_SM70_TP4_PUSH_ALLREDUCE_SMALL_MESSAGES": "In recorded graphs FP16 sums over the four cards of up to 80 KiB (eight rows) go through the kernel that writes into the other cards' memory too, if their size is a multiple of 16 bytes.",
    "VLLM_SM70_MOE_ADD_ALLREDUCE": "The shared expert's output is added to the routed ones' in the launch that sums over the four cards.",
    "VLLM_V41_LAST_ROWS": "Near a prompt's end the layers behind the last one that stores keys run on fewer rows: cone (every row that is read later), a number of rows from 128 (they see no row before these) or both (512+cone); 0 is off. A request for the scores of its prompt runs without it.",
    "VLLM_V41_RAM_KNOWN": "When no more than so many rows of a prompt are left to read (7 to 129), the chat's last 17 to 37 tokens among them, as in a short follow-up, they are read six a step by the graph recorded for a round, one launch in place of forty layers call by call; 0 is off. A request for the scores of its prompt is read as ever.",
    "VLLM_V41_COUPLED_DRAFTS": "The drafter draws its guesses with the random numbers that the model will use for the same places of the text, and the check draws them again, so that more guesses are kept. The text's own probabilities stay exact.",
    "VLLM_V41_COUPLED_DRAFT_TEMP": "The drafter draws these guesses at so much of the request's temperature.",
    "VLLM_V41_COUPLED_LOCAL": "Requests with a temperature and no other sampling setting are checked on the four parts of the vocabulary where they lie, without gathering all scores; other settings take the gathered way.",
    "VLLM_V41_COUPLED_SHARD": "The guesses of a round with one request are drawn from the four parts of the vocabulary too, in a recorded graph; needs MARKOV_SHARD.",
    "VLLM_V41_MARKOV_SHARD": "For a request that takes the likeliest word each time: its guesses too are scored on the four parts of the vocabulary, in a recorded graph.",
    "VLLM_V41_PREFILL_SCRATCH_REUSE": "Prompts: turning the attention's output back, and its rounding, write into the memory of the step before as soon as that has been read.",
    "VLLM_V41_PREFILL_WOA_BATCHED": "The same as WO_A_BATCHED_4K for chunks of 8,188 rows, which this build does not make: its chunks have 4,092.",
    "VLLM_V41_ENGRAM_GATHER_ROWS": "Prompts: the rows of the Engram part are gathered in blocks of so many, so that the two gathered tensors take 100 MiB at most; 0 gathers all at once. Nothing to do here: from 768 rows on the cards share a prompt's rows (EDGE_ROWS), and a shorter step fits one block.",
    "VLLM_V41_WO_A_BATCHED_4K": "Prompts of whole chunks: the attention's first output multiply for all groups in one launch.",
}


SAME, BITS, GUESSES = "The answer: the same.", "The answer: last bits.", "The answer: guesses only."
WHERE = "The answer: last bits, through which experts lie on the cards."
ANSWER = {name: said for said, names in (
    (SAME, "RAM_READ_AHEAD RAM_ROUND_READY CALL_ROOMS ENGRAM_ASK_BESIDE EXL3_SUM_IN_PLACE RAM_ROUND_GRAPHS RAM_TIDY_GRAPH RAM_ENGRAM_NEAR SAME_BUFFER ASK6 BEST6 BLOCKS_I32 BOOKS6 DOWN_Q5 DRAFT_DOWN5 DRAFT_SLIM5 ENGRAM_BESIDE ENGRAM_DOOR ENGRAM_MAPPED ENGRAM_QUARTER FEW_ROWS FORMS GRAPH_OUTPUT HIGH_BESIDE IDS_ONCE "
           "INDEX_PACKED INDEX_PLACE INDEX_TWO INPUTS_AHEAD JOINED_SWIGLU KEPT_CHAT KEYS6 LATE6 LEAN6 MIX_BESIDE NEAR6 QUICK6 RAM_DRAFT_HEAD RAM_EMBED RAM_QUARTERS RAM_RUN_AHEAD "
           "RESTING_CHAT ROUND_AHEAD ROWS_ONE SEEK6 SKIP_KEYS TAIL6 TAP_BESIDE TC_BEHIND THREAD_STACK TURN_ATTEND6 TURN_GATE_LEAN UNIT6 WINDOW_LANE WORKER_CORE WO_A_PLACE"),
    (BITS, "RAM_KNOWN BOARD RAM_SHARE RAM_TURNS DOWN_WIDE TURN_GATE_NEAR WIDE6"),
    (GUESSES, "BLOCK_CHECK COPY_GUESSES DRAFT_ATTEND5 DRAFT_SETTLE5 PROMPT_KEYS"),
    (WHERE, "RAM_BURST RAM_CHATS RAM_CHAT_PAGES RAM_FORGET RAM_HOLES RAM_HURRY RAM_KEEPER RAM_MISS RAM_PROMPT_ROOM RAM_PAUSE RAM_PIECES RAM_SPARE_MIB RAM_SWEEP"),
    ("With a number the answer has other numbers behind it: layers 21 to 39 see nothing before these rows, as DeepSeek does with the last 128 ([technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf), section 3.2.2).", "LAST_ROWS"),
    ("The answer: in long texts, for the later layers read other places than without it.", "INDEX_BLOCKS"),
) for name in ("VLLM_V41_" + n for n in names.split())} | {"NCCL_BUFFSIZE": SAME, "NCCL_LL128_BUFFSIZE": SAME, "VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD": SAME, "CUDA_DEVICE_MAX_CONNECTIONS": SAME}
FILES = """
## Named by the scripts

`scripts/engine_env.sh` adds what lies in another place on every machine.

| Switch | What it names |
|---|---|
| `RAM_DIR`, `CARD_LIMIT_MIB` | the folder of the experts in memory and the limit of a card, from `config/settings.env` |
| `RAM_DRAFT_EXPERTS` | [`config/draft-experts.json`](../config/draft-experts.json): the 288 of the drafter's 384 experts that the cards keep. 82 public texts of four kinds (agents' tool work, reasoning, dialogue, plain text) used 287 of the 384, and all of these are among them; the others' memory holds experts of the model. The answer: guesses only. |
| `DENSE8` | `DeepSeek-V4.1-Flash-1214-dense8.safetensors` of the converted model: DeepSeek's own FP8 bytes of six matrices in every layer (`wq_b`, `wo_a` and `wo_b` of the attention, the three of the shared expert), which the cards multiply in place of the 5-bit ones in `dense.gguf`. What the switches above say of these six in Q5_K does nothing then: `DOWN_Q5`, `DOWN_WIDE`, `LEAN6`, `SHARED6`, `QB6`, `QB6_XOR`, `WOA6`, `WOB6`, `WOB6_XOR`, `PREFILL_WOA_BATCHED`, `PROMPT_UNPACK`, the `WO_A_...` ones, and what the `_BLAS` ones say of them. The answer: other numbers behind it, DeepSeek's own. |
| `VISION`, `VISION_CPUS` | `DeepSeek-V4.1-Flash-1214-vision.safetensors` of the converted model: the picture reader, which runs on the processor, and the processor threads it may use: one of every core, for the server's step waits until the picture is read (`scripts/cores.py`). Without the file the server takes text only. The answer to text: the same. |
"""


def described() -> dict[str, str]:
    out = dict(HERE)
    for node in ast.walk(ast.parse((ROOT / "engine/src/vllm/envs.py").read_text())):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and isinstance(value, ast.Call):
                    for word in value.keywords:
                        if word.arg == "description" and isinstance(word.value, ast.Constant):
                            out.setdefault(key.value, " ".join(word.value.value.split()))
    return out


def page() -> str:
    words, out, open_table = described(), [HEAD], False
    for line in (ROOT / "config/engine.env").read_text().splitlines()[2:]:
        if line.startswith("#"):
            out += [f"## {line[1:].strip().rstrip('.')}", "", "| Switch | Value | What it does |", "|---|---|---|"]
        elif line:
            name, _, value = line.partition("=")
            if name not in words:
                sys.exit(f"switches.py: nobody says what {name} does; add a description in envs.py or here")
            said = words[name].replace("|", "/").rstrip()
            if name in ANSWER:
                said = f"{said.rstrip('.')}. {ANSWER[name]}"
            out.append(f"| `{name.removeprefix('VLLM_V41_')}` | `{value}` | {said} |")
        elif open_table or len(out) > 1:
            out.append("")
    return "\n".join(out).rstrip() + "\n" + FILES + "\nNames without a prefix stand for `VLLM_V41_...`.\n"


if __name__ == "__main__":
    text = page()
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if PAGE.is_file() and PAGE.read_text() == text else "switches.py: docs/switches.md is not up to date; run tools/switches.py")
    PAGE.write_text(text)
    print(f"{PAGE}: {text.count(chr(10) + '| `')} switches")
