# How it works, and why this way

What is marked MEASURED was measured on our machine ([which one](other-machines.md)) on 25 and 26 December 2026, with 200 W a card and a memory clock of 1,053 MHz; times with nothing else running.

## The problem in four numbers

| | |
|---|---:|
| Routed experts | 15,360 (40 layers of 384), six for each token in each layer |
| One expert at DeepSeek's 4 bits | 18.2 MB, cut over the four cards: 4.5 MB each |
| All of them | 260 GiB |
| Room for experts on four cards, beside everything else | about two fifths of that: 6,312 experts while the chats are short, 6,235 with three chats of 128K tokens, 6,011 with three of 523,000 (MEASURED) |

A smaller format would fit, and lose quality. So nothing is made smaller here, and the question becomes: what does a round of writing need that is not on the cards, and who brings it how fast?

## What a round needs

The model writes in rounds of up to six rows: the last sure token and five guesses of the drafter. In 40 layers six full rows use some 890 different experts
(counted on public texts); a guess that the drafter itself doubts gets none of its own, so a round in the server asks for 400 to 730, depending on the text (MEASURED). How many of the experts of a round are not on the cards depends on
which ones lie there (simulated on 518,284 rows of public texts of nine kinds, six full rows a round):

| Share of the experts on the cards | A fixed set, chosen on other text | A set that follows the chat |
|---|---:|---:|
| 30 % | 369 missing | 152 missing |
| 35 % | 319 | 116 |
| 40 % | 274 | 88 |
| 50 % | 198 | 49 |

A text stays with its subject, and a subject with its experts. That is why the set follows the chat; it is worth more than any format. When several chats write, each writes up to 400 rounds in one go, and
the uses are counted for each chat apart: changing over is mostly done after some fifty rounds (simulated).

## What a missing expert costs

| Way | Speed | One expert |
|---|---|---:|
| Fetch it: memory to the four cards over PCIe, x8 Gen3 a card | 26.5 GB/s | 0.69 ms |
| Compute it where it lies: memory to the processor's cores | 78 GB/s | 0.25 ms, of which 0.23 for the reading |
| Only the rows travel: six rows there, their sums back | | about 0.01 ms (arithmetic) |

(MEASURED are the two speeds and the processor's times; the 0.69 ms follow from the speed. [Other machines](other-machines.md) differ.) For the few rows of a round computing wins; for a prompt, where one expert serves many rows, fetching does.

In whole rounds a missing expert costs 0.20 ms: a round took 13.2 ms, and 0.20 ms more for each expert that was missing (64 answers, 16 to 166 missing; MEASURED). That is less than the 0.25 above, because the cards work at the same time: on the experts they hold, and on a part of the missing ones (step 2).

## A round of writing

1. **The cards** route the six rows. If an expert is missing, each card writes its quarter of the rows into host memory and rings a bell, before it does anything else. Then they compute the experts they hold, straight from the pool of places ([`card.cu`](../engine/src/csrc/v41ram/card.cu)).
2. **The processor's program** `v41ram` waits for the four bells, reads the asked experts from the store and computes them ([`lane.cpp`](../engine/src/csrc/v41ram/lane.cpp)): the 4-bit codes as they are, the rows as 16-bit integers with one scale for 32 values, so that
   sums inside a block are exact integers and everything above is FP32. Its error against exact arithmetic is smaller than the cards' own. The work is cut into small pieces: a thread that has none left takes some of another's.
   While it works the cards need not wait: of every missing expert they compute the first blocks themselves, from bytes they read out of the store over PCIe. How many, the program learns from who waited for whom ([`share.h`](../engine/src/csrc/v41ram/share.h)).
   In a layer with three missing experts that takes 0.66 ms instead of 0.80 (MEASURED, one layer alone).
3. **The cards add** its sum to theirs, and the four of them add up over NVLink.
4. **Behind the scenes** a keeper decides which of the missed experts are worth a place, and copies them over PCIe while the rounds go on, in pieces of 256 KiB, up to three under way at once. While a layer waits for the processor only the experts that are worth the most go on; the others stand still, for
   the copy and the waiting layer need the same way to memory. A round sees an expert only when all four cards have it. No round waits for a copy, and all four cards always look into the same table.
5. **The next round is launched before the answer goes out.** Behind the drafter the cards themselves prepare the next round's tokens, positions and lengths. The worker reads the tokens, sees that the chat goes on, launches the next round and only then
   answers the engine. If the engine wants something else (a stop, another chat, a prompt), the round is dropped and leaves no trace. Between two rounds the cards stand still for 0.5 ms in the middle, 0.7 ms on the mean (MEASURED).

For a round, cards and program talk through one small file in shared memory ([`mailbox.h`](../engine/src/csrc/v41ram/mailbox.h)); the lists of a prompt go through a bigger one ([`turnbox.h`](../engine/src/csrc/v41ram/turnbox.h)).

## The store

All experts lie once in `/dev/shm`, 4,538,368 bytes for each quarter, in exactly the order the cards' kernels read; of the 4-bit format's scales twenty lie in one 64-bit word, without rounding. So a copy to a card is one copy and needs no kernel,
and the processor reads the same bytes. With two memory nodes half of every expert lies in each, next to the cores that read it. The store outlives the server: the experts are read from the drive once.

## The weights that are not experts

| Weights | In the files the server reads |
|---|---|
| Six matrices of every layer: `wq_b`, `wo_a`, `wo_b` of the attention, the three of the shared expert | DeepSeek's own FP8 (E4M3, one power of two for 32 x 32 weights), byte for byte |
| The drafter | DeepSeek's own values |
| The two tables of the Engram part | 4 bits (MXFP4), as the pack has them; DeepSeek's are FP8. Cosine 0.9934 between the two, by the [pack's maker](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) |
| `wq_a` and `wkv` of the attention | 8 bits (Q8_0) by ggml's quantizer |
| The embedding table, the output head, the two projections of the Engram part | 5 bits (Q5_K) by ggml's quantizer |
| Everything else: norms, routers, the mixing matrices, the compressor and the index of the sparse attention | DeepSeek's own values (BF16 and FP32) |

The six matrices take 1,459 MiB on each card, 352 more than in 5 bits. They cost 28 or 29 places for experts (MEASURED), not the 81 of that arithmetic: other memory of the server became smaller with them.
A round multiplies its one to six rows straight from DeepSeek's bytes ([`v41dense8`](../engine/src/csrc/v41dense8)). For a prompt the card writes a matrix out in FP16 first, which holds every one of these weights exactly.

## Room on the cards

Every 100 MiB that lie idle, or alike on all four cards, are 23 more experts. So the pool takes what is free at the end of the start, the gaps between the weights, and the pages that the chats do not need at the moment; a chat that grows
takes them back. The embedding table lies in host memory. Two of the attention's matrices lie on each card only as the quarter that a round reads; a prompt puts them together over NVLink, once a layer. Of the drafter's 384 experts
the cards keep the 288 that public texts used most. What no kernel of a round sends itself, the four cards trade through one kernel of ours and a box of 8 MiB a card
([`v41board.cu`](../engine/src/csrc/v41board/v41board.cu)). NCCL is not started: its buffers, and the stacks its kernels ask for, held 428 MiB of each card. And each chat has one recorded round, always of six rows; a recording for every
number of rows held 240 MiB more (all MEASURED).

## Reading a prompt

A chunk of a long prompt uses nearly all of a layer's experts. What is missing streams over PCIe, the experts with the most rows first, while the cards compute with what they have. For the length of a prompt
the last places of the pool are lent to the prompt's own tensors: how many, the start finds out with prompts of several sizes; afterwards they fill again. A prompt that needs more than its room goes on in host memory, more slowly.

Three things keep PCIe from carrying the same bytes again. A long read takes up to eight chunks in one step, layer by layer: all chunks go through a layer before any of them sees the next one, and a missing expert crosses once for all of them.
Of a shorter prompt, a follow-up above all, the processor computes the missing experts that few rows ask for, while the others come over PCIe. And behind layer 20, the last one
that stores keys, the layers read only the last 512 rows of a prompt (576 at most are run). That gives other numbers than reading the whole prompt in every layer.
DeepSeek serves the model the same way, with the last 128 rows, and simulated it in its training ([technical report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf), section 3.2.2).

When no more than 60 tokens of a prompt are left to read (`RAM_KNOWN`, [switches.md](switches.md)), as in a short follow-up, they are not read this way: they take the recorded round, six rows a step, which is one launch where a step of a prompt
launches forty layers call by call. Where the last answer comes back unchanged, the chat's last 17 to 37 tokens are read again and count, so a message of up to 20 tokens, 23 with the marks around it, always goes this way.
With thinking on, as it is unless a request says otherwise, and without tools it does not come back unchanged: DeepSeek's template leaves the earlier thinking out, and the last answer is read again without it.
With 34 or 35 tokens to read, at the same place of the same chats, the first word came after 0.25 s this way and after 0.39 s the other (middle of three, two servers; MEASURED).
The bench asks nine follow-ups of some twenty tokens in chats of 8K to 143K tokens: 40 to 55 tokens were left to read, all went this way, and the first word came after 0.31 to 0.42 s, 0.33 s in the middle (MEASURED).
In a run of 84 short follow-ups all 84 were answered rightly.

## Chats

Three chats have a place each: their compressed keys and values, in pages that grow with them. A follow-up starts behind what its place already holds of it, the last prompt and, where it comes back unchanged, the answer too, less the last 17 to 37 tokens (16 to 32 where only the prompt is taken over), whatever the others wrote meanwhile. Of a chat that goes on only the new text
is tokenized, and on `/v1/messages` the web server also keeps what it made of each message, so that only the new ones are read and checked. A fourth chat takes the place that has rested longest; when the first one comes back, it is read again.

## What it rests on

The four-card sums, the attention, the index of the sparse attention, the drafter's kernels and the rest of a round are described switch by switch in [switches.md](switches.md).
