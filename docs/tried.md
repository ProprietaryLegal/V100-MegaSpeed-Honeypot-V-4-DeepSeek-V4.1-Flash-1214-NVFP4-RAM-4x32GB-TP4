# Tried, and what came of it

What did not make it into the build, with the number that decided. It may save somebody the same way. The figures are from our machine ([which one](other-machines.md)), 25 and 26 December 2026; those of whole rounds with 200 W a card, a memory clock of 1,053 MHz and nothing else running, unless a line says otherwise.

| Idea | What was found | Decision |
|---|---|---|
| Leave out the parts of an expert whose gate is nearly closed, and read less memory | 80 experts of all layers on 9,515 rows of public text: at an error of 1 % only 6 % of the inner columns can go for one row, 0.5 % for two; in blocks that memory can skip, nothing. The gates never close | no |
| Fetch every missing expert over PCIe and compute it on the card | 0.69 ms, against 0.25 for computing it on the processor for one row; most missing experts have one row or two | only for prompts |
| A set of experts fixed in advance | 319 missing experts a round at 35 % on the cards, against 116 for a set that follows the chat (simulated) | no |
| 2 MB pages for the experts in memory | the link between a group of cores and the memory is the limit; the pages change nothing for the reading, and make the registration with CUDA twice as fast | 4 KB pages: large ones are not to be had on a machine whose memory is in use |
| Pack the 4-bit codes tighter, so that more experts fit | the codes of an expert carry 3.78 of their 4 bits: 5 % at the very best, for a decoder in every kernel and in the processor's inner loop | no |
| Read the next layer's experts ahead, by a guess of the cards | 0.05 to 0.24 ms a round at 40 % on the cards (an estimate from the times of the layers); the guess itself costs the cards work in every layer | off (`VLLM_V41_RAM_GUESS`) |
| The table of the drafter's word pairs in host memory, for 18 more experts a card | the drafter's picks take 0.55 ms a round for 0.16 | no |
| The attention's mixing matrices, 150 MiB and the same on all cards, in half precision | of their 39,321,600 values all but a few thousand need more than 16 bits | they stay FP32 |
| A prompt's experts in their own order, for the sake of the memory's caches | up to 44 % slower than the ones with the most rows first | most rows first |
| Copies to the cards at any time, as whole records (96 empty places, 8 copies under way) | 35.0 ms a round against 24.2, although 38 experts were missing and not 54: a copy and a waiting layer need the same way to memory | in pieces, and beside a waiting layer only the most useful |
| Twice as many empty places for copies (48) and twice as many copies under way (8), for all experts alike | 25.5 ms a round, and 62 experts missing, against 24.2 and 54 when only the most useful ones are hurried | `VLLM_V41_RAM_HURRY` instead |
| The next round made ready on the cards while the last one still runs | the cards stood still 0.69 ms between two rounds instead of 0.71 (mean of three servers) | off (`VLLM_V41_RAM_ROUND_READY`) |
| Rank the words of the drafter's guesses with a small table instead of its whole output head | a round is 0.06 ms shorter, but the same words take 1.74 % more rounds (standard error 0.41; 104 texts, 2026-12-29) | on until 2026-12-29, now off (`VLLM_V41_GUESS6`) |
