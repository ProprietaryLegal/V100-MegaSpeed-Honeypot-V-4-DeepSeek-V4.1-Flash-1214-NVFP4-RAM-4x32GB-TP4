# Speed, every table

Written by `tools/speed_tables.py` from the file that `scripts/bench.sh` makes; do not edit it by hand. To measure your own machine: `scripts/bench.sh`, then `tools/speed_tables.py state/bench/<file>.jsonl`.

Conditions: 4 x Tesla V100-SXM2-32GB at 200 W, memory clock 1053 MHz, driver 580.159.03; AMD Ryzen Threadripper PRO 3945WX 12-Cores, 12 cores, 1007 GiB of memory; 6,011 to 6,312 of the 15,360 experts on the cards (39 to 41 %), fewer the longer the chats; temperature 0, thinking off but for reasoning, up to 1,024 tokens written, prompts read cold, one run a cell, 2026-12-26.

*Writing* is a request's own tokens after the first piece over the time they took. *Reading* is the prompt over the time to the first token. A *round* is one pass through the model.

## Writing, by kind of text

| Text | Prompts | Writing, tok/s (median) | lowest to highest | at temperature 1 | Tokens a round | One round, ms | Experts a round not on the cards |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 6 | 132.6 | 125.9 to 153.0 | 135.8 | 3.88 | 28.5 | 79 of 728 |
| Prose | 24 | 114.0 | 95.0 to 124.2 | 118.2 | 1.72 | 15.1 | 18 of 405 |
| Reasoning | 12 | 132.7 | 119.1 to 164.2 | 131.3 | 2.62 | 19.5 | 37 of 553 |
| Legal | 17 | 118.3 | 92.2 to 161.6 | 112.1 | 2.19 | 18.0 | 32 of 482 |

## By length of the prompt, one chat

| Prompt | Reading, tok/s | First token after | Writing code, tok/s | Writing prose, tok/s | Writing legal, tok/s |
|---|---:|---:|---:|---:|---:|
| 1K | 581 | 1.59 to 1.76 s | 122.7 | 112.8 | 109.9 |
| 8K | 2,931 | 2.7 to 2.9 s | 130.3 | 109.7 | 107.6 |
| 32K | 6,378 | 5.0 to 5.2 s | 126.9 | 101.4 | 106.2 |
| 64K | 5,850 | 10.3 to 12.8 s | 134.7 | 101.1 | 115.8 |
| 128K | 6,804 | 19.1 to 19.5 s | 107.8 | 106.7 | 101.3 |
| 256K | 6,920 | 37.5 to 38.1 s | 125.0 | 102.3 | 109.0 |

| Prompt | One round of writing, ms | Tokens a round | Experts a round not on the cards |
|---|---:|---:|---:|
| 1K | 19.4 | 2.23 | 39 of 485 |
| 8K | 18.5 | 2.13 | 36 of 466 |
| 32K | 19.5 | 2.15 | 38 of 473 |
| 64K | 19.7 | 2.28 | 39 of 486 |
| 128K | 20.2 | 2.13 | 42 of 481 |
| 256K | 20.6 | 2.29 | 44 of 495 |

## A chat that goes on

| Chat so far | First token after a turn of 20 tokens | First token after a turn of 900 tokens | First token after a turn of 4,000 tokens | Writing, tok/s |
|---|---:|---:|---:|---:|
| 8K | 0.33 s | 1.26 s | 1.83 s | 113.4 |
| 32K | 0.33 s | 1.17 s | 1.78 s | 133.5 |
| 128K | 0.33 s | 1.24 s | 1.83 s | 116.7 |

Thinking off; median of three turns each.

## Chats at once, 8K tokens each

Sent in the same moment. They share the speed of one. *All* is every token of the answers over the time from the first answer's first words to the last one's end; the prompts that are read in that time slow it down. The chats write in turns of up to 400 rounds (`RAM_BURST` in config/engine.env), so an answer can pause for seconds.

| Chats | Code: each, tok/s | all | Prose: each, tok/s | all | First tokens after | Longest pause in an answer |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 132.2 | 132 | 114.3 | 114 | 2.8 to 3.3 s | 0.1 s |
| 2 | 67.0 to 95.7 | 112 | 53.5 to 57.5 | 94 | 2.5 to 5.8 s | 7.8 s |
| 3 | 46.6 to 75.8 | 108 | 38.2 to 39.7 | 95 | 2.5 to 9.3 s | 14.6 s |

## Chats at once, 32K tokens each

| Chats | Code: each, tok/s | all | Prose: each, tok/s | all | First tokens after | Longest pause in an answer |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 125.3 | 125 | 100.6 | 101 | 4.9 to 5.0 s | 0.1 s |
| 2 | 60.3 to 76.8 | 80 | 46.5 to 61.8 | 80 | 4.9 to 17.2 s | 6.0 s |
| 3 | 39.5 to 72.3 | 63 | 33.0 to 48.1 | 69 | 4.9 to 39.4 s | 10.1 s |

## Chats at once, 128K tokens each

| Chats | Code: each, tok/s | all | Prose: each, tok/s | all | First tokens after | Longest pause in an answer |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 118.7 | 119 | 107.2 | 107 | 19.3 to 19.4 s | 0.1 s |
| 2 | 36.9 to 119.5 | 46 | 31.8 to 102.0 | 46 | 24.6 to 61.5 s | 2.9 s |
| 3 | 43.8 to 108.2 | 38 | 27.0 to 102.5 | 38 | 26.0 to 97.5 s | 3.0 s |

## One chat writes while another's prompt of 128K tokens is read

| Read in | alone | The other chat writes before, tok/s | during the read | Longest pause in it |
|---|---:|---:|---:|---:|
| 45.0 s | 19.1 s | 87.0 | 20.2 | 3.1 s |

## Full chats, sent in the same moment

| Chats at once | Tokens each | All read after | Reading in sum, tok/s | Hidden lines named, in each |
|---|---:|---:|---:|---:|
| 3 | 522,900 | 279.4 s | 5,614 | 3 of 3 |

Each chat has three lines hidden in its text and is asked for them.

## At temperature 1

The same prompts, their answers sampled. The time to read a prompt does not depend on the temperature.

| Text | Prompts | Writing, tok/s (median) | lowest to highest | Tokens a round | One round, ms | Experts a round not on the cards |
|---|---:|---:|---:|---:|---:|---:|
| Code | 6 | 135.8 | 126.9 to 145.8 | 3.69 | 27.4 | 75 of 714 |
| Prose | 24 | 118.2 | 96.5 to 131.2 | 1.72 | 14.7 | 17 of 405 |
| Reasoning | 12 | 131.3 | 120.8 to 144.4 | 2.54 | 19.2 | 36 of 540 |
| Legal | 18 | 112.1 | 91.8 to 174.9 | 2.24 | 19.2 | 35 of 486 |

| Prompt | Reading, tok/s | First token after | Writing code, tok/s | Writing prose, tok/s | Writing legal, tok/s |
|---|---:|---:|---:|---:|---:|
| 1K | 603 | 1.55 to 1.69 s | 145.5 | 109.4 | 106.7 |
| 32K | 6,202 | 5.0 to 5.7 s | 114.5 | 108.7 | 99.9 |
| 128K | 6,854 | 18.9 to 19.3 s | 111.5 | 106.5 | 117.0 |

## Memory

| Memory while the server runs |  |
|---|---:|
| Each card, of 32,768 MiB | 32,218 MiB |
| Host memory | 1007 GiB |
| of it shared (the experts are in it) | 272 GiB |
