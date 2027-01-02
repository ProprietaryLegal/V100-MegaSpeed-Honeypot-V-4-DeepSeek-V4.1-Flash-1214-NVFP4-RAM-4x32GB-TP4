# Changes

## 2027-01-02 · Pictures, by jkyamog

The server reads pictures, up to 16 a request, over the OpenAI and the Anthropic API. [jkyamog](https://github.com/jkyamog) wrote it ([#3](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/pull/3)). DeepSeek's own picture reader runs on the
processor, so it takes no card memory, and text is as fast as before. On top of it the reader now uses every core and a faster way through its attention: on twelve cores the largest picture takes 34 seconds to read instead of 118.

It got 44 of 45 questions about pictures right. The first word about a large picture comes after 35 to 58 seconds, and the other chats wait meanwhile: [what it reads, and how fast](docs/details.md#pictures).

To pick it up: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. It downloads one more file, 1 GB.

## 2027-01-01 · A shorter front page

The front page says what the build is, how to run it and how fast it is. Everything else of it, in the same words, is in [docs/details.md](docs/details.md). `tools/speed_tables.py` writes its tables there. The server, its kernels and the scripts are the ones of December 30.

## 2026-12-30 · Slow Engram reads

A slow Engram read could stop the cards with Xid 43 after 60 seconds, so the cards now wait beyond the server’s step limit.
Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh` to update. *(tested the upgrade and slow reads on NVMe, no repeat on a hard drive)*

## 2026-12-29: a model folder with links

`scripts/model.sh` put a file that was not the published one aside as `.bad`, also when a link in the model folder led to it. Another build that was using the file no longer found it.
Now such a file stays as it is, and the script says where the link leads.

## 2026-12-29: no endless wait behind clients that never pause

- **A long prompt beside clients that never pause.** Every newcomer went first, so a long prompt could wait as long as the others went on. Now it lets three newcomers pass, as many as there are chats at
  once. After that one piece of it is read before each further newcomer.
- **Structured output.** Such an answer is still written with no other chat beside it, but now it takes its turn. Before, it went ahead of all who had come earlier, and an ordinary chat waited for as long as such
  requests kept coming.

The speeds stand: up to three chats that start together are read in the same order as before (300 random courses, 18,705 steps, not one different). Run on four cards as well: beside two
clients that never paused, a prompt of 70,000 words, an ordinary chat and a request for JSON were each answered while the two went on.

To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. The model files are the same.

## 2026-12-29: a card that stands still

When one card stood still for more than two minutes and then went on, a few wrong words could go out before the server stopped. Now no card goes on without the numbers it waits for,
and no wrong word goes out. The server goes on when the card does, or it ends with an error, as before: after five minutes at the latest, in the middle of a round or of a prompt after ten to thirty seconds,
for there the others also wait for the processor, and that waits for all four. Run on four cards as well: one worker stood still for 150 seconds in the middle of an answer, and the answer went on with the
right words.

To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. The model files are the same.

## 2026-12-29: tool calls with slightly wrong tags

- **Tool calls.** A call whose tags the model wrote slightly wrong came back as text or unfinished, and words behind it could be missing. Now the call arrives, and no word is lost. A call that was
  cut off, only quoted in the text, or meant for a tool the request did not offer stays text and is not taken for a real one. Normal calls come as before. Left: a correct call behind a
  broken one in the same block comes as text.
- **A chat with only a system message** gets the header the model expects.
- **A model that lost a file.** `scripts/start.sh` names the file and `scripts/model.sh` fetches it again. Before, `model.sh` still called the model ready.

To pick up the change: `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. It puts the engine together again and builds the kernel libraries anew. The model files are the same.

## 2026-12-29: the converted model, ready to download

`scripts/install.sh` now downloads the 421 GB the server reads from our Hugging Face page and checks every file, so an install needs neither the 429 GB checkpoint nor the
conversion. `scripts/install.sh --convert` makes the same files from the checkpoint, as before. A model that is converted already stays as it is. If you have
begun with the checkpoint, go on with `scripts/install.sh --convert`.

`scripts/check.sh` says now when the model would lie on a hard drive: it needs an SSD, because a prompt reads the Engram tables a row at a time. A downloaded file gets its name only when its checksum
was right.

## 2026-12-29: the coarse head is off

`VLLM_V41_GUESS6` is no longer set. In the kernel test it makes a writing round 0.06 ms shorter, but fewer of its guesses are kept: for the same words the server took 1.74 % more rounds (standard error
0.41; 104 greedy answers, two starts with it and two without, compared as far as the answers agree, on average their first 38 of 300 tokens). Worked out from the rounds, one chat writes about 1 % faster
without it. The clock does not show that: the two starts with it were even slightly faster, 111.3 and 112.2 tokens a second against 111.0 and 111.4, within what two equal starts differ by (up to 0.78 %).
The speeds in the README were measured with it on. The kernel and its file stay in the package.
To pick up the change: `git pull`, then `scripts/stop.sh` and `scripts/start.sh`.

## 2026-12-28: new name

This build is now the **V100 Megaspeed Honeypot V-4**; the number is the number of cards. It was called Volta 4X AmPLIfy. GitHub leads old links and old clones to the new address; the code and the settings are the same.
Its page on Hugging Face has the new name too.

## 2026-12-27: the conversion works again

`scripts/convert.sh` read 6 MB of names, shapes and tables from a model page whose publisher replaced the files on December 27, so a new install stopped there.
They are now in this repository. The converted files are the same, byte for byte. Reported by u/Realistic_Gap_5871.

## First release

DeepSeek-V4.1-Flash-1214 on four V100-SXM2 32 GB: every routed expert in host memory at DeepSeek's own 4 bits, two fifths of them on the cards too, the rest computed by the processor;
the six large dense matrices of every layer in DeepSeek's own 8 bits.
