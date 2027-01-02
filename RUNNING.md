# Running it

Before the December 30, 2026 fix, slow Engram reads could trip a 60-second timer and stop the server with Xid 43.
Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh` to update. *(tested the upgrade and slow reads on NVMe, no repeat on a hard drive)*

“Timed out waiting for a reply” means a step exceeded the server’s limit (900 seconds, `config/engine.env`). Move the model to an NVMe drive or increase `VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS` there.

Everything the server needs is in this repository or is fetched by its scripts from a public address, with a fixed version and a checksum. Work in
a folder of the clone; nothing is installed outside it except the Ubuntu packages of step 1. While it runs, 260 GiB of experts lie in `/dev/shm`.

```sh
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4 honeypot-v-4
cd honeypot-v-4
sudo apt-get install -y $(cat config/apt-packages.txt)
cp config/settings.env.example config/settings.env     # folders, port, cards: change what you need
scripts/install.sh                                     # every step below, one after the other, to an answering server
```

`install.sh` can be stopped at any time and started again, with `--convert` if you began with it; a finished step is not done twice. A download that breaks off now and then can be left to itself:
`until scripts/model.sh; do sleep 60; done`, with `--convert` the same with `scripts/weights.sh`. `scripts/install.sh --convert` makes the model from the original checkpoint instead of downloading it ready. The same by hand:

| Step | What it does | Needs |
|---|---|---|
| `scripts/check.sh` | says what this machine has and what is missing: programs, driver, cards and their NVLink board, processor, memory, drive. Changes nothing | |
| `scripts/toolchain.sh` | NVIDIA's compiler, CUDA 12.8, 12.6 and 12.4, from NVIDIA's archives into the build folder. No root | 1.9 GB download |
| `scripts/build.sh` | the Python environment (every package by hash), the engine from [`engine/src`](engine/src), the processor's program `v41ram`, the kernel libraries | 5 GB download, 4 GB of memory for each of `JOBS` compilers, no card |
| `scripts/model.sh` | the converted model from [our page](https://huggingface.co/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4), every file checked against `config/model.txt` | 422 GB download, no card |
| or `scripts/weights.sh` | the checkpoint, [LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) at `cfb4d6fa`, every file checked | 429 GB download |
| and `scripts/convert.sh` | the same files made from it, each checked against the sha256 of the file this build serves | 422 GB, no card |
| `scripts/ram.sh load` | reads all experts into memory and checks each file again; they stay there | 260 GiB in `/dev/shm` |
| `scripts/ram.sh check` | plays the four cards: does this processor compute experts rightly, and how long does one take? About a minute | no card |
| `scripts/start.sh` | starts the processor's program and the server and waits until it answers (loads the experts if they are not in memory); if it was started before, only waits. Ctrl-C while it loads ends it | four free cards |
| `scripts/smoke.sh` | six questions with known answers | |
| `scripts/stop.sh` | ends the server. The experts stay in memory for the next start; `--all` frees it | |

Each script stops with one plain line if something it needs is missing. `scripts/ram.sh status` says what is in memory; `scripts/bench.sh` measures the running server.

## What you need

- **Four Tesla V100-SXM2 with 32 GB** on one NVLink board, all six pairs linked. Cooling that holds every card under load.
- **Linux on x86_64.** The build was tried on Ubuntu 24.04.
- **An NVIDIA driver from 550 to 580**, with its proprietary kernel modules (Ubuntu: `nvidia-driver-580`); the open ones (`nvidia-driver-580-open`) do not know the V100. 580 is the last series
  that supports it; the build runs on 580.159.03. No CUDA has to be installed.
- **Memory.** 260 GiB for the experts and about 48 free for the server. With 103 more the Engram table stays in memory too (Linux keeps it there by itself as a file it has read); with less it is read from the drive, a few
  rows a round and thousands for a long prompt.
- **Room in `/dev/shm`.** The experts lie in a folder there (`RAM_DIR`), because several programs share them. Linux gives `/dev/shm` half of the memory, 252 GiB on a machine with 512: not enough. Until the next boot
  `sudo mount -o remount,size=280G /dev/shm`; for good, this line in `/etc/fstab`:

  ```
  tmpfs  /dev/shm  tmpfs  defaults,size=280G  0  0
  ```

  It is a limit, not a reservation: memory is used only when something lies there. In a Docker container: `--shm-size=280g --cap-add SYS_NICE`; without the second the program may not choose in which half of the memory an expert lies, and says so.
- **Processor**: AVX2, FMA and F16C (Intel from 2013, AMD from 2017), eight cores or more, hyper-threads not counted: four drive the cards, the others compute experts. More on that: [docs/other-machines.md](docs/other-machines.md).
- **Drive**: 30 GB for the build, 422 GB for the converted model. With `--convert` 429 GB more for the checkpoint, which can be deleted after the conversion. The converted model has to lie on an SSD, best an NVMe: the first start
  reads 289 GB of it, and a prompt reads the Engram tables a row at a time. Before this fix, our server on a hard drive answered short questions and ended at the first long prompt.
  `scripts/check.sh` asks Linux what the drive is. In a virtual machine and behind some RAID controllers an SSD can pass for a hard drive: `MODEL_ON_SSD=1 scripts/install.sh` goes on.

## Settings

[`config/settings.env`](config/settings.env.example) holds what differs from machine to machine: folders, address, port, the cards, the memory limit of a card, the processor's threads, the
number of compilers. The two other files are the build itself and normally stay as they are:

- [`config/serve.yaml.in`](config/serve.yaml.in): one stage of four cards, three requests at once, 524,288 tokens of context each, up to 16 pictures a request, DSpark with five guesses, thinking
  on unless a request says `"chat_template_kwargs": {"thinking": false}`.
- [`config/engine.env`](config/engine.env): the engine's switches, each explained in [docs/switches.md](docs/switches.md).

The server listens on 127.0.0.1 and has no password. Put something in front of it before you open it to others.

What the server learns stays yours: which experts your chats use is kept in `STATE_DIR` for the next start, on your machine, readable by you alone. Delete it whenever you like.

## The cards

`scripts/cards.py` finds the board by its NVLink connections and prints the four cards in bus order; `CARDS=` in the settings overrides it. The order only says which card holds which
quarter of the model. Power and clocks are yours to set; what ours were set to stands above [the tables](docs/details.md#speed). `CARD_LIMIT_MIB` is what one card may hold. Everything the model and the chats leave under it holds experts, so more is faster.

## The conversion

Only with `scripts/install.sh --convert`, or for whoever wants to see how the files are made. `scripts/convert.sh` makes six things from the checkpoint and lays a seventh beside them. No value of the experts, of the Engram tables, of the 8-bit matrices and of the picture reader is rounded (the pack's Engram tables are its
maker's 4-bit form of DeepSeek's):

| File | From | How |
|---|---|---|
| `experts/` | the NVFP4 experts | [`convert/experts.py`](convert/experts.py): the same values with one power of two per 32 instead of an FP8 scale per 16; it stops at the first block that has no exact form |
| `engram.bin` | the two Engram tables | [`convert/engram.py`](convert/engram.py): codes and scales side by side in rows of 144 bytes |
| `DeepSeek-V4.1-Flash-1214-dense8.safetensors` | six matrices of every layer: `wq_b`, `wo_a`, `wo_b` of the attention, `w1`, `w2`, `w3` of the shared expert | [`convert/dense8.py`](convert/dense8.py): DeepSeek's own bytes, FP8 with one power of two per 32 x 32, copied; the server compares their checksums at every start |
| `DeepSeek-V4.1-Flash-1214-vision.safetensors` | the picture reader, and what the router adds for the tokens of a picture | [`convert/vision.py`](convert/vision.py): 309 tensors, copied |
| `dense.gguf` | every other weight | [`convert/dense.py`](convert/dense.py): Q8_0 and Q5_K by ggml's own quantizer, the rest exact. It holds the six matrices too, in 5 bits; the server passes over them |
| `drafter/` | the DSpark drafter | [`convert/drafter.py`](convert/drafter.py): its shards as they are, with a configuration of their own |
| `coarse-head/` | a table of 55 MB that `scripts/weights.sh` fetches from our model page | as it is. It ranks the words of a guess, and only the leaders get their exact score from the drafter's output head. It was made from that head and public texts, and changes how many guesses are kept, not the probabilities of the text. Not used since 2026-12-29: the extra rounds cost more time than it saved ([CHANGELOG](CHANGELOG.md)) |

The tokenizer, the names and shapes in `dense.gguf` and four small integer tables come from a published GGUF of the model's sister release. They are in this repository (`config/template.gguf.xz`), without any weight.

## If something goes wrong

If a kernel fails to build, gives wrong answers or runs slowly, see [LLM-README.md](LLM-README.md).

- `build/logs/` holds the log of each build step, `build/run/server.log` the server's, `build/run/v41ram.log` the processor's program's.
- "the experts need 260 GiB in /dev/shm": see above, Room in `/dev/shm`.
- A start that ends with "out of memory" on a card: something else uses that card, or `CARD_LIMIT_MIB` is higher than your driver leaves free.
- A build that was stopped goes on where it was. After a `git pull`: `scripts/stop.sh`, then `scripts/install.sh`; it builds what changed. To start over, delete `build/venv` for the Python packages,
  `build/engine` and `build/wheel` for the engine, `build/bin` for the processor's program, `build/kernels` for the kernel libraries, and run `scripts/build.sh`.
- The memory is still in use after everything has stopped: `scripts/ram.sh status`, then `scripts/ram.sh free`.
- Answers are right but slow: `scripts/ram.sh check` says how long an expert takes on your processor (0.34 ms on ours), `scripts/check.sh` how fast memory reaches the cards; [docs/other-machines.md](docs/other-machines.md) says what sets the speed.
