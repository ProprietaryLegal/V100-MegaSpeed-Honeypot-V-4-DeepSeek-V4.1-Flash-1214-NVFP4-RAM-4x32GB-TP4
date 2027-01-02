# V100 Megaspeed Honeypot V-4: DeepSeek V4.1 Flash on four V100s and memory

![V100 Megaspeed Honeypot V-4, DeepSeek V4.1 Flash on four V100s: it reads a 128K prompt at 6,804 tokens a second, writes 133 on code after a short prompt, holds three chats of 523K tokens and begins to answer a short question after 0.33 seconds](docs/img/banner.png)

Built by **Nick Mermiges, Esq.**, founder of [PLI Labs](https://proprietarylegal.ai/labs.html) · [proprietarylegal.ai](https://proprietarylegal.ai)

DeepSeek-V4.1-Flash-1214 on one board of four used Tesla V100s, with no expert left out and none quantized further. The 15,360 routed experts take 260 GiB at the 4 bits DeepSeek published, twice what four cards hold. So the computer's memory keeps them all and the cards two fifths of them, those the chat asks for; the processor computes the others. Three chats of up to 524,288 tokens, pictures, DeepSeek's drafter, the OpenAI and Anthropic APIs.

## Run it

```sh
sudo apt-get update && sudo apt-get install -y git      # Ubuntu 24.04
git clone https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4 honeypot-v-4
cd honeypot-v-4
sudo apt-get install -y $(cat config/apt-packages.txt)
scripts/install.sh      # check, compiler, server, model, start, smoke test
```

It builds the server with its kernels, downloads the converted model (422 GB), checks every file, starts and asks itself six questions.

<a id="what-it-needs"></a>You need four V100-SXM2 32 GB on one NVLink board, 308 GiB of memory (411 is better), a processor with AVX2 and eight cores or more, 455 GB on an SSD, best an NVMe, and an NVIDIA driver from 550 to 580. [All it needs](docs/details.md#what-it-needs) · [Each step, settings, and what to do when something fails](RUNNING.md)

## Speed

| Prompt | Reads | Writes code | Writes prose | First word after |
|---|---:|---:|---:|---:|
| 1K | 581 | 123 | 113 | 1.6 to 1.8 s |
| 32K | 6,378 | 127 | 101 | 5.0 to 5.2 s |
| 128K | 6,804 | 108 | 107 | 19.1 to 19.5 s |
| 256K | 6,920 | 125 | 102 | 37.5 to 38.1 s |

Tokens a second, one chat, temperature 0, 200 W a card, December 26, 2026. In a chat of 128K tokens the next short question gets its first word after 0.33 s. [Every figure, and how it was measured](docs/details.md#speed).

<a id="how-far-from-the-original"></a>It puts the same word first as a run with DeepSeek's exact experts and dense matrices 96.3 times in 100. [How that was measured](docs/details.md#how-far-from-the-original).

## Good to know

- **Installed before January 2, 2027?** Run `git pull`, `scripts/stop.sh`, then `scripts/install.sh`. It brings pictures (1 GB more) and the fix of December 30: a long prompt could stop the server when the drive was slow.
- **Pictures** are read on the processor, up to 16 a request. The first word about a large one comes after 35 to 58 s, and other chats wait meanwhile; the next question about it takes half a second. [More](docs/details.md#pictures).
- Chats at once share the speed of one and write in turns, so an answer can pause for seconds.
- The first start reads 289 GB of experts into memory. They stay there until `scripts/stop.sh --all`.
- A bare "Hi" without a system prompt is now and then answered in Chinese, a habit of the model.
- Not tried: the server on any other machine, hours of use by several people. [What was tested](docs/details.md#run-it).

## More

[Details](docs/details.md) · [Every table](docs/speed.md) · [Design](docs/design.md) · [Other machines](docs/other-machines.md) · [What did not make it](docs/tried.md) · [Every switch](docs/switches.md) · [Porting a kernel](LLM-README.md) · [Changes](CHANGELOG.md)

DeepSeek on more cards: [V-8 FP](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-FP-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-8x32GB-PP2xTP4) and [V-8](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4) on eight, [V-12](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-12-DeepSeek-V4.1-Flash-1214-NVFP4-12x32GB-PP3xTP4) on twelve.

## Work with PLI Labs

[PLI Labs](https://proprietarylegal.ai/labs.html) is the open research arm of Proprietary Legal Intelligence, which builds
AI around an organization's own work product and runs it privately on hardware it owns. For private, on-prem LLM
serving of your own, from the hardware to the measured stack: [proprietarylegal.ai](https://proprietarylegal.ai).

## Credits and licence

The server is PLI Labs' copy of [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6) by 1CatAI, the fork of [vLLM](https://github.com/vllm-project/vllm) for these cards, with kernels and changes of our own; its whole source is in [`engine/src`](engine/src). It keeps the licence of both (Apache-2.0), and parts of it have their own ([engine/NOTICE](engine/NOTICE), [LICENSES](LICENSES)); original documentation and code are [Apache-2.0](LICENSE) too ([NOTICE](NOTICE)). Thanks to DeepSeek, LibertAIDAI, 1CatAI and all who wrote its server for these cards, Dennis Vertzyas ([v100-skinny](https://github.com/dnv2003/v100-skinny)), ISTA-DASLab, ggml, OpenMMLab and the vLLM project. Every source: [CREDITS.md](CREDITS.md).
