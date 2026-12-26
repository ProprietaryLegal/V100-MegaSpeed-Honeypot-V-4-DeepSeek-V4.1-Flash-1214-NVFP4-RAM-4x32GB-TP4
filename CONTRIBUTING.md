# Contributing

Bug reports, measurements on other V100 hosts, corrections to our numbers or credits, and pull requests are all welcome.

## Reporting a bug

Open an issue here. Include the output of `scripts/check.sh`, the commit you cloned, what you changed in `config/`, the lines of `build/run/server.log`, `build/run/v41ram.log` (or of the log in
`build/logs/`) around the failure, and your GPU, clock and power settings.
Please remove addresses, host names and anything from your prompts that you would not post publicly.

Problems in the underlying engine belong upstream: [1CatAI/1Cat-vLLM](https://github.com/1CatAI/1Cat-vLLM).

## Reporting a measurement

`scripts/bench.sh` writes one file of numbers without any text. Post it as it is, with your memory (how many modules, which speed) and what else ran on the machine: the tables of two machines can then be laid side by side.
Never post a list of experts or routes from your own traffic: it says something about what you wrote.

A number goes into the README or `docs/` only if it is measured, with its date and conditions, or labelled ESTIMATED with the arithmetic shown.

## Pull requests

- One change per pull request, with the reason in the description.
- A change that affects serving needs a before-and-after on V100 hardware, or a clear statement that it has none yet; we can run it on ours.
- Keep the licence and headers of any file you modify; change the engine in `engine/src` and kernels in `kernels/`; add new sources to [CREDITS.md](CREDITS.md) and [NOTICE](NOTICE).
- Do not add prompts, outputs, logs, tallies or caches from real use.

By contributing you agree that your contribution is licensed under Apache-2.0, like the rest of the original code.
