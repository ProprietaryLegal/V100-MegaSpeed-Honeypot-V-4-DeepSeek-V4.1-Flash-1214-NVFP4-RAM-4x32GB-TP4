# Not published

Nothing here is needed to build, start or use the server: that is all in the repository ([RUNNING.md](RUNNING.md)). This page lists what else we have around the build and why it is not here.

- **The inputs our kernel tests ran on**: rows of public texts, captured in a server of ours. The tests that need them are left out, or skip when the inputs are not there; what they showed is in [docs/design.md](docs/design.md).
- **The simulator of the rule that keeps experts on the cards**, with the routes it ran on. Its results are in [docs/design.md](docs/design.md) and [docs/tried.md](docs/tried.md).
- **The closeness test**: it compares with saved scores of a run of ours on processors, with DeepSeek's exact experts and dense matrices. Method and results are in the README.
- **Compiled libraries**: `scripts/build.sh` builds them.
