# The engine

[`src/`](src) is the whole engine that serves: [1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6) at the merge of
[#1277](https://github.com/1CatAI/1CatRT/pull/1277) (`899e9ed`, 2026-10-27) with the changes of PLI Labs' builds. `scripts/build.sh` compiles it; nothing has to be applied to it. Upstream's tests,
documentation and continuous-integration files that this build does not use are left out. Comment lines that named private hosts, folders or working records were reworded.
The compiled kernel libraries it loads are built by [`../kernels/build.py`](../kernels/build.py), from the sources there and in [`src/csrc`](src/csrc).

What is new for experts in host memory:

| Where | What |
|---|---|
| [`src/csrc/v41ram/mailbox.h`](src/csrc/v41ram/mailbox.h) | what the four cards and the processor's program say to each other, and the order of an expert in memory. Start reading here |
| [`src/csrc/v41ram`](src/csrc/v41ram) `main.cpp`, `store.cpp`, `lane.cpp`, `keeper.cpp` | the program `v41ram`: the store of all experts, the processor's arithmetic, the choice of the experts that lie on the cards |
| [`src/csrc/v41ram`](src/csrc/v41ram) `card.cu`, `prompt.cu` | the cards' side: a round's experts from one pool of places, the asking and the adding; prompts |
| [`src/vllm/model_executor/layers/fused_moe/experts/v41ram`](src/vllm/model_executor/layers/fused_moe/experts/v41ram) | the Python that puts them into the model, off unless `VLLM_V41_RAM_PLACES` is set |

[`src/tests`](src/tests) has the tests of what our builds changed; those of the experts in memory are `tests/v41ram`, `tests/kernels/v41ram` and `tests/models/test_v41_ram_*.py`.

Everything of 1Cat-vLLM in it is from before 2026-12-20 and under Apache-2.0; the parts with a licence of their own are listed in [NOTICE](NOTICE).
