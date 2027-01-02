# Credits

V100 Megaspeed Honeypot V-4 for DeepSeek is PLI Labs' work: the store of all experts in host memory in the cards' own order, the processor's kernel and the words between it and the cards, the pool of places on the cards and the rule that fills it,
the reading of long prompts beside it, most SM70 kernels of a round and of a prompt, the converter, the scripts and the measurements. It stands on the projects below. If we have missed or
misdescribed anyone's contribution, open an issue and it will be corrected.

## Model and weights

- **DeepSeek** ([deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) @ `8108c1f4`, MIT): the model, its MXFP4 experts and FP8 dense matrices, the DSpark drafter, the Engram design, the shortlist rule of the later index layers
  (`VLLM_V41_INDEX_BLOCKS`; idea), the reference encoder, carried in the engine as `vllm/third_party/deepseek_v41`, and the picture reader, whose arithmetic `vllm/models/deepseek_v41/vision.py` follows.
- **LibertAIDAI** ([LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4](https://huggingface.co/LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4) @ `cfb4d6fa`): the NVFP4 pack from which every weight here is converted or copied, with its 4-bit Engram tables.
- **ggml** (in [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) @ `1acee6bf`, MIT): its quantizer makes the dense GGUF; fetched and built by `scripts/convert.sh`.
- **ISTA-DASLab** ([DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF) @ `ad1e8991`, MIT): the tensor names, shapes and types and four integer Engram tables that the
  dense GGUF takes over. They are in `config/template.gguf.xz`, because the publisher has since replaced that revision. No weight of it is in this build.

## Engine and kernels

- **jkyamog** ([#3](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-4-DeepSeek-V4.1-Flash-1214-NVFP4-RAM-4x32GB-TP4/pull/3)): pictures. DeepSeek's picture reader on the processor, its converter, the way of a picture's tokens through the router, several pictures a request, and the tests.
- **1CatAI** ([1CatAI/1Cat-vLLM](https://github.com/1CatAI/1CatRT/tree/release/v1.6), Apache-2.0; since December 2026 the project's repository is named 1CatRT): the SM70 vLLM fork this engine is a copy of, from before 2026-12-20.
  - **yangzhuxinyzx**: [#1277](https://github.com/1CatAI/1CatRT/pull/1277), DeepSeek-V4.1-Flash on four V100: the package this engine's V4.1 path descends from (its cuts into stages follow our own
    [#1031](https://github.com/1CatAI/1CatRT/pull/1031)); [#1295](https://github.com/1CatAI/1CatRT/pull/1295) on the size of prompt blocks; [#1588](https://github.com/1CatAI/1CatRT/pull/1588), whose
    register-resident mHC kernel ours is adapted from.
  - **Peuqui**: [#742](https://github.com/1CatAI/1CatRT/pull/742), the `sm70_skinny` QPN MoE backend for NVFP4 and MXFP4; [#1282](https://github.com/1CatAI/1CatRT/pull/1282) and
    [#1280](https://github.com/1CatAI/1CatRT/pull/1280), prompt-read work; [#2063](https://github.com/1CatAI/1CatRT/pull/2063), the idea of tensor cores for block FP8 from two rows on, used in the drafter's kernels (no code copied); [#1263](https://github.com/1CatAI/1CatRT/pull/1263)
    and [#1294](https://github.com/1CatAI/1CatRT/pull/1294), whose changes to the runner ours follow.
  - **squibloads**: [#1341](https://github.com/1CatAI/1CatRT/issues/1341) and [#1342](https://github.com/1CatAI/1CatRT/issues/1342), the report of stale rows after a follow-up, which our engine repairs, and the proposal our Engram reader is adapted from.
  - **publee**: [#625](https://github.com/1CatAI/1CatRT/pull/625), the guard that counts no token outside the vocabulary as accepted.
  - 1CatRT after its change of licence (MITNC-1.0): ideas only, no code. [#2144](https://github.com/1CatAI/1CatRT/pull/2144) and [#2180](https://github.com/1CatAI/1CatRT/pull/2180) (Jozkah) in `exl3_panel.cu`, which this build does not
    compile; the fault described in [#2105](https://github.com/1CatAI/1CatRT/pull/2105), which a test of ours asks of our own store.
  - **kezboard233**: [#1157](https://github.com/1CatAI/1CatRT/pull/1157), the native block-scale QPN8 GEMM, read for the kernel research.
  - The engine's push all-reduce (`custom_all_reduce.cuh`): the flag and fence order our exchange kernels follow.
  - The authors of the pull requests in the engine's patch series: see the
    [credits of Volta sPLIt](https://github.com/ProprietaryLegal/V100-MegaSpeed-Honeypot-V-8-DeepSeek-V4.1-Flash-1214-EXL3-8x32GB-PP2xTP4/blob/volta-split-1017/CREDITS.md).
- **Dennis Vertzyas** ([dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny), MIT kernels, Apache-2.0 fork patches): the QPN W4A16 kernels and their prepack, whose order the experts in memory have too, and the Volta bandwidth findings.
- **potatoesndbacon** ([maya-volta-deepseek](https://github.com/potatoesndbacon/maya-volta-deepseek), MIT): a four-card build whose processor computes experts as well (2-bit there), and the idea of one kernel for a push sum and the mHC step after it. Own code here.
- **philbert440** ([deepseek-v4.1-v100](https://github.com/philbert440/deepseek-v4.1-v100), Apache-2.0): the fused attention kernel for prompts (`kernels/sparse_prefill`), with changes; the Volta EXL3 kernels that `exl3_*.cu` in the engine
  derive from (also [1Cat-vLLM #1102](https://github.com/1CatAI/1CatRT/pull/1102)), not compiled here.
- **turboderp** ([exllamav3](https://github.com/turboderp-org/exllamav3), MIT): the EXL3 format those files read.
- **kklouzal** ([TensorFold](https://github.com/kklouzal/TensorFold), branch python-0.6, Apache-2.0): an open record of what was tried with this model on V100s, failures included; above all, that a kernel stays in the cards' cache only
  if every large weight is read so that it leaves first. Two small parts of the engine are ports of it, named in [engine/NOTICE](engine/NOTICE).
- **SGLang** ([sgl-project/sglang #58929](https://github.com/sgl-project/sglang/pull/58929)), by way of ashhart/TensorFold (Apache-2.0): the list of the experts that belong to a text's first token, and the cure for short prompts that rests on it.
- **OpenMMLab**: the TurboMind dense multiply library of lmdeploy (Apache-2.0), carried in the engine under `csrc/sm70_turbomind/lmdeploy/`.
- **vLLM** ([vllm-project/vllm](https://github.com/vllm-project/vllm), Apache-2.0): the serving engine underneath. The detokenizer's tail is [#67153](https://github.com/vllm-project/vllm/pull/67153) with the docstring of
  [#68780](https://github.com/vllm-project/vllm/pull/68780), as carried to 1Cat-vLLM in [#1824](https://github.com/1CatAI/1CatRT/pull/1824).
  The repaired reader of tool calls takes over ideas and cases from [#73873](https://github.com/vllm-project/vllm/pull/73873), [#77958](https://github.com/vllm-project/vllm/pull/77958), [#71698](https://github.com/vllm-project/vllm/pull/71698) and [#52645](https://github.com/vllm-project/vllm/pull/52645); the header for a chat with only a system message follows [#77451](https://github.com/vllm-project/vllm/pull/77451).
- **NVIDIA**: the CUDA toolkit, CUTLASS (BSD-3-Clause) and NCCL; the order in which NCCL adds is reproduced by one of our sums, no NCCL code is copied.
- The rule by which a sampled guess is kept: speculative sampling, Leviathan et al. ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192)) and Chen et al. ([arXiv 2302.01318](https://arxiv.org/abs/2302.01318)); the rule by which the five guesses of a round are judged
  together (`VLLM_V41_BLOCK_CHECK`): block verification, Sun et al. ([arXiv 2403.10444](https://arxiv.org/abs/2403.10444)). The kernels are our own.

The licence of every part of the engine: [engine/NOTICE](engine/NOTICE) and [engine/LICENSES](engine/LICENSES).

## Texts of the bench

- Herman Melville, *Moby-Dick; or, The Whale* (1851), and title 28 of the United States Code (U.S. Government Publishing Office): both in the public domain. [tools/texts](tools/texts/README.md) says where the files come from.
