# Port a kernel on the V100 Megaspeed Honeypot V-4 for DeepSeek (four cards)

In the credits below, "the server" is the open server this build's copy began from, and a bare number such as #1588 is a pull request or an issue of it. [CREDITS.md](CREDITS.md) names it and links each one.

## Library index

Find the name in an error or trace.
Follow its link for the reference, build and test.
Jump to [Start here](#start-here), [Build one library](#build-one-library), [Bytes to preserve](#bytes-to-preserve) or [Prove the port](#prove-the-port).
For an isolated RTX 3090 example see [Single-card dense test](#single-card-dense-test).
If `PORT_RUN` is set, the build host has no assigned GPU.
Skip local device queries, machine checks and server runs.
Use only `PORT_RUN` for GPU work.
A short switch name in an entry inherits the `VLLM_V41_` prefix unless the full name is shown.
The compiler column gives the CUDA release for each recipe or the host compiler for CPU code.

### The 68 libraries in kernels/libraries.toml

| Library | Source folder | Compiler | Entry file |
|---|---|---|---|
| [`v41astra_ops`](#v41astra_ops) | `kernels/v41astra/` | 12.8 | `routing.cu` |
| [`v41pf23_layer`](#v41pf23_layer) | `kernels/v41pf23/` | 12.8 | `v41pf23_layer.cu` |
| [`v41pf23_index`](#v41pf23_index) | `kernels/v41pf25/` | 12.8 | `v41pf23_index.cu` |
| [`v41decode_ops`](#v41decode_ops) | `kernels/v41decode/` | 12.8 | `tiles.cu` |
| [`v41retry`](#v41retry) | `kernels/v41retry/` | 12.8 | `retry.cu` |
| [`v41slim`](#v41slim) | `kernels/v41slim/` | 12.8 | `slim.cu` |
| [`v41slima`](#v41slima) | `kernels/v41slim/` | 12.8 | `attend6_c.cu` |
| [`v41slims`](#v41slims) | `kernels/v41slim/` | 12.4 | `slim_settle.cu` |
| [`v41index`](#v41index) | `kernels/v41slim/` | 12.4 | `slim_index.cu` |
| [`v41emc`](#v41emc) | `kernels/v41emc/` | 12.8 | `coupling.cu` |
| [`v41dk23_ops`](#v41dk23_ops) | `engine/src/csrc/v41dk23_ops/` | 12.8 | `dense8.cu` |
| [`v41lk23_exchange`](#v41lk23_exchange) | `kernels/v41lk23/` | 12.8 | `v41lk23_exchange.cu` |
| [`v41_push_hc6_sm70`](#v41_push_hc6_sm70) | `engine/src/csrc/` | 12.8 | `v41_push_hc6.cu` |
| [`v41tiles`](#v41tiles) | `kernels/v41tiles/` | 12.8 | `tiles.cu` |
| [`v41pf20`](#v41pf20) | `kernels/v41pf20/` | 12.8 | `payload.cu` |
| [`v41mhc`](#v41mhc) | `kernels/v41mhc/` | 12.8 | `v41mhc.cu` |
| [`v41lk23_engram`](#v41lk23_engram-and-v41bt23_engram) | `engine/src/csrc/v41lk23/` | g++ | `engram_reader.cpp` |
| [`v41bt23_engram`](#v41lk23_engram-and-v41bt23_engram) | `engine/src/csrc/v41lk23/` | g++ | `engram_reader.cpp` |
| [`v41k`](#v41k) | `kernels/v41k/` | 12.6 | `v41k.cu` |
| [`v41idx`](#v41idx) | `kernels/v41idx/` | 12.8 | `v41idx.cu` |
| [`v41idx3`](#v41idx3) | `kernels/v41idx3/` | 12.6 | `v41idx3.cu` |
| [`v41pidx`](#v41pidx) | `kernels/v41pidx/` | 12.8 | `v41pidx.cu` |
| [`v41draft`](#v41draft) | `kernels/v41draft/` | 12.8 | `v41draft.cu` |
| [`ds41_sparse_prefill`](#ds41_sparse_prefill) | `kernels/sparse_prefill/` | 12.8 | `ds41_sparse_prefill_sm70.cu` |
| [`k2attn`](#k2attn) | `kernels/k2attn/` | 12.6 | `k2_attn.cu` |
| [`k3s4_blas`](#k3s4_blas) | `engine/src/vllm/models/deepseek_v41/` | 12.8 | `s4_blas.cpp` |
| [`v41ask6`](#v41ask6) | `engine/src/csrc/v41ask6/` | 12.4 | `ask6.cu` |
| [`v41keys6`](#v41keys6) | `engine/src/csrc/v41keys6/` | 12.4 | `keys6.cu` |
| [`v41seek6`](#v41seek6) | `engine/src/csrc/v41seek6/` | 12.4 | `seek6.cu` |
| [`v41open6`](#v41open6) | `engine/src/csrc/v41open6/` | 12.4 | `open6.cu` |
| [`v41tail6`](#v41tail6) | `engine/src/csrc/v41tail6/` | 12.4 | `tail6.cu` |
| [`v41unpack16`](#v41unpack16) | `engine/src/csrc/v41unpack16/` | 12.4 | `unpack16.cu` |
| [`v41blocks`](#v41blocks) | `engine/src/csrc/v41blocks/` | 12.8 | `v41blocks.cu` |
| [`v41pf25_attn`](#v41pf25_attn) | `kernels/v41pf25/` | 12.4 | `attn.cu` |
| [`v41pf25_norm`](#v41pf25_norm) | `kernels/v41pf25/` | 12.4 | `norm.cu` |
| [`v41pf25_rows`](#v41pf25_rows) | `kernels/v41pf25/` | 12.4 | `rows.cu` |
| [`v41unit6`](#v41unit6) | `engine/src/csrc/v41unit6/` | 12.4 | `engine/src/csrc/v41late6/settle.cu` |
| [`v41best6`](#v41best6) | `engine/src/csrc/v41best6/` | 12.4 | `best6.cu` |
| [`v41lean6`](#v41lean6) | `engine/src/csrc/v41lean6/` | 12.4 | `lean6.cu` |
| [`v41near6`](#v41near6) | `engine/src/csrc/v41near6/` | 12.4 | `near6.cu` |
| [`v41wide6`](#v41wide6) | `engine/src/csrc/v41wide6/` | 12.4 | `wide6.cu` |
| [`v41wide6_ahead`](#v41wide6_ahead) | `engine/src/csrc/v41wide6/` | 12.4 | `wide6.cu` |
| [`v41downq`](#v41downq) | `engine/src/csrc/v41downq/` | 12.4 | `downq.cu` |
| [`v41downw`](#v41downw) | `engine/src/csrc/v41downw/` | 12.4 | `downw.cu` |
| [`v41keys`](#v41keys) | `engine/src/csrc/v41keys/` | 12.4 | `keys.cu` |
| [`v41place`](#v41place) | `engine/src/csrc/v41place/` | 12.4 | `place.cu` |
| [`v41few`](#v41few) | `engine/src/csrc/v41few/` | 12.4 | `few.cu` |
| [`v41winlane`](#v41winlane) | `engine/src/csrc/v41winlane/` | 12.4 | `winlane.cu` |
| [`v41pf25_two`](#v41pf25_two) | `kernels/v41pf25/` | 12.4 | `index_two.cu` |
| [`v41pf25_pack`](#v41pf25_pack) | `kernels/v41pf25/` | 12.4 | `index_packed.cu` |
| [`v41five`](#v41five) | `engine/src/csrc/v41five/` | 12.4 | `five.cu` |
| [`v41guess6`](#v41guess6) | `engine/src/csrc/v41guess6/` | 12.4 | `guess6.cu` |
| [`v41copies`](#v41copies) | `engine/src/csrc/v41copies/` | 12.4 | `copies.cu` |
| [`v41settle5`](#v41settle5) | `engine/src/csrc/v41settle5/` | 12.4 | `settle5.cu` |
| [`v41attend5`](#v41attend5) | `engine/src/csrc/v41attend5/` | 12.4 | `attend5.cu` |
| [`v41draft5`](#v41draft5) | `engine/src/csrc/v41draft5/` | 12.4 | `draft5.cu` |
| [`v41down5`](#v41down5) | `engine/src/csrc/v41down5/` | 12.4 | `down5.cu` |
| [`v41quick6`](#v41quick6-and-v41quick6_ahead) | `engine/src/csrc/v41quick6/` | 12.4 | `quick6.cu` |
| [`v41quick6_ahead`](#v41quick6-and-v41quick6_ahead) | `engine/src/csrc/v41quick6/` | 12.4 | `quick6.cu` |
| [`v41quarter`](#v41quarter) | `engine/src/csrc/v41quarter/` | 12.4 | `quarter.cu` |
| [`v41kept5`](#v41kept5) | `engine/src/csrc/v41kept5/` | 12.8 | `kept5.cu` |
| [`v41ram_room`](#v41ram_room) | `engine/src/csrc/v41ram/` | 12.4 | `room.cu` |
| [`v41ram_card`](#v41ram_card) | `engine/src/csrc/v41ram/` | 12.4 | `card.cu` |
| [`v41ram_prompt`](#v41ram_prompt) | `engine/src/csrc/v41ram/` | 12.4 | `prompt.cu` |
| [`v41ram_mover`](#v41ram_mover) | `engine/src/csrc/v41ram/` | g++ | `mover.cpp` |
| [`v41board`](#v41board) | `engine/src/csrc/v41board/` | 12.4 | `v41board.cu` |
| [`v41lean8`](#v41lean8) | `engine/src/csrc/v41dense8/` | 12.4 | `lean8.cu` |
| [`v41unpack8`](#v41unpack8) | `engine/src/csrc/v41dense8/` | 12.4 | `unpack8.cu` |

### Inside the engine wheel

| Native target | Build |
|---|---|
| [`_C`](#_c) | `wheel_target _C` |
| [`_C_stable_libtorch`](#_c_stable_libtorch) | `wheel_target _C_stable_libtorch` |
| [`_C_gguf`](#_c_gguf) | `wheel_target _C_gguf` |
| [`_moe_C`](#_moe_c) | `wheel_target _moe_C` |
| [`_sm70_sampler_C`](#_sm70_sampler_c) | `wheel_target _sm70_sampler_C` |
| [`_sm70_qsa_indexer_C`](#_sm70_qsa_indexer_c) | `wheel_target _sm70_qsa_indexer_C` |
| [`_sm70_qsa_device_C`](#_sm70_qsa_device_c) | `wheel_target _sm70_qsa_device_C` |
| [`_sm70_router_C`](#_sm70_router_c) | `wheel_target _sm70_router_C` |
| [`_sm70_exact_reduce_C`](#_sm70_exact_reduce_c) | `wheel_target _sm70_exact_reduce_C` |
| [`_gguf_expert_cache_C`](#_gguf_expert_cache_c) | `wheel_target _gguf_expert_cache_C` |
| [`_h3_w8a16_C`](#_h3_w8a16_c) | `wheel_target _h3_w8a16_C` |
| [`_h3_flashinfer_C`](#_h3_flashinfer_c-and-_h3_flashattn_c) | `wheel_target _h3_flashinfer_C` |
| [`_h3_flashattn_C`](#_h3_flashinfer_c-and-_h3_flashattn_c) | `wheel_target _h3_flashattn_C` |
| [`_sm70_sparse_attention_C`](#_sm70_sparse_attention_c) | `wheel_target _sm70_sparse_attention_C` |
| [`_vllm_fa2_C`](#_vllm_fa2_c) | `wheel_target _vllm_fa2_C` |
| [`cumem_allocator`](#cumem_allocator-and-spinloop) | `wheel_target cumem_allocator` |
| [`spinloop`](#cumem_allocator-and-spinloop) | `wheel_target spinloop` |
| [`flash_attn_v100_cuda`](#flash_attn_v100_cuda) | `bundle flash_attn_v100_cuda` |
| [`paged_kv_utils`](#paged_kv_utils) | `bundle paged_kv_utils` |
| [`flash_qla_sm70_gdn_strided`](#flash_qla_sm70_gdn_strided) | `bundle flash_qla_sm70_gdn_strided` |
| [`triton_kernels`](#engine-extensions) | Python package and JIT |
| [`v41ram`](#v41ram) | CPU companion program |

## Start here

Use this page from the repository root in Bash.
Find the failing name in the index, then read just that entry and the proof steps below.
All paths refer to this checkout.
A library may be built and never called by the supplied profile.

For a short context, replace `v41astra_ops` with the library name and read one entry at a time.
Run from the repository root.

```bash
awk -v lib=v41astra_ops '
  /^## /  { emit=0 }
  /^### / { emit=index(" " substr($0,5) " ", " " lib " ") > 0 }
  emit    { print; found=1 }
  END     { if (!found) exit 1 }
' LLM-README.md
```

1. Run `bash scripts/check.sh --quick` to identify machine and package requirements.
   The board check is for this whole server.
   A refusal on a different card still permits a standalone experiment.
   On a supported, idle machine run `bash scripts/check.sh` after installation to check transfers.
2. For a build failure read the earliest compiler error in `build/logs/engine.log` or `build/kernels/NAME/build.log`.
   Replace `build` with `BUILD_DIR` from `config/settings.env`.
   Match the missing file or symbol to `to` or `sources` in [kernels/libraries.toml](kernels/libraries.toml).
   A Torch or C++ ABI error calls for the pinned wheel and compiler before any change to the math.
3. For a wrong result save the failing test name, inputs, expected bytes and actual bytes.
   Run `git grep -n -F 'v41astra_ops' -- kernels engine/src config scripts` with your name in place of `v41astra_ops`.
   Inspect the Python caller and `build/run/server.log` for the effective switch, shape and selected branch.
   For an asynchronous fault repeat the small failing case with `CUDA_LAUNCH_BLOCKING=1` in a fresh process.
   For slow results verify the symbol in a trace and separate cold compilation, waiting for peers and transfers from kernel time.
4. **Switch it off.
   Get the reference right.
   Then rebuild one library.**
   In a disposable copy set the entry's switch in `config/engine.env` and check [scripts/engine_env.sh](scripts/engine_env.sh) for later assignments.
   The launcher clears inherited `VLLM_*` settings.
   A shell export alone can leave the same kernel active.
   Restart the test process and recapture graphs after a change.
   A required library may have no off switch.
   In that case stop before loading it and run the specified reference on saved inputs outside the server.
   A disabled call may still be required to compile and load by `scripts/build.sh` and `scripts/check_engine.py`.
   Keep those checks intact.
   Never disguise a missing object with an empty file.
5. Verify the reference on a known example before using it to judge new code.
   A replacement must satisfy the same argument checks, stream order, workspace lifetime, memory limit and arithmetic.
   The [proof procedure](#prove-the-port) applies to every entry.

## Build one library

On the original target use the Python environment and toolkits prepared by [RUNNING.md](RUNNING.md).
Define `one` once in this shell.
It builds only the named manifest entry and stages its library and any digest in a fresh directory.
It leaves the installed copy alone.

```bash
source scripts/common.sh
one() (
  set -eu
  test "$#" -eq 1
  stage=$(mktemp -d)
  echo "$stage"
  "$PY" -I kernels/build.py --engine engine/src \
    --cuda-12.8 "$CUDA_128" --cuda-12.6 "$CUDA_126" --cuda-12.4 "$CUDA_124" \
    --out "$stage/objects" --site "$stage/site" --bench "$stage/bench" --jobs 1 "$1"
)
```

Look in `$stage/objects/NAME/build.log` and `$stage/objects/NAME/NAME.so` using the directory printed by `one`.
The normal installation uses the manifest's `to` path under site-packages or the build's `bench` directory.
`@engine/` means `engine/src/`.
Other source folders start under `kernels/`.
Let `kernels/build.py` make any headers and provenance files.
Read its `prepare` handlers and digest rules before moving a file.
The builder checks all three toolkits even for one target.
The pinned nvcc versions in `config/toolchain.txt` are 12.8.93, 12.6.85 and 12.4.131.
The wheel uses GCC 14, CUDA 12.8 and Python 3.12 with Torch 2.10.0+cu128.
Separate libraries use GCC 13 and the toolkit in the index.
A compiler change can change register spills and rounding.

For another card, work on a private copy of the recipe.
`git grep -nE 'compute_70|sm_70|TORCH_CUDA_ARCH_LIST|CMAKE_CUDA_ARCHITECTURES' -- kernels/build.py kernels/libraries.toml scripts/build.sh` finds the target settings.
Change the selected recipe's explicit `-gencode` and the builder's default flags and Torch architecture where applicable.
For example, use `arch=compute_86,code=sm_86`, Torch `8.6` and CMake `86` for an RTX 3090.
A Torch setting cannot override an explicit nvcc flag.
Check `nvcc --list-gpu-code` and `python -c 'import torch; print(torch.cuda.get_arch_list())'` before building.
Use the full toolkit for inspection.
The component installer can omit cuobjdump.
Check the result with `cuobjdump --list-elf FILE.so`.
Read the caller's device guard.
A successful isolated launch does not qualify the whole engine.
Measure and prove a separate supported branch before changing any guard.
Keep the original switch, pack reader and refusal of unknown devices.

## What the kernels assume

The served layout is one TP4 stage on one NVLink board, with the routed experts backed by host RAM.
The scheduler budget is 4096 tokens.
A full prompt chunk normally uses 4092 rows.
`VLLM_V41_RAM_SWEEP=8` lets several chunks reuse copied experts in one layer.
Keep the sweep size separate from the row count passed to one kernel.
Check [the switch table](docs/switches.md), [the launcher](scripts/engine_env.sh) and [the design](docs/design.md).
A true setting may be bypassed by a later dispatch such as DENSE8.
For a missing CPU service inspect `build/logs/v41ram.log` and `build/run/v41ram.log` and run `bash scripts/ram.sh check` after setup.

- Warp size is 32.
  A V100-SXM2 here has 80 SMs, 32 GB HBM2 and 6 MB L2.
  Each SM has 65,536 32-bit registers, up to 2,048 resident threads and a combined 128 KiB L1 and shared memory.
  Up to 96 KiB can be shared.
  Opt in above 48 KiB per block and check the target limit.
  A grid of 80 blocks may encode a synchronization assumption.
  Check resident blocks before using any spin barrier.
- On sm_70 tensor cores take FP16.
  These kernels use `mma.sync.m8n8k4` with FP32 or FP16 sums.
  BF16, FP8 and FP4 are not native matrix inputs here.
  Preserve decoded values, scale application, partial sum order and the exact point of each FP16 conversion.
- In December 2026 on one V100-SXM2 32 GB at 1,530 MHz with CUDA 12, consecutive small host launches were 2.1–2.2 µs apart.
  In a recorded graph the gap was about 0.3 µs and a small node about 3 µs.
  These are different measures.
  Remeasure both under the new workload.
  See the [Volta measurements](https://github.com/ProprietaryLegal/pli-volta-builder/blob/main/skills/pli-volta-builder/references/volta-facts.md).
- Read `config/serve.yaml.in` for the actual batch cap and speculative width.
  One verify round has one live token and five guesses.
  Exercise 1 through 6 rows, then the prompt branch.
  A prompt tail, padding rows, multiple requests or a shorter draft can change the path.
  Recalculate memory for weights, scratch, graph pools, KV pages and every active slot before increasing any length.
- Run `nvidia-smi topo -m` and check full messages in both directions.
  The four TP ranks of a stage require direct access in the peer kernels.
  Without NVLink verify peer access independently.
  PCIe alone can make a valid peer kernel lose.
  Without peer access use a supported collective or explicit host staging and an ordered reference reduction.
  Never let one rank skip a barrier.
  Repartitioning needs new weight shards, communication tests and a new sum-order check.

| Target | Change to try and what to keep |
|---|---|
| [sm_70](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html) | Keep the CUDA 12 recipe, FP16 fragments and 32-lane mapping. Recheck spills with `-Xptxas=-v`. |
| [sm_75](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html) | Turing has up to 64 KiB shared per SM. Shrink large tiles. Try `ldmatrix` and `m16n8k8` with a matching lane permutation. Keep FP16. |
| [sm_80](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) | A100 has up to 164 KiB shared per SM. Try asynchronous copies and `m16n8k16`. Compare cuBLASLt at the real row counts. BF16 and TF32 change arithmetic. |
| [sm_86](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) and [sm_89](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html) | Budget at most 99 KiB shared per block. Recount SMs, cache and active warps. Retune small grids separately from prompt tiles. Ada FP8 hardware still needs the right scaling and layout. |
| [sm_90](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) and [newer](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) | Benchmark native attention and GEMM before rewriting. Hopper TMA and warp-group MMA require new descriptors, barriers and tiles. Check the exact target for block-scaled formats, memory limits and toolkit support. Never reinterpret packed bytes as a native format. |

For every target, record the card's actual SM count, L2 size, shared memory, memory capacity and topology.
Retune the split count and thresholds at the serving row counts.
Prefer a stock primitive when it meets the same numerical rule, fits and wins in the complete layer.
See NVIDIA's [PTX instruction reference](https://docs.nvidia.com/cuda/parallel-thread-execution/) for operand and target restrictions.

## Bytes to preserve

There are 40 layers of 384 routed experts with hidden width 5120.
[convert/experts.py](convert/experts.py) reads NVFP4 codes, one E4M3 scale per 16 weights and a tensor FP32 factor.
It requires an exact fold to two E2M1 values per byte and a power-of-two scale per 32 weights.
Do not feed NVFP4 block scales directly to an MXFP4 reader.
Each of four ranks takes 576 intermediate channels of 2304.
The raw 4,700,160-byte record has gate then up, each with `[576,2560]` bytes of codes and `[576,160]` scale bytes.
Down has `[5120,288]` code bytes then `[5120,18]` scale bytes.
Use `engine/src/vllm/model_executor/layers/fused_moe/experts/expert_pack576.py` to check the format and rank.
A padded 640-channel down matrix has different offsets.

In host RAM the record changes to 4,538,368 bytes in the card's permutation.
Read `engine/src/csrc/v41ram/mailbox.h`, `store.cpp` and `scale_word.h` in that folder.
Gate and up codes together precede eight 64-bit scale words per column.
Down codes follow, then one scale word per column.
A word holds the minimum rebased exponent in four low bits and up to 20 three-bit differences starting at bit 4.
Keep the two separate FP32 factors.
Use the actual byte order from `fp4.cuh` and the scale conversion from `scale_word.h`.
Direct access by the CPU and the card must decode the same bytes.

The launcher substitutes `DeepSeek-V4.1-Flash-1214-dense8.safetensors` for the GGUF versions of wq_b, wo_a, wo_b and the three shared-expert matrices.
[convert/dense8.py](convert/dense8.py) gives names and shapes.
`layers.0.attn.wq_b.weight` and `layers.0.attn.wq_b.scale` are a matching pair.
Keep both raw byte tensors.
`v41unpack8` describes their permutation.

For GGUF, unpack the resident planes, not the bytes of the disk block.
Read `engine/src/csrc/sm70_turbomind/ops/gguf_dense_segments_sm70.cuh`.
For each tile of 32 output columns and 128 inputs, four steps each cover 32 inputs.
A 16-byte vector per lane per step carries 32 low nibbles for Q5_K or two such vectors carry 32 signed bytes for Q8.
Q5_K adds a 32-bit high-bit word per lane and step.
A scale word carries an FP16 scale and, for Q5_K, a signed FP16 offset.
Keep the lane permutation, half rounding and output leading dimension in elements.
The drafter's block-FP8 code order is `DENSE_K` in `engine/src/vllm/models/deepseek_v41/draft_pack.py`.
A 32 by 32 block has one unsigned exponent byte.
Its factor is `2^(byte-127)`.
A compatible byte count alone proves nothing.
Decode one real tile independently before testing a multiplication.

## Prove the port

1. Before timing, write down the old path, inputs and acceptance rule.
   Use captured public weights and real layer inputs.
   Save shapes, strides, mask, stream, seed and rank order.
   Verify the reference runs with the candidate disabled.
   Count calls and nonempty outputs.
2. Make a deliberately wrong **scratch build** as specified in the entry.
   Demand a concrete mismatch at a live element or an explicit guard violation.
   A compile error, missing input, skipped path or crash cannot validate this check.
   Keep faulty synchronization out of a live collective.
   Test a wrong contribution in a bounded reference replay.
3. Run the clean build on exactly those inputs.
   For exact results compare the bytes, including signed zeros, with `torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))` after checking shape and dtype.
   For changed arithmetic, fix an absolute and relative bound **before** collecting results against a higher precision calculation.
   Require `abs(new-ref) <= atol + rtol*abs(ref)` element by element and no worse error than the accepted path on the same bank.
   Compare IDs, valid lengths and untouched guards exactly.
   Refuse unexpected NaNs or infinities.
   Test empty work where legal, one row, tails around every tile, full batches, multiple slots and graph replay.
   Check launch return codes and synchronize the test stream before reading results.
4. Run `compute-sanitizer --tool memcheck --error-exitcode 17 python proof.py` on the small reproducer you write.
   Repeat with `racecheck` and `synccheck` where applicable.
   A checker that never saw the kernel is inconclusive.
5. On a supported full test machine rebuild the isolated installation with `bash scripts/build.sh` and use [RUNNING.md](RUNNING.md) to prepare its model.
   Run `bash scripts/start.sh` and `bash scripts/smoke.sh`.
   Confirm the selected branch in the log or a trace.
   Compare the same public prompts, greedy token IDs, scores, long reads, follow-ups and concurrent slots with the reference.
   Hold the cache and routing state fixed.
   Trace a changed decision back to its logits.
   Smoke alone cannot prove parity.
6. Warm both implementations.
   Replay the same complete layer in the same process with CUDA events in old, new, new, old order.
   Include copies, waits and layout conversion.
   Synchronize the end event.
   Record all samples and peak memory.
   Require each paired gain to exceed the old path's own spread.
   Time the server separately at fixed load and clocks.
   If any check cannot run, record precisely which result remains unknown.
   Keep the reference available.

The proof lines below are instructions for a reproducer unless they explicitly name a shipped test.
Historical measurements describe their stated workloads only.
Read [CREDITS.md](CREDITS.md), [NOTICE](NOTICE) and [engine/NOTICE](engine/NOTICE) with each credit.
Preserve the licence texts in the source tree and any redistributed binary.

## Single-card dense test

`v41unpack8` and `v41unpack16` have a plain C interface.
Neither requires a server, NVLink, an installed vLLM nor a full model on the card.
Use CUDA 12.4 nvcc.
Choose one name and the correct target from the repository root.

```bash
name=v41unpack8
arch=86
nv=${NVCC:-nvcc}
tools=$(dirname "$(command -v "$nv")")
case "$name" in
  v41unpack8) src=engine/src/csrc/v41dense8/unpack8.cu
              flags=(-Xptxas=-v,-maxrregcount=128) ;;
  v41unpack16) src=engine/src/csrc/v41unpack16/unpack16.cu
               flags=(-Xptxas=-v --diag-error=940 -Xcompiler=-Werror=return-type -lineinfo) ;;
  *) exit 2 ;;
esac
mkdir -p proof
"$nv" -ccbin=g++-13 -O3 -std=c++17 -shared \
  -Xcompiler=-fPIC,-fvisibility=default -gencode "arch=compute_$arch,code=sm_$arch" \
  "${flags[@]}" "$src" -o "proof/$name.so"
"$tools/cuobjdump" --list-elf "proof/$name.so" | grep -F ".sm_${arch}.cubin"
```

Use a full CUDA toolkit.
The installed sm_70 image can give CUDA error 209 on an RTX 3090.
Build the clean and deliberately broken libraries from this checkout.
Keep temporary files in a new directory.
Leave the installed files alone and avoid recursive cleanup.
Make the negative build from a copy under `proof/` with a different output name.
Write `proof/check.py` using the entry's proof and these calling rules.

- Use `ctypes.CDLL` on the absolute path to the new file.
  The installed bindings enforce sm_70 and hashes.
  Leave them intact.
  Copy the exact ctypes `_Bank` and `_Args` layouts from the entry's Python binding into the test.
  Use 64-bit element counts and two banks, zeroing the unused bank.
  On 64-bit Linux the bank and argument sizes are 24 and 72 bytes for unpack8 and 32 and 96 bytes for unpack16.
  Call `unpack8_launch` or `unpack16_launch` with `[ctypes.POINTER(_Args), ctypes.c_int, ctypes.c_void_p]`, return type `ctypes.c_int`.
  Pass `ctypes.byref(args)`, 4 and `torch.cuda.current_stream().cuda_stream`.
  Keep the tensors alive through synchronization and require a zero launch result.
- Read small real tiles on the CPU from the converted files listed in `config/converted.sha256` under `MODEL_DIR`.
  For FP8, read matching weight and scale slices of `DeepSeek-V4.1-Flash-1214-dense8.safetensors`.
  Load `draft_pack.py` by filename with `runpy.run_path`.
  Before calling `pack_dense8` require `112 <= int(scale.min()) <= int(scale.max()) <= 134` on the uint8 view, as the serving wrapper does.
  Start with `layers.0.attn.wq_b.weight[:32,:64]` and `layers.0.attn.wq_b.scale[:1,:2]`.
  View both as contiguous uint8.
  The pinned file begins that slice with code 0x51 and scale 114, giving 9 times 2 to the power −13.
  For rare scale bytes, try the layer 0 `attn.wq_b` rows 18656 through 18719 with K=1280.
  Also try the layer 39 `ffn.shared_experts.w2` rows 512 through 543 with K=2304.
  Index the scale rows with the output row divided by 32.
  For GGUF, use `dense.gguf`.
  Quantized disk blocks require conversion to the resident planes before launch.
  Use `gguf.GGUFReader` on the CPU.
  The file contains Q5_K `blk.0.attn_q_b.weight` and Q8_0 `blk.0.attn_q_a.weight`.
  Read 32 output rows.
  A 176-byte Q5_K block holds 256 inputs.
  A 34-byte Q8_0 block holds 32.
  For Q5_K the block begins with FP16 d and dmin, 12 bytes of scales and minima, 32 bytes of high bits and 128 bytes of low nibbles.
  Use `gguf.quants.Q4_K.get_scale_min` on the 12 bytes per block to recover eight pairs.
  Read a whole block even if you need only 128 inputs.
  For step s from 0 to 7 and lane j from 0 to 31, take the byte at `48 + 32*(s//2) + j`.
  Use its low nibble on even steps or high nibble on odd steps.
  Add bit s of byte `16+j` as bit 4 of that code.
  Round d times the scale and negative dmin times the minimum separately to half before the final operation.
  For Q8_0 each block begins with its FP16 scale followed by 32 signed bytes.
  At output column zero, rows 0 and 1, check the half bits against the pinned data before repacking.
  Q5_K gives `0x1022` and `0x2142` for codes 15 and 20.
  Rounding the product before the addition would give `0x1020` and `0x2140`.
  Q8_0 gives `0x2880` and `0xa2f2` for signed codes 127 and −49.
  With the Q5_K high bits cleared expect `0xa55e` at [1,0] instead of `0x2142`.
  Without the Q8 sign flip expect `0x8c89` at [0,0] instead of `0x2880`.
  Extract one 128 by 32 tile of logical codes and signed statistics, pack according to the entry and retain the unpermuted values as the oracle.
  For a correctly rounded fused half result, evaluate these small integer products plus offsets in float64 and cast once to half.
  Never use candidate output as the expected data.
- Exercise a single tile and an odd total of tiles split across two banks.
  Use padded rows, poison output bytes, and check the guard regions after synchronizing.
  Compare actual bytes, report the number of elements and save the failing coordinate for each negative control.
  Run `python proof/check.py` on an assigned target only.
  If the machine supplies `PORT_RUN`, do all preparation locally, including extraction of inputs on the CPU.
  Put all runtime files in `proof/` and use `"$PORT_RUN" python proof/check.py` from the root.
  This lets a managed runner stage the directory and select the device.
  It needs only the Python program, the two libraries and small CPU-prepared inputs.
  No local paths to the weights or build environment are required there.
  Pass options after the script name.
  A script can start Compute Sanitizer on the target with `subprocess.run` on a separate child and check its exit code.
  Use a separate process for each image.
  Record the path and digest loaded.
  Check padding after graph replay with fresh poison.
  Check the device name and capability in the test before launching.
  On a shared system never try unassigned cards.

### Isolated RTX 3090 checks

On 26 December 2026 the original `v41unpack8` sm_70 image returned CUDA error 209 on an RTX 3090.
Recompiling the same source for sm_86 with CUDA 12.4 worked.
Ten cases matched all 38,395,904 FP16 words before graph replay, including every finite E4M3FN code and scale bytes 113 through 121.
The halved-weight control failed in all ten cases.
Padding and guards stayed intact.
Memcheck, racecheck and synccheck reported no errors on the five small cases, with two graph replays.

The same RTX 3090 test for `v41unpack16` also gave CUDA error 209 with sm_70.
Recompiling the same source for sm_86 with CUDA 12.4 matched every one of 19,898,368 FP16 words per pass.
The ten Q5_K and Q8_0 cases included full projection shards and two graph replays.
Padding and guards stayed intact.
Clearing the high bits failed all five Q5_K cases.
Omitting the sign flip failed all five Q8_0 cases.
Memcheck, racecheck and synccheck reported no errors on the eight small cases.

These tests cover only the two unpack operations.
They establish neither server compatibility nor a speed gain.

## Dead ends

- [The component comparisons](docs/tried.md) explain why copying every missing expert over PCIe lost to CPU work for one row.
  A fixed resident set also missed more often than a set that followed the active conversation.
- Joining the FP8 projections saved a launch but lost time.
  On one V100 on 26 December 2026 the split and wq_b took 31.4 µs joined versus 29.2 µs apart.
  The two output projections took 32.1 versus 31.7 µs.
- `VLLM_V41_WIDE6=0` alone fails the read-ahead check for `wq_b` in `v41ahead.py`.
  With only `VLLM_V41_RAM_READ_AHEAD=wo_a=4@5` left for read-ahead, `SPLIT_QKV6` then selects `v41split.so`.
  The manifest ships neither that file nor the `PAIR6` alternative.
  Use an isolated unsplit projection for the reference.
- Fewer launches do not guarantee a shorter layer.
  Check shared-memory occupancy and the delay to the next launch on the same stream.

## Library entries

### v41astra_ops

**Source** `kernels/v41astra/binding.cpp`, `kernels/v41astra/astra.h`, `kernels/v41astra/routing.cu`, `kernels/v41astra/attention.cu`, `kernels/v41astra/transition.cu`, `kernels/v41astra/projection.cu`, `kernels/v41astra/index.cu`, `kernels/v41astra/score.cu`, `kernels/v41astra/score6.cu` and `kernels/v41astra/chain.cu`.

**Switch** No single switch.
`VLLM_V41_GATE6`, `HC6_PARTS`, `HC6_FINISH`, `HC_PREFILL_PROJECT` and `HC_PREFILL_MIX` replace projection and transition steps.
`ATTN_PREFILL_IDS`, `ATTN_HOT_TAIL`, `ATTN_PACKED_PREFILL`, `ATTN_LAST60`, `ATTN_WARP_PASS`, `ATTN_BANKS`, `ATTN_HOT_DECODE`, `ATTN_QK6` and `ATTN_PV_DECODE` specialize gathers and products.
`SCORE6`, `SCORE_PREFILL`, `SCORE_PAIRS`, `INDEX_SELECT`, `INDEX_SELECT_WIDE`, `INDEX_PREFILL`, `INDEX_SPARSE` and `INDEX_WARP` specialize scoring and selection.
The references are Triton, `k2attn`, `v41idx3` and `v41pidx` by step.
Native expert grouping switches `GROUP6` and `GROUP_PREFILL` are off here.

**Contract** FP16 six-row inputs of width 5120 times 384 BF16 gate rows give FP32 scores.
Group six int32 routes per row by slot.
Preserve the FP32 reduction tree for four residual streams and 24 mix coefficients.
Attention uses 16 heads of 512, 128 window and 512 picked keys, FP32 scores and FP16 probabilities and output.
Eight index heads of 128 give FP16 scores.
Return 512 int32 positions in ascending order with lower positions winning ties and −1 padding.

**Why** Reuse fragments and combine small gathers and reductions.
One warp per segment lost on small tiles.
It needs ratio one, at least 128 rows, 172032 columns and 27 × 2²⁰ scores.

**Record** In the V100 component test at 41–48 °C, `INDEX_WARP` gained 5.95–6.55% over `INDEX_SPARSE` on 160 × 180048 scores.
The library as a whole was not measured alone.

**Port** Replace the SM70 fragment mapping and check the device test in `kernels/v41astra/binding.cpp`.
Retune segment sizes against the Triton selector.
Newer six-row and packed paths can bypass these calls.

**Build** `one v41astra_ops`

**Proof** For the proposed test, compare selected IDs against a stable CPU sort on tied and masked real rows, gate and mix bits against Triton and both products against `k2attn` configuration 1014.
Reject reversed tie priority or a half-rounded score.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The prompt schedule follows philbert440’s Apache-2.0 sparse attention.

### v41pf23_layer

**Source** `kernels/v41pf23/v41pf23_layer.cu` and `engine/src/vllm/model_executor/kernels/v41_layer_sums.py`.

**Switch** `VLLM_V41_HC_FOLD=1` replaces `v41mhc.coefficient_partials` where `HC_PREFILL_PROJECT` does not take the rows.
`VLLM_V41_FFN_SUM` is off here.
Its native expert reference is `v41tiles.reduce_prefill`, a cast and a shared addition.

**Contract** From FP32 residuals [R,4,5120] and coefficients [24,20480] write FP32 dots [R,20,24] and squares [R,20].
For expert sums use six ordered FP32 fused multiply-adds on FP16 down rows and FP32 weights, round to FP16, add the shared FP16 row and round again.

**Why** Fold eight rows together in nine lane exchanges instead of forty.
Keep both expert roundings in one launch.

**Record** On a V100 at 185 W and 1053 MHz memory, the 4092-row layer test cut fold time by 8–10% and the native expert sum from 605 to 368 µs.

**Port** Keep `--fmad=false` and the explicit fused operations.
Retune the eight-row tile without changing the lane tree or the short final tile.

**Build** `one v41pf23_layer`

**Proof** For the proposed test, compare every partial against `v41mhc` and the final expert row against the three separate operations at 877 and 4092 rows.
Reject the supplied `-DBREAK=3` missing shuffle and `-DBREAK=1` single rounding.

**Credit** PLI Labs, Apache-2.0.
The fold follows the register kernel adapted from yangzhuxinyzx, #1588, Apache-2.0.

### v41pf23_index

**Source** `kernels/v41pf25/v41pf23_index.cu` and `engine/src/vllm/model_executor/kernels/v41_index_push.py`.

**Switch** `VLLM_V41_INDEX_PUSH=1` needs `INDEX_ROWS=1` and `INDEX_OVERLAP=0`.
Off, score and reduce the full tile before splitting rows.
`INDEX_PLACE` and `INDEX_LONG` can take the block earlier.
`INDEX_PACKED` can replace the push alone.
For the off test set `INDEX_BLOCKS`, `INDEX_PLACE`, `INDEX_PACKED`, `INDEX_TWO`, `INDEX_LONG` and `INDEX_PUSH` to 0 together.
With `INDEX_BLOCKS=0` judge parity only through 16,384 places.
Beyond that the reference searches a different set in the later layers.

**Contract** Per rank take FP16 queries [R,8,128], weights [R,8] and expanded keys [K,128].
Zero the inactive tail.
Round dots and weighted rectified terms to FP16, pair heads four apart and add the four pairs in FP32.
Send half scores to the row owner.
Sum in cyclic rank order in FP32.
Start at rank zero below 512 KiB and otherwise at the quarter containing each eight-value pack.
Round to FP16 [R/4,K].

**Why** An 8 × 1024 tile writes contiguous lines directly to the picker.
Only the owner needs the sum.

**Record** On four linked V100s at 185 W and 877.5 MHz memory, layer 2 selection at 65472 keys fell from 28.3 to 18.6 ms per call.
The unused third push variant spills 136 bytes.

**Port** Preserve the system fence before each flag.
Remeasure peer writes against a collective and verify its sum order.
Use 256–1024 rows in multiples of four, even K from 8192 through 131070 and at most 32 × 2²⁰ scores.
Check the collective size limit.

**Build** `one v41pf23_index`

**Proof** Shipped `VLLM_V41_INDEX_PUSH=check` compares each owned score bit against the full reduction.
The proposed test calls the short path with 260 rows, 8194 keys and a 224-row tile.
Reject the supplied `-DBREAK=2` which ignores a rank change inside a row of the last tile.

**Credit** PLI Labs, Apache-2.0.
The reduction follows the Apache-2.0 code of vLLM and the server.

### v41decode_ops

**Source** `kernels/v41decode/tiles.cu`, `kernels/v41decode/score.cu`, `kernels/v41decode/decode.h`, `kernels/v41decode/score_layout.h` and `kernels/v41decode/binding.cpp`.

**Switch** `VLLM_V41_TILE_KV6=1` replaces row-major gather and products under `ATTN_CHAIN`, `ATTN_QK6`, `ATTN_PV_DECODE`, `ATTN_FUSED` and `ATTN_HOT_DECODE`.
`VLLM_V41_SCORE_PUSH6=1` combines `SCORE6` with `INDEX_REDUCE`.
`ATTEND6` and `INDEX_OWN6` can take the respective calls while both dependencies stay enabled.

**Contract** For six int64 positions gather a 128-key window and 512 selected 288-byte rows from a power-of-two hot ring into FP16 [6,40,32,16,16] with a boolean [6,640] mask.
A window refresh leaves 32 tiles intact.
FP16 queries [6,16,512] yield FP32 scores [6,16,640], then FP16 probabilities from the external sink softmax yield FP16 output shaped like the query.
Separately score 68-byte index keys with 48 FP16 heads of 128 and sum live partials in rank order 0 through 3 in FP32 before rounding to half.

**Why** Both products read consecutive 16 × 16 tiles.
Short searches pull four partials with alternating buffers.
Long ones send 128-key stripes to their owner and broadcast the sum.

**Record** Direct register loads lost.
On one 185 W V100 at 1530 MHz, 15 attention layers fell from 351.2 to 340.4 µs.
The index needed separate cutoffs for ratios one and two.

**Port** Remap both tile consumers together.
Recheck buffer overlap and benchmark the two exchange methods on the target links.

**Build** `one v41decode_ops`

**Proof** Shipped `kernels/v41decode/check_layout.cpp` checks buffer separation only.
For the proposed test, replay both ratios across the cutoff and compare live scores, masks and output bits with the separate paths.
Reject a refresh that overwrites the shared 512 keys.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The tiles adapt `v41astra_ops` including the schedule from philbert440, Apache-2.0.

### v41retry

**Source** `kernels/v41retry/retry.cu` and `engine/src/vllm/model_executor/kernels/v41retry_bind.py`.
`kernels/build.py` extracts `dmv_load.cuh` from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41_RETRY_QKV6=1` replaces `v41tiles.dense6` for unsplit Q8 when `SLIM6` is off.
`VLLM_V41_RETRY_GATE6=1` replaces `v41astra.gate6`.
Split projections and fused routing can bypass both.

**Contract** Contiguous 16-byte aligned FP16 [6,5120] times Q8 code and scale planes gives FP16 [6,1280] and [6,512].
BF16 router weights [384,5120] give FP32 [6,384].
Combine Q8 chains 0 through 3 in order and retain the router’s twenty partials.

**Why** Variant 2 splits columns across 112 blocks instead of 56 and avoids spilled plane pointers.
Gate variant 7 folds 32 logical lanes into eight physical lanes.

**Record** Nine mirrored sets on one V100 at 185 W and 1530/1053 MHz took 55.488 versus 58.080 µs for four Q8 calls and 293.632 versus 405.248 µs for forty gates.
Server changes were within measurement noise.

**Port** Retune blocks per output before changing the sums.
Compare a native BF16 product only with the same input precision and reduction order.

**Build** `one v41retry`

**Proof** For the proposed test, replay captured rows into NaN-filled buffers against both operators above, comparing every output bit.
Reject a build swapping Q8 chains 1 and 2 or skipping a gate partial.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Uses the engine’s Apache-2.0 DMV helpers.

### v41slim

**Source** `kernels/v41slim/slim.cu` and `engine/src/vllm/model_executor/kernels/v41slim_bind.py`.
`kernels/build.py` extracts the loader from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41_SLIM6=1` replaces six-row `v41tiles` projections and `v41retry` QKV.
`SLIM_EXPERTS6` selects the shared gate and up.
`LEAN6` can take the Q5_K calls.
Here `DENSE8` replaces those matrices and `SPLIT_QKV6` divides the Q8 work.

**Contract** Six FP16 rows in and out.
Q8 maps 5120 to 1280 and 512.
Q5_K maps 1280 to 8192, two disjoint 4096 groups to 1024 each, 2048 to 5120 or 5120 to two sets of 576.
For N weights, code, high and scale planes occupy N/2, N/8 and N/8 bytes for Q5_K and N, zero and N/8 for Q8.

**Why** One loop serves several Q5_K shapes.
Smaller code survives more of a layer in the instruction cache.

**Record** A V100 at 1053 MHz memory took 55.6 versus 51.2 µs with four projections warm in isolation, yet the captured layer fell from 274.1 to 254.3 µs and 278.0 to 254.7 µs.

**Port** Keep the four-chain Q8 order.
Request 64 KiB dynamic shared memory for the grouped output and shared gate paths or split them.
Time the whole layer.

**Build** `one v41slim`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim6.py` checks dispatch and planes on CPU.
For the proposed test, compare all five forms bitwise against the replaced launches in graph replay.
Reject reading the other staging buffer on a later group.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Retain Dennis Vertzyas’s MIT v100-skinny notice with the folder.

### v41slima

**Source** `kernels/v41slim/attend6_c.cu` includes `kernels/v41slim/attend6.cu` with `kernels/v41slim/draft.h` and `kernels/v41slim/mma.cuh`.

**Switch** `VLLM_V41_SLIM_ATTEND6=1` selects this form of `ATTEND6`.
Off, `v41dk23.attend6` takes rotated queries.
`TURN_ATTEND6` can take a layer earlier.

**Contract** Use FP16 [6,16,512] queries, a [256,512] window ring, six new values, validity and positions, 512 int32 picks per row and 288-byte packed keys.
Preserve ascending groups of four in both products and the sink softmax group sum `(0+2)+1`.
Update the ring when requested and return inverse-rotated, rounded FP16 [6,16,512].

**Why** Expand keys during the products and reuse one instruction sequence across 256 threads.
The staged path wrote 3.75 MiB of half keys and read them twice.

**Record** Code shrank from 60.5 to 29.9 KB.
On one V100 at 1053 MHz memory, attention inside the layer took 24.6 and 24.7 µs against 30.1 and 30.4 µs.

**Port** Check the 94 KiB shared memory opt-in and whether all ten blocks of a row can progress.
Split scoring from output if waiting blocks could exclude a producer.

**Build** `one v41slima`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim_attend6.py` checks arguments on CPU.
For the proposed test, compare ring and output bits against `v41dk23.attend6` on replay.
Delay one score slice by 20 µs and reject waiting for nine arrivals instead of ten.

**Credit** PLI Labs, Apache-2.0.
The attention layout descends from the vLLM and philbert440 schedule, Apache-2.0.

### v41slims

**Source** `kernels/v41slim/slim_settle.cu` and `engine/src/vllm/model_executor/kernels/v41slims_bind.py`.

**Switch** `VLLM_V41_SLIM_SETTLE6=1` needs `SETTLE6`.
`LATE6` can defer part of the work.
The earlier paths are `PushHC6.transition` after attention and `v41dk23.settle6` for six separate routes per row.
The latter cannot take pre-summed routes.

**Contract** Start with FP16 [6,5120] projections or shared rows plus routes.
For 36 routes apply six ordered FP32 fused multiply-adds per row, round to half and add shared in half.
Sum ranks 0 through 3 in FP32 and round once.
Update FP32 [6,4,5120] residuals, balance the 24 coefficients and write the next normalized FP16 rows and FP32 mix.

**Why** One 24 KB program replaces three totalling about 80 KB.
It mixes residuals during peer writes and reuses the push kernel’s alternating mailboxes.

**Record** On one V100 at 877.5 MHz memory, the two whole-layer trials fell from 326.4 and 325.9 to 318.8 and 320.6 µs.

**Port** The manifest uses CUDA 12.4.
Keep one ordered stream per rank and the shared mailbox offsets.
Verify progress for each group of twenty blocks or separate the reduction and finish launches.

**Build** `one v41slims`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim_settle6.py` checks both dispatches on CPU.
For the proposed test, alternate both halves in a four-rank graph and compare residual, mix and output bits against the separate steps.
Reject adding shared before rounding routes.

**Credit** PLI Labs, Apache-2.0.
The push and mix idea comes from potatoesndbacon’s MIT maya-volta-deepseek.
The protocol follows vLLM’s Apache-2.0 push reduction.

### v41index

**Source** `kernels/v41slim/slim_index.cu`, `kernels/v41slim/slim_index_parts.cuh` and `kernels/v41slim/slim_index_score.cuh`.
`NEW_SCORE` would substitute `kernels/v41slim/slim_score.cuh`.

**Switch** `VLLM_V41_INDEX_OWN6=1` replaces `SCORE_PUSH6` followed by `INDEX_SELECT` and needs both.
`SEEK6` replaces scoring and `BEST6` replaces the merge here.
`INDEX_BLOCKS` also calls the selection portion.
To switch this path off, set `HIGH_BESIDE`, `SEEK6`, `BEST6`, `INDEX_BLOCKS` and `INDEX_OWN6` to 0 together.
With `INDEX_BLOCKS=0` judge parity only through 16,384 places.
Beyond that the reference searches a different set in the later layers.

**Contract** Each rank takes 48 FP16 query heads of 128, 48 half weights, 68-byte keys, six positions and validity flags.
For ratio one or two sum FP16 partials in rank order in FP32 and round to half.
Rank +0 above −0 and prefer lower positions on ties.
Return int32 [6,512] in position order with −1 padding.

**Why** Each rank owns 128 positions per 512, sums them and sends only contenders.
All ranks must run identical searches in order for mailbox reuse.

**Record** At 128000 positions on four linked 185 W V100s with 1053 MHz memory, warm search fell from 103.5 to 68.2 µs at ratio two and 126.0 to 83.9 µs at ratio one before the newer replacements.

**Port** The manifest uses CUDA 12.4.
Preserve mailbox geometry across this library and the two replacements.
Compare a full reduction and stable sort if remote writes cost more than repeating selection.

**Build** `one v41index`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_own6.py` checks dispatch and mailbox placement.
For the proposed test, compare every rank with a CPU sort, including both signs of zero at the cutoff supplied directly as partials.
Reject merging the two zeros.
Ordinary scorer output missed this fault.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
DeepSeek’s shortlist rule belongs to the separate block search.

### v41emc

**Source** `kernels/v41emc/coupling.cu`, `kernels/v41emc/card.h` and `engine/src/vllm/models/deepseek_v41/max_coupling.py`.

**Switch** `VLLM_V41_MAX_COUPLING=1` with `BLOCK_CHECK=0` selects sequential maximal coupling.
It needs `DRAFT_TOKENS`, `ACCEPT_SHARD`, `COUPLED_DRAFTS` and `COUPLED_SHARD`.
The shipped `BLOCK_CHECK=0.7` selects `v41five` instead.
With both off and `GUESS6` unset, coupled sampling uses shared keyed noise.

**Contract** Draw five int64 guesses from four FP16 logit shards with the packed Markov correction and save FP32 draft scores [slots,5,pitch].
For target law p and draft law q, keep x with probability `min(1,p(x)/q(x))`.
On rejection draw from normalized `max(p−q,0)`.
After all accepted drafts draw from p.
Return tokens and an int32 count.

**Why** Shared noise can discard a guess that the two distributions could share.
Retaining q makes the rejection correction possible without gathering vocabulary rows.

**Record** A four-card trial at 185 W and 1053 MHz memory measured 69.2 µs per draw against 89.1 µs for the prior picks and 42.5 µs per check.
Four broken builds failed.

**Port** Preserve separate noise for drawing, accepting and replacing, and the same rank order everywhere.
Verify 16-byte packet visibility or replace peer exchange with a collective.

**Build** `one v41emc`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_max_coupling.py` checks routing and slot state.
For the proposed test with captured p and q, compare acceptance with `sum min(p,q)` and each output frequency with p using simultaneous 99% binomial intervals.
Reject the supplied `-DBREAK_NO_SUBTRACTION`.

**Credit** PLI Labs, Apache-2.0.
Speculative sampling follows Leviathan et al. and Chen et al. The shared-noise reference derives from kklouzal’s TensorFold and Jay Leaton’s work in Elevatormusic/TensorFold #25 under the Apache-2.0 and MIT notices in `engine/NOTICE`.

### v41dk23_ops

**Source** `engine/src/csrc/v41dk23_ops/binding.cpp`, `engine/src/csrc/v41dk23_ops/binding6.cpp`, `engine/src/csrc/v41dk23_ops/dense8.cu`, `engine/src/csrc/v41dk23_ops/attend.cu`, `engine/src/csrc/v41dk23_ops/experts.cu`, `engine/src/csrc/v41dk23_ops/open.cu`, `engine/src/csrc/v41dk23_ops/transition.cu`, `engine/src/csrc/v41dk23_ops/accept.cu`, `engine/src/csrc/v41dk23_ops/tokens.cu`, `engine/src/csrc/v41dk23_ops/settle6.cu` and `engine/src/csrc/v41dk23_ops/attend6.cu`.
Headers are `engine/src/csrc/v41dk23_ops/dense8.cuh`, `engine/src/csrc/v41dk23_ops/draft.h`, `engine/src/csrc/v41dk23_ops/fp4.cuh`, `engine/src/csrc/v41dk23_ops/mma.cuh` and `engine/src/csrc/v41dk23_ops/pick.cuh`.

**Switch** `VLLM_V41_DRAFT_CHAIN=1`, `DRAFT_TOKENS` and `ACCEPT_SHARD` replace the regular drafter layers, separate Markov picks and gathered greedy or keyed shard checks.
`DRAFT_SLIM5`, `DRAFT_SETTLE5`, `DRAFT_ATTEND5`, `DRAFT_DOWN5` and `RAM_DRAFT_EXPERTS` replace individual steps.
`ATTEND6` and `SETTLE6` expose target operations before the slim variants.
`DENSE8` also uses `dense8` for the target shared down projection.

**Contract** Three draft layers take five rows of 5120 through a 128 + 5 window, three MXFP4 routes per row and four FP32 residual streams.
E4M3 weights have one UE8M0 scale per 32 × 32 block.
Rescale FP32 partials between blocks, combine in warp order and round once to FP16.
Sum TP4 transitions in rank order.
Token selection breaks ties by lower ID and verification keeps the matching prefix plus the target token.

**Why** Batch projections, compute router and shared work together and keep five dependent picks in one grid.
Screen Markov candidates in four bits and rescore contenders from BF16 rows.

**Record** On a TP4 V100 board at 1053 MHz memory, changing the pick grid from 127 blocks of 256 threads to 43 of 768 raised single-worker time from 64.9 to 89.1 µs but left room for concurrent work.
The library was not measured alone.

**Port** Rebuild the lane permutation in `engine/src/vllm/models/deepseek_v41/draft_pack.py` with the matrix instructions.
Prove all waiting blocks can run together or split the picks.
Benchmark the manifest’s `-DV41_EVICT` cache hint separately.

**Build** `one v41dk23_ops`

**Proof** For the proposed test, compare picks against five separate Markov scans and acceptance against gathered logits including ties and invalid IDs.
Compare six-row attention and transitions bitwise with staged operations.
Reject a build that admits a padded vocabulary ID or reorders rank sums.

**Credit** PLI Labs, vLLM and the server's authors, Apache-2.0.
DeepSeek’s DSpark design is MIT.
Peuqui proposed the block FP8 approach in #2063.
The experts adapt Dennis Vertzyas’s MIT v100-skinny through Peuqui’s grouped QPN backend.
The acceptance guard follows publee’s #625.

### v41lk23_exchange

**Source** `kernels/v41lk23/v41lk23_exchange.cu` and `engine/src/vllm/model_executor/kernels/v41_rows_exchange.py`.

**Switch** `VLLM_V41_ROWS_EXCHANGE=1` with `HC_ROWS=1` and `BOARD=0` uses this library instead of a full NCCL sum and gather.
Here `BOARD=1` routes both calls through `RowsOnBoard` in `engine/src/vllm/model_executor/kernels/v41_board.py`.

**Contract** Split contiguous FP16 [R,5120] into four runs of ceil(R/4) rows and clip the last.
Scatter from 820 through 4096 rows overwrites only the local run.
Round each addition in `((a+b)+c)+d` to half using the 48 orders learned from NCCL.
Gather from 768 through 4096 rows concatenates without arithmetic.

**Why** The next layer needs only a quarter of the sum.
Send tiles before waiting, fence before signalling and await acknowledgement before reuse.

**Record** For 4092 rows on linked V100 quartets scatter took 0.38–0.40 ms against 0.62–0.64 ms for NCCL.
Gather lost at 0.42 against 0.37 ms.

**Port** Check all twelve channel boundaries and the measured orders again.
Prefer stock collectives if the topology or NCCL algorithm changes.

**Build** `one v41lk23_exchange`

**Proof** Shipped `VLLM_V41_ROWS_EXCHANGE=check` compares words with the reference.
Use `BOARD=0` and `WIRES=0` to test this file.
A proposed test at 4091 and 4092 rows must reject the supplied `-DBREAK=1` rank swap and `-DBREAK=2` missing tile.

**Credit** PLI Labs, Apache-2.0.
Flag order follows the Apache-2.0 push code of vLLM, the server and SGLang.
The measured sum order comes from NVIDIA NCCL 2.27.5, BSD-3-Clause.

### v41_push_hc6_sm70

**Source** `engine/src/csrc/v41_push_hc6.cu` and `engine/src/vllm/model_executor/kernels/v41_push_hc6.py`.

**Switch** `VLLM_V41_PUSH_HC6=1` needs `HC_FUSED`, `HC6_PARTS` and `HC6_FINISH` in the six-row target graph.
Off, reduce then run the transition.
`SETTLE6`, `SLIM_SETTLE6` and `LATE6` can take the work while sharing this allocation.

**Contract** Add local routed and shared FP16 [6,5120] rows in half if separate.
Sum four ranks in order in FP32 and round to half.
Mix FP32 [6,4,5120] residuals and form [6,20,24] dots and two [6,20] square sums.
Preserve `(0+2)+(1+3)` across four warps.
Astra finishes the normalized FP16 rows and next mix.

**Why** Overlap peer writes with residual work.
Two alternating mailboxes carry 16-byte packets on one ordered stream per rank.

**Record** In a three-stage single-request test with four V100s per stage at 185 W and 1530 MHz, steady generation rose 1.99% from 168.84 to 172.20 tokens/s.
The read result was inconclusive.

**Port** Require full peer access and verify packet visibility and the `0x7f7f7f7f` empty marker.
Otherwise time a collective followed by the same transition.

**Build** `one v41_push_hc6_sm70`

**Proof** The proposed test replays at least three rounds and compares residuals, partials and normalized output bitwise with separate reduction and `hc6_parts` plus `hc6_finish`.
Reject rounding between ranks or pairing adjacent warps.

**Credit** PLI Labs, Apache-2.0.
The push and mix idea comes from potatoesndbacon’s MIT maya-volta-deepseek.
The protocol follows the Apache-2.0 push code of vLLM and the server.

### v41tiles

**Source** `kernels/v41tiles/tiles.cu`, `kernels/v41tiles/panels.cu`, `kernels/v41tiles/decode.cu`, `kernels/v41tiles/woa.cu`, `kernels/v41tiles/dense.cu`, `kernels/v41tiles/shared.cu`, `kernels/v41tiles/act.cu`, `kernels/v41tiles/binding.cpp`, `kernels/v41tiles/fp4.cuh` and `kernels/v41tiles/tiles.h`.
`kernels/build.py` prepares headers from `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh` and `engine/src/csrc/sm70_turbomind/ops/mma_fragments_sm70.cuh`.

**Switch** `VLLM_V41_EXPERT_DECODE` and `EXPERT_PREFILL` replace native grouped projections.
`EXPERT_PANELS`, `EXPERT_W13_K64`, `EXPERT6_W13`, `EXPERT6_W2`, `SWIGLU6` and `EXPERT_REDUCE_PREFILL` specialize the stages.
RAM experts have their own path.
`QKV6`, `QB6`, `WOA6`, `WOB6` and `SHARED6` replace dense DMV calls before the slim and `DENSE8` paths.
`QB6_XOR` and `WOB6_XOR` change shared memory addressing.

**Contract** For M FP16 rows of 5120 group six routes each by int32 permutation, IDs and offsets.
Use QPN code and scale bytes [384,N,K/2] and [384,N,K/32] in fragment order with 384 FP32 scales.
Code tiles are 32 outputs by 16 inputs in lane order.
Gate and up give [6M,1152], clipped SwiGLU gives [6M,576] and down gives [6M,5120] in FP16.
Weight six routes in FP32.
Dense six-row Q8 and Q5_K use the shapes under `v41slim`.

**Why** Reuse expert weights across panels of prompt rows for M from 192 through 4096.
For six rows specialize the 36 slots instead.

**Record** On one V100 at 36–38 °C the 4092-row layer 5 native expert test fell from 9.227 to 8.084 ms with panels.

**Port** Remap the QPN fragments with their prepack and recheck the SM70 guard.
Compare grouped GEMM at actual route counts including partial panels.

**Build** `one v41tiles`

**Proof** The proposed test replays six and 4092 real rows against the native projections and dense DMV.
Compare each slot before the FP32 sum and the final bits.
Reject a down projection in sorted slot order or a dropped partial panel.

**Credit** Dennis Vertzyas’s v100-skinny kernels and prepack, MIT.
Preserve the folder notice.
Peuqui’s #742 backend, vLLM and PLI Labs, Apache-2.0.

### v41pf20

**Source** `kernels/v41pf20/payload.cu`, `kernels/v41pf20/payload.h`, `kernels/v41pf20/binding.cpp` and `engine/src/vllm/model_executor/layers/deepseek_v41_engram_io.py`.

**Switch** `VLLM_V41_ENGRAM_DMA=1` replaces Triton `_copy_request` with a split and two stream-ordered host copies.
`ENGRAM_ASK_BESIDE` needs it.
`ENGRAM_UNPACK=1` replaces `_decode_rows`.
Both require MXFP4 and apply at 256 through 4096 tokens.

**Contract** Split int64 hashes [T,2,24] into contiguous [2,24T].
Per table expand uint8 [24T,144] to FP16 [24T,256].
Read 128 code bytes low nibble before high, then eight exponent bytes for groups of 32.
Preserve signed zero, multiply in FP32 and round once to half.

**Why** Scattered writes to host memory were erratic.
For decoding, stage eight rows in nine 128-byte transactions and assign a warp to each row.

**Record** For 4092 tokens on one V100 at 1530/877 MHz, unpacking the two tables took 2.2733 and 2.2764 ms against 6.9939 and 7.3027 ms separately.

**Port** Keep 16-byte alignment and disjoint buffers.
Check copy overlap, publication order and the cost of staging against direct reads.

**Build** `one v41pf20`

**Proof** The proposed test compares both host planes to the input slices and every decoded half bit with `_decode_rows` on real table rows at both limits.
Reject a channel swap or reversed nibble pair.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
DeepSeek’s Engram design is MIT.
The packed tables come from LibertAIDAI.

### v41mhc

**Source** `kernels/v41mhc/v41mhc.cu` and `engine/src/vllm/model_executor/kernels/mhc/deepseek_v41_regs.py`.

**Switch** `VLLM_V41_MHC_PREFILL=1` defaults on from 30 rows.
Off, use the Triton transition.
`MHC_LIB` overrides the library path.
Here `HC_PREFILL_PROJECT` handles coefficient partials at 30–64 and 1024–4096 rows and `HC_FOLD` takes the rest.
Expansion and normalization still run here.

**Contract** Update FP32 [R,4,5120] residuals in place from [R,5120] branch rows, four post weights and a 4 × 4 mix per row.
Collapse with four weights and normalize before rounding to FP16 [R,5120].
The optional FP32 [24,20480] projection produces twenty partials per coefficient and twenty square sums per row.

**Why** Keep five four-float vectors per thread in registers.
A changed reduction moved half outputs by one unit in the last place.
Restoring the Triton lane order also made the coefficients exact.

**Record** One V100 replay matched residuals and output on 776 captured calls and coefficients on all 768 mixed calls.
Median time at 4092 mixed rows fell from 3.4171 to 2.0480 ms.

**Port** Keep `--fmad=false` and the virtual lane pairings.
Inspect register spills with 256 threads per row before changing the tile.

**Build** `one v41mhc`

**Proof** The proposed test disables both replacement projections and compares output, residual, pre, post and mix bits with Triton at 30, 1816 and 4092 rows.
Reject a reordered collapse or rounding before normalization.

**Credit** Adapted from yangzhuxinyzx’s #1588.
vLLM contributors and PLI Labs, Apache-2.0.

### v41lk23_engram and v41bt23_engram

**Source** Both build `engine/src/csrc/v41lk23/engram_reader.cpp` with `engine/src/csrc/v41lk23/engram_reader.h`.
`engine/src/vllm/model_executor/layers/v41_engram_reader.py` loads them.

**Switch** `VLLM_V41_ENGRAM_QUICK=1` selects `v41lk23_engram` over `SharedEngramReader`.
`ENGRAM_MAPPED=1` requests resident file mappings.
Additional chunk readers require the quick path and load `v41bt23_engram`.
`RAM_SWEEP=8` needs these even with `READ_SLICES` off.

**Contract** Four ranks submit matching int64 IDs for two tables, 24 per token per table.
Publish 144-byte rows in request order including repeats.
Wait for all consumers before reuse.
By default mismatches fail.
`FOUR_ALIKE` can report differing IDs and supply rank zero’s rows if counts agree.

**Why** Waking 64 helpers delayed small requests.
The coordinator handles up to 1024 cached rows itself and delegates misses and long requests.
Idle waits are 5 µs for rounds and 200 µs for chunks to save CPU.

**Record** On a 12-core host at load 105, reading 144 rows from 110 GB took 19 µs mapped against 260 µs by system calls.
The chunk build was not measured alone for throughput.

**Port** These are CPU libraries.
Preserve Linux page residency checks, table offsets and release ordering.
A refused mapping leaves file reads in use.

**Build** `one v41lk23_engram` and `one v41bt23_engram`

**Proof** Shipped `engine/src/tests/models/gguf/test_v41_engram_reader.py` compares returned bytes with file rows, checks idle chunk CPU below 6% of one core and builds faults including using table zero twice, losing the final batch and ignoring a missing page.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The reader adapts squibloads’ proposal #1342.
DeepSeek’s Engram design is MIT.

### v41k

**Source** `kernels/v41k/v41k.cu` includes `kernels/v41k/v41k_batch.cuh`, `kernels/v41k/v41k_diet.cuh`, `kernels/v41k/v41k_dmv_xb.cuh`, `kernels/v41k/v41k_fast.cuh`, `kernels/v41k/v41k_fast_gu.cuh`, `kernels/v41k/v41k_fp8_xb.cuh`, `kernels/v41k/v41k_idx_varlen.cuh`, `engine/src/csrc/sm70_turbomind/ops/gguf_dp4a.cuh` and `engine/src/csrc/sm70_turbomind/ops/gguf_dmv13_x.cuh`.

**Switch** `VLLM_V41K_LIB` sets the path and `VLLM_V41_EM=1` enables loading.
`DMV_X` replaces `dmv13`.
`INDEX_REDUCE` replaces full all-reduce.
`INDEX_TILED` and `DRAFT_GEMV2` supersede the base decode scorer and `FP8_GEMV` product.
`HC_CUDA` can replace the small-row Triton transition with `HC_V3` off.
`EM=0` leaves the original IQ experts limited to TP1.

**Contract** For up to eight FP16 rows, multiply Q5_K or Q8_0 dense planes or block-scaled FP8 weights into FP16 rows.
Reduce only live FP16 index scores across four ranks in FP32 order 0 through 3 and round once.
The separate IQ expert operators group six routes by encounter order, use Q8_1 activations and integer dots and can gather four 576-wide shards for a 1280-row down partition.

**Why** Grouping avoids repeated weight decoding.
The live reduction saves moving unused capacity.
Each block owns its own epoch flags.

**Record** The whole library was not measured alone.
The base decode scorer spent 25.6 or 48.9 µs per call even with zero live keys in the recorded capacity tests.

**Port** Use the manifest’s CUDA 12.6 and TurboMind includes.
Keep warp and split counts fixed for dense comparisons.
Use full reduction where peer access is incomplete.

**Build** `one v41k`

**Proof** The proposed test compares `dmv13_x` with `dmv13` at identical splits and the live prefix with four ordered FP32 additions rounded to half.
Replay successive lengths on four ranks.
Reject swapped ranks or a stale final live column.

**Credit** PLI Labs, vLLM and yangzhuxinyzx’s #1277, Apache-2.0.
OpenMMLab and Shanghai AI Laboratory’s TurboMind is Apache-2.0.
The ggml authors’ llama.cpp integer formulas and codebooks are MIT.

### v41idx

**Source** `kernels/v41idx/v41idx.cu`, `kernels/v41idx/v41idx_ref.cuh` and `engine/src/vllm/models/deepseek_v41/index_tiled.py`.

**Switch** `VLLM_V41_INDEX_TILED=1` loads `INDEX_TILED_LIB` and replaces `v41k.index_scores_decode`.
Here `INDEX_TC=1` supersedes the tiled calculation but still loads this library.
For this tiled operation follow the switch list in [v41idx3](#v41idx3).
For the unfused operation also set `INDEX_TILED=0`.

**Contract** For H of 4 or 8 and T × H at most 64 use FP16 queries [T×H,128] and weights [T×H].
Each 68-byte key holds 64 low-nibble-leading E2M1 pairs and four biased exponents.
Round keys to half.
Accumulate 128 FP32 fused products in order, round to half, rectify, weight and round to half.
Sum heads in order in FP32.
Write FP16 [T,N] only below `(positions[T−1]+1) // ratio` using int64 positions.

**Why** A block per 32 allocated keys wasted launches.
At most two blocks per SM loop over live 64-key tiles.
Each thread scores four keys across all heads.

**Record** The old scorer took 497 or 1061 µs per call at 300000 keys.
An isolated tiled gain was not recorded in the source.

**Port** Retune resident blocks and shared loads while keeping a single dot chain.
Preserve the row stride even when the bank is wider than the key store.

**Build** `one v41idx`

**Proof** The library ships `index_scores_ref`.
The proposed test compares both scorers with `v41k` for both head counts and live widths 0, 63, 64 and 65.
Check untouched tail bits and reject a full final tile write.

**Credit** PLI Labs and vLLM contributors, Apache-2.0, on yangzhuxinyzx’s #1277 path.

### v41idx3

**Source** `kernels/v41idx3/v41idx3.cu` and `engine/src/vllm/models/deepseek_v41/index_tiled.py`.

**Switch** `VLLM_V41_INDEX_TC=1` requires `INDEX_TILED=1`.
Off, use `v41idx`.
`INDEX_TC_LIB` overrides the sibling path.
Six-row calls can go to `SCORE6`, `SCORE_PUSH6` or `INDEX_OWN6`.
To reach `v41idx`, keep `INDEX_TILED=1` and set `HIGH_BESIDE`, `SEEK6`, `BEST6`, `INDEX_BLOCKS`, `INDEX_OWN6`, `SCORE_PUSH6` and `INDEX_TC` to 0 together.
Disable `SCORE6` to isolate the scorer on six rows.
With `INDEX_BLOCKS=0` judge parity only through 16,384 places.
Beyond that the reference searches a different set in the later layers.

**Contract** Keep the live prefix, 68-byte keys, half roundings and head sum of `v41idx` for one to eight tokens with eight heads.
Four int64 counters track cells needing closer checks, heads recomputed, nonempty calls and live cells.

**Why** Volta tensor cores add four products at once.
Use exponent bounds to prove all partial sums exact.
Recheck doubtful cells by head and recompute unproved heads with the sequential fused chain.

**Record** A three-stage V100 test at about 128000 tokens cut round time from 26.633 to 25.829 ms after a short follow-up and 26.677 to 25.719 ms after a cold read.
The guard recomputed 8544 heads across the trial.

**Port** The manifest uses CUDA 12.6.
Verify the target’s fragment mapping and accumulator precision.
Keep the sequential path wherever the bound cannot prove equality.

**Build** `one v41idx3`

**Proof** The proposed test compares shipped variant 0 and forced sequential variant 2 with `v41idx` on captured rows that trigger recomputation.
Include a rounding-sensitive head that makes unguarded variant 1 disagree and check all tail bits.

**Credit** PLI Labs and vLLM contributors, Apache-2.0, on yangzhuxinyzx’s #1277 path.

### v41pidx

**Source** `kernels/v41pidx/v41pidx.cu` and `engine/src/vllm/models/deepseek_v41/index_fuse.py`.

**Switch** `VLLM_V41_INDEX_FUSE=ilp4` needs `INDEX_TOPK=1` and `INDEX_FUSE_LIB`.
Zero uses `torch.mm`, ReLU, multiply and sum.
`SCORE_PREFILL`, `SCORE_PAIRS` and packed or distributed scorers can replace this calculation inside the fused loop.
For the off test set `INDEX_BLOCKS`, `INDEX_PLACE`, `INDEX_PACKED` and `INDEX_FUSE` to 0 together.
With `INDEX_BLOCKS=0` judge parity only through 16,384 places.
Beyond that the reference searches a different set in the later layers.

**Contract** FP16 queries [R,8,128], weights [R,8] and expanded keys [N,128] give FP16 [R,N] with positive zero beyond the live prefix.
Accumulate K quads in order, round scores and weighted rectified products to half separately.
For `ilp4` pair heads four apart and add pairs 0 through 3 in FP32 before rounding.

**Why** Hold eight head scores in registers.
Write two bytes per pair instead of passing a [R,8,N] intermediate through memory.
Preserve collective tile boundaries.

**Record** On one 150 W V100 with 4092 rows, ratio one and 250000 keys, the whole index call took 122.6 ms with `ilp4` and 349.3 ms unfused.
The scorer was not measured alone in that comparison.

**Port** Check the new cuBLAS dot order and PyTorch reduction.
Try `seq`, `ilp2`, `ilp4` and `tree` against them.
Keep fusion off if none matches.

**Build** `one v41pidx`

**Proof** The proposed test compares shipped `index_head_scores` with `torch.mm` and `index_head_sum` with the four separate operations on real tiles.
Check live bits and positive zero padding.
Reject a tree reduction on a tile where `ilp4` and `tree` differ.

**Credit** PLI Labs and the vLLM contributors, Apache-2.0, on yangzhuxinyzx’s #1277 path.
The fused scoring idea follows Peuqui’s #1280 and #1282 and the scorer from `philbert440/deepseek-v4.1-v100` (Apache-2.0).

### v41draft

**Source** `kernels/v41draft/v41draft.cu` and `engine/src/vllm/models/deepseek_v41/draft_gemv.py`.

**Switch** `VLLM_V41_DRAFT_GEMV2=1` replaces `v41k.fp8_gemv` for `FP8_GEMV=1`.
`DRAFT_GEMV_LIB` overrides the library path.
`DRAFT_GEMV2_LAYOUT` selects warp grouping.
`DRAFT_MP_SHARD` computes a quarter of the main projection then gathers.
`DRAFT_CHAIN` uses separate dense kernels inside draft layers.

**Contract** FP16 [M,K] times E4M3 bytes [N,K] with UE8M0 scales per 32 × 32 block gives FP16 [M,N].
M is 1 through 8 and K a multiple of 32.
Accumulate 16 products in FP32, apply scale and combine lanes by XOR 16, 8, 4, 2, 1.
Add splits in order, then optional bias, and round once.

**Why** Prefetch the next codes and decode in pairs.
The last block sums partials and resets its counter, removing a second launch.

**Record** The 200 W V100 serving trial found no regression when this switch was added.
Its separate kernel gain was not recorded.

**Port** Preserve the full matrix’s split count when sharding.
Give each weight exclusive zeroed int32 counters and FP32 [split,M,N] scratch for split or biased calls.
Compare native FP8 only at matching scale and rounding boundaries.

**Build** `one v41draft`

**Proof** The proposed test replays one, five and eight rows against `v41k.fp8_gemv` with the same split.
Check all output bits, gathered column order and zero counters after reuse.
Reject summing splits by arrival or computing the split count from shard width.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
The reference is yangzhuxinyzx’s #1277.
DeepSeek’s DSpark is MIT.

### ds41_sparse_prefill

**Source** `kernels/sparse_prefill/ds41_sparse_prefill_sm70.cu` and `engine/src/vllm/models/deepseek_v41/prefill_fused_attn.py`.

**Switch** `VLLM_V41_PREFILL_FUSED_ATTN=1` uses `PREFILL_FUSED_SO` for eager ring prompts from 17 rows.
`PREFILL_FUSED_MODE=3` needs `ATTN_FUSED`.
Off, gather then run the two batched products and sink softmax.
`ATTN_PACKED_PREFILL`, `ATTN_WARP_PASS`, `ATTN_BANKS` and `ATTN_LAST60` can route packed work to Astra.

**Contract** FP16 queries and output [T,H,512] use groups of 16 heads.
Int64 IDs select 128 FP16 window rows and optionally 512 resident 288-byte FP4 records.
Treat −1 as masked.
K equals V.
Mode 3 computes ascending FP32 dot chains, runs the Triton softmax with the sink only in the denominator, then multiplies FP16 probabilities by V in slot order and rounds once to half.

**Why** Avoid materializing [64,640,512] half keys.
Four warps pass along one accumulator instead of adding four rounded partials.
Short tails normally keep the original gather path.

**Record** On a V100 with packed keys the sequential products matched cuBLAS on every element.
Split chains matched only 6–23%.
A separate mode 3 speed gain was not recorded.

**Port** Probe both batched products again at full and partial pass sizes.
Keep the 32-byte query alignment and require the entire reachable compressed range in the hot ring.

**Build** `one ds41_sparse_prefill`

**Proof** The proposed test compares mode 3 against gathered `torch.bmm` and `_sink_softmax` at 64, 65 and 4092 rows with invalid IDs and ring wrap.
Call the extension directly and compare live score bits and all output bits.
Reject splitting the dot into four independent sums.

**Credit** philbert440’s deepseek-v4.1-v100 with changes by vLLM contributors and PLI Labs, Apache-2.0.

### k2attn

**Source** `kernels/k2attn/k2_attn.cu` and `engine/src/vllm/models/deepseek_v41/attention_ops.py`.

**Switch** `VLLM_V41_ATTN_CHAIN=1` selects configuration 1014 and order 0 inside `_attend_fused`.
Off, use `torch.bmm`.
`ATTN_QK6` takes the six-row query product and `ATTN_PV_DECODE` takes the output product for two through six rows.
Tiled six-row attention can bypass both calls.

**Contract** For 2 through 8 rows multiply FP16 [R,16,512] by gathered FP16 [R,640,512] transposed to get FP32 [R,16,640].
The external sink softmax gives FP16 probabilities.
Multiply by the same keys for FP16 [R,16,512].
Start each 16 × 16 tile at zero and accumulate in ascending K order.

**Why** One warp stages 16-byte loads four steps ahead without splitting the sum.
At one row or width 128 the reference chooses other algorithms.

**Record** On a V100 with six real rows in graph replay the installed module saved 14.56 and 15.56 µs per step at layers 4 and 22.
Extending the dispatch to one row failed all six such cases.

**Port** Use CUDA 12.6 for the recorded build.
The manifest allows a 20-byte spill for a four-way variant.
Recheck the cuBLAS chain before tuning load depth.

**Build** `one k2attn`

**Proof** The proposed test compares both products bitwise with the two batched calls on captured layers in eager mode and graph replay.
Test configuration 11 with order 0 and reject its shipped order 1 even and odd split.
Configuration 1014 refuses order 1.

**Credit** PLI Labs, Apache-2.0.
The adapter is part of the server and vLLM, both Apache-2.0.

### k3s4_blas

**Source** `kernels/build.py` copies `engine/src/vllm/models/deepseek_v41/s4_blas.cpp`.
Dispatch is in `engine/src/vllm/models/deepseek_v41/dense_tm.py` and `engine/src/vllm/models/deepseek_v41/prefill_dense_blas.py`.

**Switch** The launcher’s `VLLM_V41_DENSE8` file bypasses this Q5_K path.
`PREFILL_WOA_BATCHED` admits 8188 rows, `WO_A_BATCHED_4K` adds 4092 and 4096 target rows and `WO_A_BLAS` admits 65 through 4096.
`FEW_ROWS` or `WO_A_PLACE` may take the product instead.
With these paths off use the original grouped projection.

**Contract** Restore Q5_K weights to contiguous FP16 [4096,2048].
Each group of FP16 [M,2,4096] uses its own 1024 columns.
Accumulate in FP32 and return independent FP16 [M,2048].
Mode 2 uses one strided batched call.
`WO_A_BLAS` selects separate calls in mode 1 from 1024 rows.

**Why** Computing all 2048 columns for each group wasted half the work.
A failed allocation once left the borrowed cuBLAS handle in the wrong math mode.
The wrapper now restores it on every exit.

**Record** The 8188-row wrapper passed 160 layer and rank cases with cuBLAS 120804.
A separate three-stage V100 trial of 4K admission gained 4–7% on cold reads of 60705 to 425779 tokens.
Only one of seven output captures was identical in that trial.

**Port** Requalify algorithm −1 and both vendor libraries.
The builder records version 120804 literally in the JSON.
Keep graph capture off and scratch private per stream.
The original adapter owns 22 MiB per stream unless `UNPACK16` uses the prompt scratch space.

**Build** `one k3s4_blas`

**Proof** The proposed test compares the selected mode with the original grouped Q5_K projection at 65, 1023, 1024, 4092, 4096 and 8188 rows.
Force the S4 calls directly to exclude replacements.
Compare every output bit, retain outputs across two streams and check the handle after allocation failure.
Reject using group zero’s weight offset twice or omitting math-mode restoration.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
NVIDIA cuBLAS is supplied under the CUDA Toolkit licence.

### v41ask6

**Source** `engine/src/csrc/v41ask6/ask6.cu` and `engine/src/csrc/v41ask6/chain.cuh`.

**Switch** `VLLM_V41_ASK6=1` needs `STEP_ROPE` for captured six-row searches.
Clear `HIGH_BESIDE` with it to use the indexer's separate projections, rotation and rounding.

**Contract** FP16 `[6,1280]` and `[6,5120]` project to eight heads per card.
Sum four splits of 320 and forty of 128 respectively in order in FP32, then round to FP16.
Rotate the last 64 query columns with FP32 angles and round groups of 32 through E2M1 with power-of-two scales.
Return FP16 `[6,8,128]` queries and `[6,8]` weights scaled by 1/64.

**Why** Seven launches left little work per launch.
One block handles each 32-column group and another computes all weights independently.

**Record** Rounding each weight split to half disagreed with the server.
FP32 partials matched its high precision setting.
Single V100 graph replay in both orders took 26.9 to 13.1 µs per layer.

**Port** Check the destination cuBLASLt split order under `set_high_precision_cuda_matmul_defaults()` before replacing Volta `m8n8k4` and its lane map.

**Build** `one v41ask6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_ask_keys.py` checks dispatch.
Proposed GPU test compares both outputs bitwise to separate operations on layer 20 and must catch FP16 partial weights.

**Credit** PLI Labs, Apache-2.0.

### v41keys6

**Source** `engine/src/csrc/v41keys6/keys6.cu` and `engine/src/csrc/v41ask6/chain.cuh`.

**Switch** `VLLM_V41_KEYS6=1` needs `STEP_ROPE`.
Off uses the compressor, key projection, norms, rotations and cache inserts separately.

**Contract** Six FP16 rows of 5120 produce a 512-value compressed row and 128-value index key per valid completed group of one or two tokens.
Sum twenty 256-wide splits in FP32.
For pairs combine four chains as `(0+1)+(2+3)` per split and keep pending state for each accepted prefix.
Store 256 code bytes plus 32 E4M3 scales and 64 code bytes plus four exponent bytes respectively.

**Why** Two launches replace eighteen.
The paired projection reads exact BF16 weights expanded to FP32 and the last block for a row finishes its key.

**Record** Keeping single-token splits in FP32 fixed a mismatch with server cuBLAS.
Single V100 graph replay took 109.0 to 34.4 µs at layer 2 and 51.2 to 20.8 µs at layer 20.

**Port** For the 512-wide key projection, each of 16 lanes adds two chains of 16 before summing lanes in order.
Keep the pair's preceding angle, the four-warp norm order and the weight permutations in `engine/src/vllm/model_executor/kernels/v41keys6_bind.py`.
Check that casting the paired weights loses no bits.

**Build** `one v41keys6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_ask_keys.py` checks dispatch.
Proposed replay compares both caches and pending state bytewise after every accepted length across an odd boundary.
Reject using the current angle for a pair.

**Credit** PLI Labs, Apache-2.0.

### v41seek6

**Source** `engine/src/csrc/v41seek6/seek6.cu`.

**Switch** `VLLM_V41_SEEK6=1` needs `INDEX_OWN6`.
Clear `HIGH_BESIDE` with it to restore `v41index` scoring.
Shortlisted layers have their own scorer in `v41blocks`.

**Contract** For each of six rows and each visible 68-byte key, dot eight local FP16 heads of 128 with the unpacked key.
Round each dot to FP16, clamp below at zero, multiply by its weight and round again.
Add in head order in FP32 and send FP16 scores to four mailboxes in stripes of 128 places.

**Why** A warp retains two rows of heads in registers and feeds 32 keys to the tensor cores.
A scale-span check sends uncertain dots through the ordered scalar sum.

**Record** Three rows made a 15.7 KB loop.
Two fit the 12 KB instruction budget and cut replay of a V100 layer at 64,000 places from 422.5 to 407.5 µs.
Removing an indexed stack load saved another 1.6 µs in a separate replay.

**Port** Retune rows per warp for registers and instruction cache.
Preserve the guard, scalar sum and mailbox layout or replace both ends of the exchange.

**Build** `one v41seek6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_own6.py` checks wiring.
Proposed TP4 test compares every mailbox half to `v41index` across stripe boundaries and wide scale spans.
Reject forcing all dots through tensor cores.

**Credit** PLI Labs, Apache-2.0.

### v41open6

**Source** `engine/src/csrc/v41open6/open6.cu` and `engine/src/csrc/v41open6/q5_K.h`.

**Switch** `VLLM_V41_OPEN6=1` uses four connected peers.
Clear `RAM_EMBED`, `RAM_ENGRAM_NEAR`, `ENGRAM_DOOR` and `ENGRAM_BESIDE` with it for separate hashing, embedding, reader operations and NCCL gather.

**Contract** For one to six token IDs and positions, post two sets of 24 Engram lookups per token and update history candidates.
Decode Q5_K embeddings into four FP32 streams of width 5120.
Expand each 144-byte MXFP4 row to 256 FP16 values and gather four projected FP16 quarters of 6400 per token.

**Why** Start combines publication and embedding.
Each table has a take and gather.
`ENGRAM_DOOR` can put the wait in one block and `RAM_EMBED` reads the packed table from mapped host memory.

**Record** Intermediate half rounding broke equivalence to the compiled GGUF decoder.
One FP32 fused multiply-add followed by half rounding matched the vocabulary.
On four V100s the opening with device tables saved 224.4 µs per round.
The host-table gain is not measured alone.

**Port** Preserve system-scope publication, consumption and mailbox epochs.
Check mapped reads and peer access separately.
Time the NCCL path on slower links.

**Build** `one v41open6`

**Proof** Shipped `engine/src/tests/models/test_v41_ram_host_embed.py` checks table sharing.
Proposed TP4 test alternates prompts and rounds and compares request IDs, counters, residuals, expanded rows and gathered bytes to the separate path.
Reject rounding scale products to FP16.

**Credit** PLI Labs, Apache-2.0.
DeepSeek designed Engram under MIT.
The reader follows squibloads' proposal in issue #1342.
Q5_K comes from ggml, MIT.

### v41tail6

**Source** `engine/src/csrc/v41tail6/tail6.cu`, `engine/src/csrc/v41open6/q5_K.h` and `engine/src/vllm/models/deepseek_v41/tail6.py`.

**Switch** `VLLM_V41_TAIL6=1` needs `DRAFT_CHAIN`.
Clear `BOOKS6` and `PROMPT_KEYS` with it for separate draft projections and embedding.
`BOOKS6` also needs `ACCEPT_SHARD` and `ACCEPT_TEMP` with no confidence cut.

**Contract** Merge `wkv × diag(main_norm) × main_proj` at load for each of three draft layers.
Multiply three FP16 taps of up to six rows by 5120 by byte codes biased by 128.
Add 16 warp sums in order in FP32, apply the tap and output scale, then add taps in order.
Normalize, rotate and round through E4M3 into paged FP16 keys of width 512.
Decode draft embeddings from Q5_K.
`BOOKS6` also updates request state and five draft slots.

**Why** The key norm cancels the common row factor.
A local multiply per card avoids communicating the intermediate projection.
Quantizing the merged weights can change guesses.

**Record** The two fused draft steps saved 135 µs per round in a TP4 V100 trial.
In a separate one-card test after a 12 MiB read, folding in bookkeeping cut 60.7–63.2 to 45.3–46.9 µs.

**Port** Retile the byte order with the load-time packer.
Preserve scale boundaries, negative-slot masking and the target's independent verification of guesses.

**Build** `one v41tail6`

**Proof** Proposed replay checks embeddings and bookkeeping bitwise against the separate path for every keep count.
Check merged weights to half a quantization step plus FP32 rounding, then compare keys bitwise to an independent replay of the ordered sums and count accepted drafts against the unmerged path.
Reject swapping two tap scales.

**Credit** PLI Labs, Apache-2.0.
DeepSeek designed DSpark under MIT.
Q5_K comes from ggml, MIT.

### v41unpack16

**Source** `engine/src/csrc/v41unpack16/unpack16.cu` and `engine/src/vllm/models/deepseek_v41/unpack16.py`.

**Switch** The profile sets `VLLM_V41_UNPACK16=1`.
For the off path set `VLLM_V41_QKV_BLAS=0`, `VLLM_V41_CALL_ROOMS=0` and `VLLM_V41_UNPACK16=0` together.
Otherwise `prompt_cache.py` refuses the change at import.
Compare `torch.ops._C.gguf_dense_restore_canonical_sm70_out` then `torch.ops._C.gguf_affine_dequantize_sm70_out` for the same resident matrix.
The supplied `VLLM_V41_DENSE8` file can divert an FP8 projection to `v41unpack8`.
Use real GGUF banks for this comparison.
Check `prompt_cache.py` and `prefill_dense_blas.py` in the same Python folder for cached or bypassed calls.

**Contract** One or two banks of the same format produce adjacent columns of FP16 `[K,sum(N)]`.
K is a positive multiple of 128.
N is a multiple of 32.
K and total N are at most 65536.
Use the even leading dimension in halves.
Align each input plane to 16 bytes.
Format 1 selects 5 bits.
Format 4 selects 8 bits.
Pass **5 or 8** to the C function.
For each `[32 outputs,128 inputs]` group take 512 scale bytes, 2048 code bytes and 512 high bytes for Q5_K, or 4096 code bytes with a null high pointer for Q8.
The lane for column c is `(c&3) | ((c>>3)<<2) | ((c&4)<<2)`.
Number groups as `(column // 32) * (K // 128) + row // 128` within each bank of the [K,N] result.
Store high words and scale words in group, lane, step order, four 32-bit words per lane on each plane.
Address 16-byte code vectors in group, step, part, lane order.
Use four 32-input steps, one part for 5 bits or two for 8 bits.
In each Q5_K word take four nibbles for the even rows, then four for the odd rows.
Add bit 4 from the matching even or odd half of the high word.
Read scale and signed minimum as the low and high halves of the lane's step word.
For Q8 store the original signed bytes in row order and leave the high half of the scale word zero.
The kernel flips the sign bit once on load and uses `half(-128*scale)` as minimum.
Subtract half 1024 from the half with bits `0x6400 | code`.
Apply one FP16 fused multiply-add with scale and minimum.

**Why** Restoring and rereading a canonical temporary cost two passes.
A thread now writes two adjacent columns directly from resident planes.

**Record** The 25 December 2026 prompt unpack test P13 on one V100 recorded 0.1613 to 0.1094 ms per matrix, exact, with nine faulty builds caught.
This was a component measurement on layer and Engram projections.

**Port** Keep the permutation and fused rounding.
Retune the four-warps-per-block choice and streaming loads.
A stock dequantizer wins only if it understands the planes or includes repacking in its time.

**Build** `one v41unpack16`

**Proof** `engine/src/tests/models/test_exl3_unpack16.py` checks dispatch.
It cannot prove the GPU math.
Compare every output word against the two operations above or decode independently from the logical codes and half statistics.
Reject a scratch build that clears the Q5_K high bit and another that removes the Q8 sign flip.

**Credit** PLI Labs and the contributors of the server and vLLM, Apache-2.0.
GGUF from ggml contributors, MIT.
TurboMind from OpenMMLab and Shanghai AI Laboratory, Apache-2.0.

### v41blocks

**Source** `engine/src/csrc/v41blocks/v41blocks.cu` and `engine/src/vllm/models/deepseek_v41/index_blocks.py`.

**Switch** `VLLM_V41_INDEX_BLOCKS=1` needs `PACKED_KV`, `INDEX_OWN6`, `INDEX_PUSH` and `INDEX_FUSE=ilp4` on one TP4 stage for the affected layers.
Off searches all places and can change answers beyond 16,384 places.

**Contract** Layer 20 ranks blocks of eight by maximum FP16 score, breaking ties by lower block number.
Reserve the newest block and take up to 2047 others.
Store ascending uint16 block IDs per token.
Layers 24, 28, 32 and 36 score at most 16,384 slots and map the best 512 back to places.

**Why** A fixed candidate count bounds later searches.
Rounds exchange scores through `v41index` and prompts through `v41pf23_index`.
Short contexts keep the full search.

**Record** The old search omitted DeepSeek's shortlist.
On four V100s at 252,000 tokens the later search per layer fell from 102 to 37 µs in a round and from 12 to 1.9 ms for an 877-token follow-up.

**Port** Keep the pool local to one forward and the partial newest block last.
Recheck the 524,288-place limit before widening context or splitting these layers across stages.

**Build** `one v41blocks`

**Proof** Proposed test masks a full score array independently by the block rule and compares ordered IDs at 16,384 and 16,385 places and on tied blocks.
Reject dropping the newest block when its score is low.

**Credit** PLI Labs, Apache-2.0.
DeepSeek supplied the shortlist rule under MIT.

### v41pf25_attn

**Source** `kernels/v41pf25/attn.cu` and `engine/src/vllm/models/deepseek_v41/attn_lane.py`.

**Switch** `VLLM_V41_ATTN_LANE=1` sets 1024 rows per slice.
It needs `STEP_ROPE`, `FUSE_ATTN_PREP`, `PREFILL_FUSED_ATTN` and `PREFILL_FUSED_MODE=3`.
Zero keeps the existing packed attention, as does a single row left over after passes of 64.

**Contract** For 17 to 4096 prompt rows, rotate FP16 queries `[T,16,512]` and score 128 FP16 window keys plus 512 selected 288-byte keys.
Apply masked sink softmax and the value product.
Both products use one ascending FP32 chain in steps of four.
Round to FP16, undo rotation and round through E4M3 over the query.

**Why** Keeping a key per lane avoids shared-memory unpack and passing sums between warps.
Two launches per slice fuse rotation into scoring and softmax into the value product.

**Record** A single-launch attempt cost more than it saved.
At 200 W on a V100, 4092 rows took 4.36 to 2.94 ms per layer and 893 rows took 1.16 to 0.62 ms.

**Port** Remap both `m8n8k4` layouts together.
Budget 40 KiB of FP32 scores per slice row and check that the query is dead before overwriting it.

**Build** `one v41pf25_attn`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_attn_lane.py` checks dispatch.
Proposed GPU comparison checks FP16 bits against mode 3 on 65 and 4092 rows with masked picks.
Reject `BREAK=3` swapping adjacent scales.

**Credit** PLI Labs, Apache-2.0.
The separate fused prompt path adapts philbert440's deepseek-v4.1-v100, Apache-2.0.

### v41pf25_norm

**Source** `kernels/v41pf25/norm.cu` and `engine/src/vllm/models/deepseek_v41/norm_one.py`.

**Switch** `VLLM_V41_NORM_ONE=1` requires PyTorch 2.10.x.
Off uses `V41Norm` and separate window rotation and rounding.
The combined window path needs step angles.

**Contract** For 16 to 4096 contiguous FP16 rows of width 128, 512 or 1280, apply RMS normalization with epsilon `1e-20` and FP32 weights.
Add four FP32 square chains left to right, then combine lanes at distances 16, 8, 4, 2, 1.
Return FP16.
Window keys of width 512 also rotate 64 columns and round through E4M3 in groups of 128.

**Why** A warp keeps one row in registers through eight or ten operations that each used a launch.

**Record** Smaller batches used a different reduction and stayed separate.
At 1023 rows on a V100 the width-1280 norm took 86.7 to 6.0 µs and the window operation 147.7 to 6.4 µs.

**Port** Check the target PyTorch reduction order and preserve separate multiply and add instructions.
Use the stock operations if their order changes until the port matches them.

**Build** `one v41pf25_norm`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_norm_one.py` checks eligibility.
Proposed GPU test compares all output bits at 15, 16 and 1023 rows against the separate path and must detect `BREAK=2` reversing shuffle order.

**Credit** PLI Labs, Apache-2.0.
The reduction follows PyTorch 2.10 arithmetic.

### v41pf25_rows

**Source** `kernels/v41pf25/rows.cu` and `engine/src/vllm/models/deepseek_v41/rows_one.py`.

**Switch** `VLLM_V41_ROWS_ONE=1` covers 16 to 4096 rows.
The query needs step angles and the store needs `HOST_ROWS` with the chunk fitting the ring.
Off uses `_turn`, `_qdq` and `_insert_c`.

**Contract** Rotate FP16 `[T,heads,128]` queries in place and round through E2M1 with power-of-two scales per 32.
Pack valid completed FP16 rows of 512 as 256 E2M1 bytes then 32 E4M3 scales at `(position // ratio) % hot_rows` for ratio 1 or 2.
Host copying stays separate.

**Why** A warp covers a head or a full compressed row.
The old packing step assigned 128 threads to each group of 16.

**Record** At 4092 rows on one V100 the query step took 213.2 to 35.5 µs and packing took 365.4 to 19.7 µs.
All 84 comparison cases matched.

**Port** Preserve ties to even, the half rounding after rotation and low-nibble order.
Retune warps per block without allowing two valid rows to overwrite one slot.

**Build** `one v41pf25_rows`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_rows_one.py` checks wiring.
Proposed GPU test compares query bits and every ring byte across wrap and invalid rows.
Reject `BREAK=3` skipping half rounding and `BREAK=5` shifting the slot.

**Credit** PLI Labs, Apache-2.0.

### v41unit6

**Source** `engine/src/csrc/v41late6/settle.cu`, `engine/src/csrc/v41late6/balance.cuh`, `engine/src/csrc/v41unit6/choose6.cu` and `engine/src/csrc/v41turn6/turn6.cu`.

**Switch** `VLLM_V41_UNIT6=1` needs `LATE6`.
The default `QUICK6` takes the attention launch.
Clear `UNIT6`, `LATE6` and `CHOOSE6` together to use `v41slims` and separate gate and route operations.
With `UNIT6` off, retaining `LATE6` requests `v41late6.so` and retaining only `CHOOSE6` requests `v41choose6.so`.
Neither is in the manifest.

**Contract** Settle adds four ranks in order in FP32, rounds to half, mixes the residual and leaves `[6,20,26]` FP32 partials for the next router or attention to balance.
Route FP16 `[6,5120]` against BF16 `[384,5120]` in five ordered parts.
Rank `sqrt(softplus(dot)) + bias` with lower IDs winning ties.
Return int32 IDs and FP32 weights `[6,6]` from unbiased scores normalized to 1.5.
Inactive drafts copy row zero.

**Why** Of 80 blocks, 77 compute scores, two choose and one can finish the deferred coefficients.
Limiting weight reads to two experts ahead reduced stalls.

**Record** Fetching all weights together saved only 2.24 µs per layer.
The delivered router cut whole-layer replay on a V100 at 1530 MHz from 351.22 to 344.32 µs.

**Port** Recheck simultaneous residency of waiting and producing blocks for each launch.
Split production from selection if the grid cannot make progress.
Keep the weight denominator order `((0+4)+2)+((1+5)+3)` plus `1e-20`.

**Build** `one v41unit6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_late6.py` checks the handoff.
Proposed TP4 graph replay compares mix coefficients, IDs and weight bits to separate settle and routing across ties and inactive drafts.
Reject including bias in the normalized weights.

**Credit** PLI Labs, Apache-2.0.
The exchange follows the push protocol of the server and vLLM and mHC follows yangzhuxinyzx, Apache-2.0.
Combining the sum with mHC follows an idea from potatoesndbacon, MIT.

### v41best6

**Source** `engine/src/csrc/v41best6/best6.cu`.

**Switch** `VLLM_V41_BEST6=1` needs `INDEX_OWN6`.
Off restores the `v41index` merge after the same score, local choice and send.

**Contract** For six rows read up to 1024 pairs of place plus one and score order from each of four senders.
Select the best 512 by score then lower place.
Write ascending int32 `[6,512]` with `-1` padding and clear consumed mail.

**Why** A histogram finds the cutoff.
A bitmap ranks ties and then all selected places, avoiding repeated digit counts and a sort.

**Record** At 1024 places with one key per token, the V100 merge alone took 11.66 to 6.61 µs.
Whole-layer replay at 64,000 places saved 9.8 µs.

**Port** Recalculate dynamic shared memory for the bitmap at maximum width.
Check the opt-in limit and 1024-thread block size before capture.

**Build** `one v41best6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_own6.py` checks merge selection.
Proposed TP4 replay compares IDs and cleared slots against `index_merge` on repeated rows with ties across the cutoff.
Reject preferring larger tied places.

**Credit** PLI Labs, Apache-2.0.

### v41lean6

**Source** `engine/src/csrc/v41lean6/lean6.cu` and `engine/src/vllm/model_executor/kernels/v41lean6_bind.py`.

**Switch** `VLLM_V41_LEAN6=1` needs `SLIM6` and uses `SLIM_EXPERTS6` for shared gate and up.
Off uses `v41slim` on Q5_K.
The shipped `DENSE8` matrices bypass both.

**Contract** Six FP16 rows multiply Q5_K planes of low codes, high bits and step-offset pairs in tiles of 32 outputs.
Widths are `1280→8192` for `wq_b`, two `4096→1024` groups for `wo_a`, `2048→5120` for `wo_b` and two `5120→576` products for gate and up.
Sum FP32 chains within splits then splits in order and round to FP16.

**Why** Bit shifts and one half2 fused multiply-add decode the codes.
Rotating group assignments spreads the uneven tail across warps.

**Record** Instructions per 32 weights fell from 175 to 118.
A V100 layer replay fell from 318.55 to 315.07 µs with Q5_K.
The compiler fused away an attempted double-rounding fault.

**Port** Enforce `step × 2^20 ≤ 65504` and check half subnormals and 64 KiB dynamic shared memory.
Preserve four chains for `wq_b` and `wo_b` and two splits of eight chains for the other products.

**Build** `one v41lean6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_slim6.py` checks routing and scale limits.
Proposed test compares all four FP16 outputs bitwise to `v41slim` on real planes.
Reject clearing the fifth code bit.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Q5_K comes from ggml, MIT.

### v41near6

**Source** `engine/src/csrc/v41near6/near6.cu`.

**Switch** `VLLM_V41_NEAR6=1` needs `ATTN_FUSED`, `ATTN_PREP_DECODE`, `ATTN_POST_DECODE` and `STEP_ROPE`.
Off keeps separate preparation, cache insert, gather, cuBLAS products, sink softmax and inverse rotation.

**Contract** Layers 0 and 1 use FP16 `[6,16,512]` queries and `[6,512]` new keys.
Normalize, rotate and round window keys, update pages or the 256-row ring and attend to at most 128 keys including self.
Return inverse-rotated and rounded FP16 `[6,16,512]`.

**Why** Each block recomputes scores for eight heads to produce 128 columns independently.
Repeated work costs less than seven launches and intermediate writes here.

**Record** A tensor-core value product changed bits.
Four scalar FP32 chains over 32 keys each restored agreement.
V100 whole-layer replay fell from 334.55 to 310.51 µs.

**Port** Keep the score chain ascending by four, the softmax warp sums `(0+2)+(1+3)` and the value sums `((0+1)+2)+3`.
Time the stock products again where launch costs are lower.

**Build** `one v41near6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_near6.py` checks dispatch.
Proposed GPU test compares output and page or ring bytes across a wrap with masked rows.
Reject a tensor-core substitution for the scalar value chains.

**Credit** PLI Labs, Apache-2.0.

### v41wide6

**Source** `engine/src/csrc/v41wide6/wide6.cu` and `engine/src/vllm/model_executor/kernels/v41split_bind.py`.

**Switch** `VLLM_V41_WIDE6=1` needs `SPLIT_QKV6` and `QKV6` with `PAIR6` off.
Remove `wq_b` from `RAM_READ_AHEAD` for this plain build.
Clearing only `WIDE6` then selects the unlisted `v41split.so`.
Clear `RAM_QUARTERS`, `SPLIT_QKV6` and `WIDE6` together to use full local QKV and a separate norm.

**Contract** Each card multiplies FP16 `[6,5120]` by 448 of the 1792 Q8 output columns.
Scale each 32 weights, accumulate 128-wide groups `c, c+8, …` per chain, add chains 0 through 7 in FP32 and send FP16 packets to all four cards.
Return normalized queries `[6,1280]` and keys `[6,512]` on each.

**Why** Eight independent chains shorten serial tensor-core work.
Six collecting blocks poll four packets together while 28 blocks project.

**Record** On one V100 at 1530 MHz with `DOWN_Q5`, eight chains saved 1.81 µs per replayed layer over four.
Polling together saved 0.46 µs in a separate run with `DOWN_WIDE`.
Ten and twenty chains gave no gain.
Last bits can change.

**Port** The mailbox holds one launch.
Keep a TP4 sum on the same stream between uses and verify producers can run beside polling blocks.
Time local projection when peer transfers are slow.

**Build** `one v41wide6`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_split_qkv6.py` checks dispatch.
Proposed replay checks identical outputs across ranks and bounded error against FP64 projection and RMS normalization using the same decoded weights.
Reject swapping rank quarters.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.

### v41wide6_ahead

**Source** `engine/src/csrc/v41wide6/wide6.cu`, `engine/src/csrc/v41ahead/ahead.cuh` and `engine/src/vllm/model_executor/kernels/v41ahead.py`.

**Switch** `VLLM_V41_RAM_READ_AHEAD=wq_b=3@5,wo_a=4@5` selects this `AHEAD` build for `WIDE6` and the companion for `QUICK6`.
Remove just `wq_b=3@5` and its comma for plain `v41wide6`.
Keep `EVICT6` off.

**Contract** Same projection, mailboxes and output bits as `v41wide6`.
After a nominal 5 µs, 46 extra blocks read one 32-bit word per 32-byte sector over 3 MiB of the next `wq_b` matrix.
No output depends on these reads.

**Why** The split leaves SMs and memory bandwidth idle.
Loading into L2 in the same grid avoids a second stream and launch.

**Record** The compiler removed unused loads in an early trial.
A second stream lost 13 µs per layer.
In a six-row, 32-queue V100 replay the split alone with `3@5` cut 325.09 to 321.56 µs per layer.
Both reads together took 319.77 µs.

**Port** Replace the assumptions of 80 SMs, 6 MiB L2 and 1530 clocks per µs.
Inspect machine code for surviving loads and time through the following projection.

**Build** `one v41wide6_ahead`

**Proof** Shipped `engine/src/tests/models/test_v41_ram_read_ahead.py` checks plans.
Proposed graph test compares every output bit to plain `v41wide6`.
A build deleting the read in `engine/src/csrc/v41ahead/ahead.cuh` must fail the load check even though its numbers match.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.

### v41downq

**Source** `engine/src/csrc/v41downq/downq.cu`, `engine/src/csrc/v41downq/codes.cuh` and `engine/src/vllm/model_executor/kernels/v41downq_bind.py`.

**Switch** `VLLM_V41_DOWN_Q5=1` uses the shared expert's Q5_K down matrix when `DENSE8` is absent.
Clear `DOWN_WIDE` for this six-row multiply.
Clear both for the loader's FP16 linear path with `DOWN6` off.
The default `DENSE8` bypasses it.

**Contract** Each card takes 576 of 2304 inputs.
Store five code words and FP32 step scaled by `2^130` plus offset per 32 weights in `[160,18,32]` tile, group and lane order.
Multiply FP16 `[6,576]` to `[6,5120]` in one ascending FP32 chain of 144 steps of four.
Round once.
Other row counts or an explicit output buffer use `downq_whole` and a shared FP16 matrix.

**Why** A 576-wide slice crosses 256-weight GGUF block boundaries.
Repacking once makes those groups directly readable and cuts matrix traffic from 5.9 to 2.6 MB per layer per card.

**Record** With Q5_K, six V100 whole-layer trials at 1530 MHz saved 2.4 to 3.3 µs per layer against the served FP16 path while preserving output bits.

**Port** Keep `abs(step) < 0.25` and preserve subnormal FP32 inputs to the fused decode.
Check cuBLAS accumulation order before replacing the Volta instructions.

**Build** `one v41downq`

**Proof** Shipped `engine/src/vllm/models/deepseek_v41/six_rows.py` compares all expanded half bits to the loader at startup.
Proposed GPU comparison checks the six-row result against cuBLAS for every quarter.
Reject dropping the low bits carrying codes 30 and 31.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Q5_K comes from ggml, MIT.

### v41downw

**Source** `engine/src/csrc/v41downw/downw.cu` and `engine/src/csrc/v41downq/codes.cuh`.

**Switch** `VLLM_V41_DOWN_WIDE=1` needs `DOWN_Q5` and applies only without `DENSE8`.
Zero uses `v41downq` for the same six rows.
Full expansion still belongs to `v41downq`.

**Contract** Same packed Q5_K planes and FP16 `[6,576]` to `[6,5120]` product.
Each of 18 warps sums one group of 32 inputs in eight FP32 steps of four.
Add groups 0 through 17 in order then round to FP16.

**Why** Independent warp sums replace a single dependent chain.
All groups can fetch weights together and release their cache lines early.

**Record** One V100 layer replay at 1530 MHz saved 2.44 µs over `DOWN_Q5` alone.
On 4092 real rows from five layers the fraction differing from the correctly rounded result fell from 0.261–0.341% to 0.094–0.138%.
Last bits still differ.

**Port** Check residency of 576-thread blocks and the cost of staging partials in shared memory.
Keep the one-chain version when matching its bits is required.

**Build** `one v41downw`

**Proof** Proposed test decodes real GGUF weights independently and compares both paths to FP64 dots rounded to FP16 under a declared bound.
Reject omitting group 17 and check that no other group is duplicated.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Q5_K comes from ggml, MIT.

### v41keys

**Source** `engine/src/csrc/v41keys/keys.cu` and `engine/src/vllm/models/deepseek_v41/prompt_keys.py`.

**Switch** `VLLM_V41_PROMPT_KEYS=1` needs `TAIL6`, `DRAFT_CHAIN` and `DRAFT_CONTEXT_ROWS` with `MULTI_ROWS` off.
Zero retains the drafter's separate FP8 projections for prompt context.

**Contract** Expand merged byte codes minus 128 to FP16 `[3,1536,5120]`.
Multiply three FP16 taps of 1 to 4096 rows by cuBLAS into FP32.
Sum scaled taps in order, normalize, rotate and round through E4M3 in groups of 128.
Write three paged FP16 caches of width 512, skipping negative slots.

**Why** Reuse the merged draft matrix on every card.
A shared-memory transpose turns scattered stores into runs of 512 bytes.
The temporary matrix costs 45 MiB and the old projections release about 82 MiB per card.

**Record** On one V100, transposing cut unpack time from 1.074–1.081 to 0.082–0.096 ms.
All 320 rows took 0.431–1.250 ms over four laps.
Two laps shared the card.

**Port** Preserve the `TAIL6` byte permutation and keep scales outside the FP16 products.
Retune the transpose and compare against the stock path if scratch space is scarce.

**Build** `one v41keys`

**Proof** Proposed test checks every unpacked integer against independent byte decoding, then compares 320 rows of cache writes against the merged matrix with a stated reduction error bound.
Reject a transposed tap index and any write to a skipped slot.

**Credit** PLI Labs, Apache-2.0.
DeepSeek designed DSpark under MIT.

### v41place

**Source** `engine/src/csrc/v41place/place.cu`, `engine/src/csrc/v41place/pick.cuh` and `engine/src/vllm/model_executor/kernels/v41_index_place.py`.

**Switch** `VLLM_V41_INDEX_PLACE=1` needs `INDEX_PUSH`, `INDEX_LONG`, `ROWS_EXCHANGE`, `INDEX_PACKED` and `INDEX_FUSE=ilp4`.
Zero splits heads across cards and sums their partial scores at the row owner.

**Contract** For 16 to 4096 rows, 8192 to 524288 keys and ratio 1 or 2, exchange eight 68-byte queries and eight FP16 weights per row per card.
Each card scores a quarter of the keys with all 32 heads.
Use the eight-head order of `v41pf25_two` four times.
Match the engine's FP32 rank sum or NCCL's learned FP16 order.
Send finished FP16 scores for selection of 512 ascending int32 places per row with lower places winning ties and `-1` padding.

**Why** Reading each key on one card removes three reads and avoids sending four partials.
Short uneven sums with unknown order and 256 rows at up to 262144 keys stay on the old path.

**Record** For 893 rows on four V100s, one layer took 7.50 to 6.60 ms at 126852 keys and 24.0 to 19.2 ms at 380000 keys.
All 463996 tested score rows matched.

**Port** Relearn NCCL order and rerun `know_short_sums` for the new links and library.
Check the 8 MiB boundary, tiles divisible by 32 and the cost of exchanging queries.

**Build** `one v41place`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_place.py` compares the CUDA source on CPU to independent sums and catches `XBREAK=2` forcing one order.
Proposed TP4 test uses `INDEX_PLACE=check` for every score and compares picks to the off path across a partial tile.

**Credit** PLI Labs, Apache-2.0.
The rank order follows measurements of NVIDIA NCCL.

### v41few

**Source** `engine/src/csrc/v41few/few.cu`, `engine/src/vllm/model_executor/kernels/v41_few_rows.py` and `engine/src/vllm/models/deepseek_v41/dense8.py`.

**Switch** `VLLM_V41_FEW_ROWS=1` selects `FORMS` from 65 rows for QKV, gate and up, `wo_a` and `wq_b`.
Zero keeps the packed multiply or fixed cuBLAS there.
The shipped `DENSE8` still loads this library and directly selects forms 0 to 2 in `PROGRAMS` from seven rows.

**Contract** Multiply strided FP16 `[M,K]` by `[K,N]` per group to FP16 `[M,N]`.
Groups sit side by side, two for `wo_a`.
Require K divisible by 64 and N and row strides divisible by eight.
Accumulate one ascending FP32 chain in steps of four and round once.

**Why** cuBLAS tiles of 128 by 128 left most of 80 SMs idle on short products.
Four warps stage 64 inputs at a time for tiles of 64 by 64, 64 by 96 or 128 by 64.

**Record** On one V100 at 1053 MHz the grouped `wo_a` call at 128 rows took 0.165 to 0.075 ms and at 465 rows 0.227 to 0.162 ms.
The packed comparison matched at every count from 65 to 1100.

**Port** Recheck the SM70 restriction in `_library`.
Time each tile against `fixed_blas.EXACT` including unpacking and update both tables for the target card.

**Build** `one v41few`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_few_rows.py` runs the source on CPU and rejects `XBREAK=2` dropping the last 64 inputs.
Proposed GPU test compares bits to fixed cuBLAS by group at 64, 65, 128 and 129 rows with padded output strides.

**Credit** PLI Labs, Apache-2.0.

### v41winlane

**Source** `engine/src/csrc/v41winlane/winlane.cu` and `engine/src/vllm/models/deepseek_v41/window_lane.py`.

**Switch** `VLLM_V41_WINDOW_LANE=1` needs `STEP_ROPE`, `FUSE_ATTN_PREP`, `PREFILL_FUSED_ATTN`, `PREFILL_FUSED_MODE=3`, `ATTN_FUSED` and `FUSED_SPARSE=0`.
Off uses separate gathers, products and rotations.
`VLLM_V41_JOINED_SWIGLU=1` independently avoids copying gate and up apart.

**Contract** For 64 to 4096 prompt rows rotate FP16 `[T,16,512]` queries and attend to 128 window keys from layer 0 pages or layer 1's ring and new rows.
Use one FP32 chain in steps of four for each product and sum softmax warps as `(0+2)+(1+3)`.
Undo rotation and round through E4M3 over the query.
For 1 to 4096 rows the other launch splits FP16 `[T,1152]` in half and returns FP16 `[T,576]` from FP32 `SiLU(min(gate,10)) × clamp(up,-10,10)`.

**Why** One block per query keeps scores in shared memory and reads keys in place.
A final pass of 1 to 17 rows stays separate because cuBLAS changes its addition order there.

**Record** At 4092 rows on a 185 W V100 the two layers together took 9.13 to 2.19 ms.
All 4033 attention row counts matched for both layouts.
SwiGLU timing at 4092 rows was inconclusive.

**Port** Remap the Volta tensor fragments, preserve the lane reductions at distances 16, 8, 4, 2 and 1 and remeasure which tails need separate products.

**Build** `one v41winlane`

**Proof** Proposed replay compares bits to both switches off at 71, 81 and 82 rows across page and ring boundaries and on clipped gates and up values.
Reject `BREAK=7` moving key 77 and `BREAK=8` exchanging groups of four up values.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
Attention follows `v41pf25_attn` and SwiGLU follows the engine's `v41_shared_swiglu`.

### v41pf25_two

**Source** `kernels/v41pf25/index_two.cu`, `kernels/v41pf25/v41pf23_long.cu`, `kernels/v41pf25/v41pf23_index.cu` and `engine/src/vllm/model_executor/kernels/v41_index_long.py`.

**Switch** `VLLM_V41_INDEX_TWO=1` needs `INDEX_PUSH`, `INDEX_LONG` and `ROWS_EXCHANGE`.
It also selects `index_topk_few`.
`INDEX_PLACE` takes precedence.
Packed keys use `v41pf25_pack` for the push.
Clear `INDEX_PLACE`, `INDEX_LONG` and `INDEX_TWO` together for ordinary push and reduction.
Leaving `INDEX_LONG` alone requests `v41pf23_long.so`, absent from the manifest.

**Contract** For at least 128 rows in tiles of 32, 32769 to 524288 keys and ratio 1 or 2, dot FP16 `[T,8,128]` against FP16 `[K,128]`.
Round rectified dots to FP16 and multiply by FP16 `[T,8]` weights in half.
Add heads `h` and `h+4` in FP32, then pairs 0 through 3 in order.
Send FP16 partials to row owners.
Sum four ranks in FP32 below 8 MiB or in learned NCCL order in FP16 otherwise.
Pad odd widths to even and gather 512 picks per row.

**Why** One warp reuses keys across two panels of eight rows.
Grouping quarters from several blocks gives the picker enough rows to fill the card.

**Record** An early build rejected odd widths below 131072.
On four 185 W V100s at 893 rows and 63426 keys that build cut whole-layer selection from 4.6 to 3.5 ms.
The repair matched all 408 comparisons including odd widths.

**Port** Keep the manifest's `-DLEAST=(8*Keys)`.
Verify the 48 NCCL pieces, peer flags per eight rows and progress between blocks before changing the panel count.

**Build** `one v41pf25_two`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_push.py` checks row ownership and picks on CPU.
Proposed TP4 test disables `INDEX_PLACE` and `INDEX_PACKED` and uses `INDEX_LONG=check` at widths 32769, 131071 and 131072.
Reject `TBREAK=5` repeating the lower query panel.

**Credit** PLI Labs, Apache-2.0.
The rank order follows measurements of NVIDIA NCCL.

### v41pf25_pack

**Source** `kernels/v41pf25/index_packed.cu`, `kernels/v41pf25/index_two.cu`, `kernels/v41pf25/v41pf23_long.cu`, `kernels/v41pf25/v41pf23_index.cu` and `engine/src/vllm/model_executor/kernels/v41_index_packed.py`.

**Switch** `VLLM_V41_INDEX_PACKED=1` needs `INDEX_PUSH` and `INDEX_FUSE=ilp4`.
Clear `INDEX_PLACE` with it to restore `_unpack_index_keys` and FP16 scoring.
Below 8192 keys the copy stays.

**Contract** Each contiguous uint8 row of 68 bytes holds 128 E2M1 codes with the earlier value in the low nibble and four exponent bytes biased by 127, one per 32 values.
Decode 8192 to 524288 keys for eight rows at a time.
Use the FP16 queries, weights and head order of `v41pf25_two`.
Send FP16 partials to the same boxes or return local scores using a stride rounded up to 64 keys before trimming.

**Why** A table supplies the high bytes of half values for exponents at least −14.
Exponents −26 through −15 need FP32 decoding for small values.
This avoids a 256-byte copy per key, 128 MiB at maximum width.

**Record** One V100 push at 128 rows and 251130 keys took 1.387 ms from FP16 at 1185 MHz and 1.278 ms from stored keys at 1252 to 1260 MHz.
All 510 comparison cases matched.
A TP4 run matched 1026 selections per card up to 420388 places.

**Port** Check byte permutation and subnormal handling on the target.
Time unpack plus all pushes at matched clocks.
Keep both libraries' mailbox dimensions and flag offsets identical.

**Build** `one v41pf25_pack`

**Proof** Shipped `engine/src/tests/models/test_deepseek_v41_index_packed.py` checks dispatch and comparison to the unpacked copy on CPU.
Proposed GPU test clears `INDEX_PLACE`, compares every partial bit to unpacked scoring on both exponent paths and rejects `PBREAK=3` suppressing the small-value path.

**Credit** PLI Labs, Apache-2.0.

### v41five

**Source** `engine/src/csrc/v41five/five.cu` and `engine/src/csrc/v41five/card.h`.

**Switch** `VLLM_V41_BLOCK_CHECK=0.7` sets the draft temperature multiplier.
Set it to `0` for sequential `VLLM_V41_MAX_COUPLING=1` verification in `v41emc`.
Greedy and keyed checks bypass block verification.

**Contract** Four ranks check up to five int32 guesses against up to six FP16 target logit rows and five saved FP32 score rows per slot.
For target p and proposal q start at c = 1 and update `c = min(1, c p(x)/q(x))`.
With `S = sum(max(c p − q, 0))`, accept each shorter prefix with probability `S/(S + 1 − c)` or certainly when c = 1.
Use c for the full prefix.
Return the longest passing prefix plus a residual draw or a target draw after all guesses, as int64 IDs and an int32 total.

**Why** Sequential checks stop at a refusal.
Two launches normalize and judge all prefixes.
Key each draw by round start to avoid bias from reused noise.

**Record** Rejudging 25,571 public rounds gave 0.93% more tokens per round at 0.7 and 1.42% at 0.85.
Server speed was not measured alone.

**Port** Keep rank order, ties to lower IDs, one use per draw and the actual proposal scores from `v41guess6` or the built-in draw.
Replace 16-byte peer packets with collectives if direct delivery is unavailable.

**Build** `one v41five`

**Proof** Shipped `engine/src/csrc/v41five/test_five.py` takes `LIB cuda --full`.
It checks IDs and counts against FP64 and finite scores within 0.0002.
Use `--chain 200000` for the distribution.
Require `--expect-broken` to catch `-DBREAK_NO_SUBTRACTION`.

**Credit** PLI Labs, Apache-2.0.
Block verification by Sun et al., algorithm 2.
Speculative sampling by Leviathan et al. and Chen et al. Coupled draws follow TensorFold and Jay Leaton, Apache-2.0 and MIT.

### v41guess6

**Source** `engine/src/csrc/v41guess6/guess6.cu`, `engine/src/csrc/v41guess6/card.h` and `engine/src/vllm/models/deepseek_v41/guess6.py`.

**Switch** Off since 2026-12-29, so the full head is scored. To turn it on add `VLLM_V41_GUESS6=$MODEL_DIR/coarse-head/guess6.pt` to `scripts/engine_env.sh`.
Requires `VLLM_V41_DRAFT_TOKENS=1` and `VLLM_V41_MAX_COUPLING=1`.

**Contract** Normalize FP32 [5,5120] and project through 768 int8 directions to FP16.
Rank the interleaved vocabulary with 4-bit weights plus a 256-wide Markov term.
Rescore the best four warp winners per 752 words with the Q5_K head.
Save the actual mixed FP32 scores for sampling and return five int64 IDs across four ranks.

**Why** Two launches replace three.
Each card reads a 12 MB table and selected rows of a 124 MB head.
Contiguous 128-byte reads let a block reuse its Markov rows for all five draws.

**Record** With V100 memory at 1,053 MHz, head and draw on four cards fell from 274.2 to 214.8 µs per round.
Greedy agreement on 2,265 held-out positions was 77.13% versus 77.26% with the full head.
In the server the same greedy words took 1.74% more rounds with it (standard error 0.41; 104 texts, two starts with it and two without).

**Port** Check the file against the loaded head.
Remap the Volta MMA lanes and keep all 43 blocks resident per rank with about 94 KB shared memory each.
Split the launches if needed.

**Build** `one v41guess6`

**Proof** The shipped loader requires head row check error below 0.01.
Proposed FP64 replay compares saved scores and draws with the same leader rule and noise.
Resolve near ties at device precision.
Reject saving a rough score after sampling a rescored leader.

**Credit** PLI Labs, Apache-2.0.
DeepSeek DSpark, MIT.
Coupled draws follow TensorFold and Jay Leaton, Apache-2.0 and MIT.

### v41copies

**Source** `engine/src/csrc/v41copies/copies.cu` and `engine/src/csrc/v41copies/card.h`.

**Switch** `VLLM_V41_COPY_GUESSES=8` needs five DSpark guesses, `VLLM_V41_ACCEPT_SHARD=1` and `VLLM_V41_LOOKUP` off.
Set `0` to leave the guesses alone.

**Contract** Search the slot's int32 history for the longest earlier suffix match of 8 to 64 tokens, latest on ties.
If guess 1 agrees and no copied ID is the placeholder, replace int64 guesses 2 through 5, wrapping the continuation as needed.
Update sampled draw IDs and FP32 score rows to 0 at the copy and minus infinity elsewhere.
Preserve guess 1 and its scores.

**Why** Repeated passages supply four proposals without another model call.
Update only new history, reduce matches by length and position, and never condition copying on the later guesses.

**Record** The V100 test took 7 to 16 µs per round and found no errors on 520 full-size texts.
The writing gain was not measured alone.

**Port** Keep slot resets, the 64-bit unsigned maximum and identical history on every rank.
Stage host rows locally if mapped reads are slow.

**Build** `one v41copies`

**Proof** Shipped `engine/src/csrc/v41copies/test_copies.py` takes `COPIES cuda --full --law CHECK` with paths to `v41copies` and `v41five`.
It checks history, IDs and scores against `v41_shadow.goes_on` and tests the distribution.
Require `--expect-broken` to catch `-DBREAK_OLD_LAW`.

**Credit** PLI Labs, Apache-2.0.
DSpark by DeepSeek, MIT.
Speculative sampling by Leviathan et al. and Chen et al.

### v41settle5

**Source** `engine/src/csrc/v41settle5/settle5.cu` and `engine/src/csrc/v41settle5/card.h`.

**Switch** `VLLM_V41_DRAFT_SETTLE5=1` in `VLLM_V41_DRAFT_CHAIN=1`.
Set it to `0` for the two launches of `v41dk23.transition`.

**Contract** Take five FP16 rows of width 5120 or 15 routed rows plus five shared rows.
For experts add the three routes in order then the shared row in FP32.
Sum attention or expert parts by rank 0 through 3.
Embeddings skip the sum.
Update FP32 [5,4,5120] residuals, balance the next mix and return normalized FP16 [5,5120] or the final collapsed FP32 rows.

**Why** Five warps exchange packets while twelve mix residuals.
The last block to arrive balances the mix in the same launch.
Fused multiply-add and division can change low bits.

**Record** The three-layer drafter test on four V100s at 1,053 MHz memory fell from 1,061.6 to 991.0 µs per round.

**Port** Keep the two mailbox epochs and 64-column partial sums.
Require direct peers and room for all 40 blocks of 544 threads per card or separate the reduction and balance.

**Build** `one v41settle5`

**Proof** Proposed four-rank replay covers embedding, attention, experts and the final step.
Compare residuals, coefficients and output against FP64.
For each tensor allow at most 1.1 times the separate path’s worst relative L2 error and require identical ranks.
Reject omitting the shared row.

**Credit** PLI Labs, Apache-2.0.
The combined push sum and mHC idea also appears in potatoesndbacon’s maya-volta-deepseek, MIT.

### v41attend5

**Source** `engine/src/csrc/v41attend5/attend5.cu` and `engine/src/csrc/v41attend5/card.h`.

**Switch** `VLLM_V41_DRAFT_ATTEND5=1` in `VLLM_V41_DRAFT_CHAIN=1`.
Set it to `0` for separate projections, preparation and attention in `engine/src/vllm/models/deepseek_v41/draft_chain.py`.

**Contract** FP16 [5,5120] in and out.
Use block FP8 projections with one UE8M0 scale per 32×32, a 1280-wide query latent, RoPE and 16 heads of width 512.
Attend to 128 preceding positions in paged FP16 keys plus valid draft keys with a sink per head.
Negative slots contribute no key or answer.

**Why** One launch replaces seven.
Expanding attention from ten to 40 blocks reduced idle time.
Separate norm scratch fixed a race.
The four multiplies use 20, 5, 20 and 6 partial sums, changing low bits.

**Record** With `DRAFT_SETTLE5` on, three drafter layers on four V100s at 1,053 MHz memory fell from 1,020.5 to 869.3 µs per round.

**Port** Rework the MMA layout together with `engine/src/vllm/models/deepseek_v41/draft_pack.py`.
Keep the E4M3 rounding points.
Split at grid barriers unless all 64 blocks of 640 threads can run together.

**Build** `one v41attend5`

**Proof** Proposed replay covers missing pages and negative slots.
Compare keys and output against FP64, allowing at most 1.1 times the separate path’s worst relative L2 error for each.
Require exact masked zeros.
Reject including missing keys in softmax.
Run racecheck on norm scratch.

**Credit** PLI Labs, Apache-2.0.
DeepSeek DSpark, MIT.
Peuqui’s #2063 supplied the block FP8 tensor-core idea.

### v41draft5

**Source** `engine/src/csrc/v41draft5/draft5.cu` and `engine/src/vllm/model_executor/kernels/v41draft5_bind.py`.

**Switch** `VLLM_V41_DRAFT_SLIM5=1` in `VLLM_V41_DRAFT_CHAIN=1`.
Set it to `0` for dense8, open and attend in `v41dk23_ops`.
With `DRAFT_ATTEND5` on, the fused kernel handles attention when cache metadata exists.

**Contract** Multiply five FP16 rows of width 5120, 4096, 2048 or 1280 by one or two packed E4M3 planes with UE8M0 scales per 32×32.
Sum in increasing K then warp order in FP32 and round to FP16.
The router selects three of 128 per row alongside shared gate and up.
Window attention maps [5,8192] queries to FP16 rows of the same shape.

**Why** Five dense programs competed for instruction cache.
One 7.7 KB program serves the main widths.
The 576-wide multiply stayed with dense8 to save 6 µs per layer.

**Record** With fused attention on one V100, 20 alternating laps of three layers gave 670.2 µs with the old programs, 673.8 with every width replaced and 657.9 with width 576 left out.

**Port** Preserve lane permutations, row strides, power-of-two rescaling and lower-ID ties.
Time native FP8 against these programs with the full drafter running.

**Build** `one v41draft5`

**Proof** For a proposed replay disable fused attention and down to expose the individual calls.
Compare dense rows, attention, route weights, grouped IDs and offsets byte for byte with `v41dk23`.
Reject a build that exchanges the middle two bytes of each four-code group.

**Credit** PLI Labs, Apache-2.0.
DeepSeek DSpark, MIT.
Peuqui’s #2063 supplied the block FP8 tensor-core idea.

### v41down5

**Source** `engine/src/csrc/v41down5/down5.cu` and `engine/src/csrc/v41down5/card.h`.

**Switch** `VLLM_V41_DRAFT_DOWN5=1` in `VLLM_V41_DRAFT_CHAIN=1`.
Set it to `0` for separate SwiGLU, routed down and shared dense8 calls.
With a shorter table the separate routed multiply uses `v41kept5`.

**Contract** FP16 [20,1152] holds gate and up for 15 routes then five shared rows.
Cap gate at 10, clamp up to ±10, apply SwiGLU and FP32 route weights before rounding to FP16.
Multiply 576 columns by routed MXFP4 or shared block FP8 and restore FP16 [20,5120] in route order.
Add eight routed or nine shared FP32 parts in order.

**Why** Each block forms up to eight rows of activations in shared memory for 64 outputs.
Four partial sums for the shared matrix changed the result.
Nine restored the reference bytes.

**Record** Little changed in the expert half alone.
With fused settle and attention on four V100s at 1,053 MHz memory, 32 laps of three layers gave 869.5 versus 852.7 µs per round.

**Port** Retile the Volta MMA instructions with their packed inputs.
Preserve the short last K group and the shared matrix's nine parts.

**Build** `one v41down5`

**Proof** Proposed replay compares all 20 rows byte for byte with the three calls, including repeated experts, unequal route weights and clipped inputs.
Reject a build that sums the shared matrix in four parts.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
QPN and grouped SM70 MoE via Peuqui from Dennis Vertzyas and v100-skinny contributors, MIT.
See `engine/src/csrc/v41down5/LICENSE.v100-skinny`.

### v41quick6 and v41quick6_ahead

**Source** `engine/src/csrc/v41quick6/quick6.cu`, `engine/src/csrc/v41late6/balance.cuh` and, for `-DAHEAD`, `engine/src/csrc/v41ahead/ahead.cuh`.

**Switch** `VLLM_V41_QUICK6=1` needs `VLLM_V41_TURN_ATTEND6=1` and excludes `VLLM_V41_TURN2`.
`VLLM_V41_RAM_READ_AHEAD=wq_b=3@5,wo_a=4@5` selects `v41quick6_ahead`.
Keep only `wq_b=3@5` for `v41quick6`.
Then set `VLLM_V41_QUICK6=0` for `turn6` in `v41unit6` with `LATE6` and `UNIT6` on.

**Contract** Take FP16 queries [6,16,512] and KV [6,512], consecutive int64 positions, validity and int32 [6,512] selections with −1 for missing keys.
Attend to 128 window keys and 512 packed 288-byte keys with sinks.
Return FP16 window keys [7,512] with a zero tail and inverse-rotated E4M3-rounded FP16 [6,16,512].
Update the [256,512] ring when insertion is enabled.
Sum products by ascending fours and softmax groups as (0 + 2) + 1.

**Why** Four warps multiply while four fetch and unpack.
After about 5 µs, 19 extra blocks read up to 4 MiB of wo_a in 32-byte sectors.
A conditional store keeps the compiler from dropping those loads.

**Record** In a 40-layer graph on one V100 with resident experts and expert prediction, QUICK6 reduced 348.69 to 345.40 µs per layer.
With 8-bit matrices, both read-ahead kernels together reached the CPU request 5.9 µs earlier per layer.
The wo_a gain was not measured alone.

**Port** Allow 60 attention blocks to run together with 92 KiB shared memory each.
Budget another block for mHC balance and 19 for prefetch.
Retune the 6 MiB cache budget and 1,530 cycles per µs in `engine/src/vllm/model_executor/kernels/v41ahead.py`.

**Build** `one v41quick6` and `one v41quick6_ahead`

**Proof** Shipped `engine/src/tests/models/test_v41_ram_read_ahead.py` checks plans.
Proposed replay compares both builds with `v41unit6` across ring wrap.
Require identical output, keys, ring and coefficients, scores reset to `0xffffffff` and zero counters.
Reject a stale score and use memcheck to catch a read past a plane.

**Credit** PLI Labs, Apache-2.0.
The cache strategy draws on kklouzal’s TensorFold, Apache-2.0.

### v41quarter

**Source** `engine/src/csrc/v41quarter/quarter.cu`, `engine/src/csrc/v41quarter/quarter.h` and `engine/src/vllm/models/deepseek_v41/quarter_qkv.py`.

**Switch** `VLLM_V41_RAM_QUARTERS=1` needs `VLLM_V41_SPLIT_QKV6=1`, `VLLM_V41_QKV6=1` and `VLLM_V41_PROMPT_CACHE` off.
Set it to `0` to keep complete matrices on every rank.

**Contract** Concatenate the 40 Q8 tiles of wq_a and 16 of wkv, each 32 columns by 5120 inputs with 163,840 code bytes and 20,480 scale bytes.
Rank r owns tiles 14r through 14r + 13, all codes then all scales.
Gather either matrix or both from four peer buffers into separate code and scale planes in 16-byte words.

**Why** Six-row projections already read only local tiles.
Prompts and shorter steps can reconstruct one layer at a time in a single buffer shared by all 40 layers.

**Record** Startup freed 285 MiB per card.
Fetching both matrices on four V100s together took 114.9 to 118.1 µs per layer, about 4.6 ms for 40 layers.

**Port** Keep fetch and consumer on one stream and prevent address-based weight caching.
Check peer bandwidth and the SM70 guard in `engine/src/vllm/model_executor/kernels/v41quarter_bind.py`.
Prefer full copies when links are slow and space allows.

**Build** `one v41quarter`

**Proof** The loader compares fetched and loaded planes.
Compile shipped `engine/src/csrc/v41quarter/check.cpp` with `g++ -std=c++17 -O1 -fsanitize=address,undefined`.
Require zero wrong words of 645,120 for both fetch modes.
With `-DQUARTER_BREAK=2` the displaced scales must fail on 71,680 words.

**Credit** PLI Labs, Apache-2.0.
The Q8 weights use ggml’s quantizer, MIT.

### v41kept5

**Source** `engine/src/csrc/v41kept5/kept5.cu`, `engine/src/csrc/v41ram/fp4.cuh` and `engine/src/vllm/models/deepseek_v41/draft_experts.py`.

**Switch** `scripts/engine_env.sh` sets `VLLM_V41_RAM_DRAFT_EXPERTS` to `config/draft-experts.json` for `VLLM_V41_DRAFT_CHAIN=1`.
Remove that assignment for all 128 experts per layer and `v41dk23.expert`.
With `DRAFT_DOWN5` on, only the up call uses `v41kept5`.

**Contract** The three layers keep 119, 100 and 69 experts in ascending ID order.
Reorder router rows to match and mask the rest with minus infinity.
Three routes per row index compact MXFP4 tables with one scale per 32 inputs.
Up maps FP16 [5,5120] to [15,1152], down maps [15,576] to [15,5120].
Merge eight FP32 partials in warp order.

**Why** Fixed tables waste space needed by target experts.
Compact indices preserve the router shape.
Mark single-use weight loads for early cache eviction.

**Record** Keeping 288 of 384 saved 430 MiB per card.
The three-layer test added 1.2 µs per round within a 1.8 µs spread.
The 192-expert quality test was inconclusive.

**Port** This entry uses CUDA 12.8.
Preserve the router digest check, 16-input lane packing and the down multiply's final single group when changing MMA shape.

**Build** `one v41kept5`

**Proof** For a proposed replay disable `DRAFT_DOWN5`, mask the same omitted IDs in the full table and compare both multiplies byte for byte after remapping routes.
Exercise 3 and 128 entries and a nonconsecutive subset.
Reject a build that uses original IDs as compact offsets.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
QPN and grouped SM70 MoE via Peuqui from Dennis Vertzyas and v100-skinny contributors, MIT.
See `engine/src/csrc/v41ram/LICENSE.v100-skinny`.

### v41ram_room

**Source** `engine/src/csrc/v41ram/room.cu`, `engine/src/vllm/model_executor/layers/fused_moe/experts/v41ram/lent.py` and `engine/src/vllm/model_executor/layers/fused_moe/experts/v41ram/holes.py`.

**Switch** `VLLM_V41_RAM_PROMPT_ROOM=1` lends expert space to prompts.
`VLLM_V41_RAM_HOLES=1` reclaims weight gaps and needs `VLLM_V41_RAM_SPARE_MIB` and `VLLM_V41_RAM_CHAT_PAGES=1`.
Each accepts `0` for ordinary Torch allocation.
The ask path still loads this library.

**Contract** Lend one contiguous tail of the expert pool per worker.
Order all borrowing streams after the prior use and wait for all of them before reuse.
Refuse a live loan at return.
Keep tensors up to 1 MiB outside the loan.
Overflow uses device memory up to the limit then mapped host memory.

**Why** Torch retains partly used weight segments.
Mapping each 2 MiB page separately lets the allocator release whole unused pages without moving any live weight.

**Record** On a V100 the allocator reclaimed 720 MiB in 21 gaps and 2,200 MiB in empty segments.
The overflow test ran on one card.

**Port** Check CUDA virtual memory granularity, mapped host access and Torch memory pool hooks.
Link the driver with `-lcuda`.
Copy peer weights out before unmapping.

**Build** `one v41ram_room`

**Proof** Shipped `engine/src/tests/models/test_v41_ram_holes.py` models Torch and catches release of a page shared with a weight.
Proposed device test compares two streams with ordinary allocations byte for byte and checks adjacent weights.
Delay a writer to expose a missing final wait.

**Credit** PLI Labs, Apache-2.0.

### v41ram_card

**Source** `engine/src/csrc/v41ram/card.cu`, `engine/src/csrc/v41ram/fp4.cuh`, `engine/src/csrc/v41ram/pool.h`, `engine/src/csrc/v41ram/share.h` and `engine/src/csrc/v41ram/mailbox.h`.

**Switch** Required by `VLLM_V41_RAM_MISS=ask`.
`VLLM_V41_RAM_SHARE=learn` divides missing experts between CPU and cards.
Set it to `0` for whole misses on the CPU.
Resident experts still run here.

**Contract** For R from 1 to 6 take FP16 [R,5120], int32 IDs and FP32 weights [R,6].
On a miss each rank posts 1280 columns and rank 0 posts routes before the system fence and bell.
Run MXFP4 gate and up, clipped SwiGLU and down.
Sum routes in order in FP32, add the CPU answer only in the rank's quarter and round to FP16 before the four-rank sum.
Dead drafts give zero.

**Why** Whole transfers stall a round.
Give the cards a budget of 32-column groups, favoring experts with more rows.
Read those prefixes over PCIe alongside resident work.
The CPU computes the rest.
No misses means no wait.

**Record** Learned sharing on four V100s with a quiet host cut layer time from 801 to 655 µs with three misses and 3,058 to 2,366 µs with twelve.
Memcheck on the compressed store ran out of memory and was inconclusive.

**Port** Preserve 64-bit byte offsets and host visibility before signaling.
Retile the Volta MMA and repack the store together.
Remeasure the split on the new CPU and bus.

**Build** `one v41ram_card`

**Proof** Shipped `engine/src/tests/v41ram/test_program.py` needs four V100s and `--program`, `--lane`, `--store`, `--replay` captures and `--libs`.
Use `--shares 4 19 --broken 8` with a separate `-DBREAK=8` build at `broken/b8.so` and its digest.
Worst relative row L2 error against FP64 must stay within 1.1 times the all-resident maximum.
Skipping a promised block must exceed it.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
QPN and grouped SM70 MoE via Peuqui from Dennis Vertzyas and v100-skinny contributors, MIT.
See `engine/src/csrc/v41ram/LICENSE.v100-skinny`.

### v41ram_prompt

**Source** `engine/src/csrc/v41ram/prompt.cu`, `engine/src/csrc/v41ram/fp4.cuh`, `engine/src/csrc/v41ram/pool.h` and `engine/src/csrc/v41ram/scale_word.h`.

**Switch** Required by `VLLM_V41_RAM_MISS=ask`.
`VLLM_V41_RAM_TURNS=1` lets the CPU take misses with few rows.
Set it to `0` to bring missing experts to the cards in passes.
`VLLM_V41_RAM_SWEEP=8` shares a layer's transfers across up to eight chunks.
Set it to `0` for one chunk.

**Contract** For 1 to 4096 FP16 rows of width 5120 take six int32 IDs and FP32 weights per row.
Look up each ID in the layer's int32 table of 384 expert locations.
Skip values at or above the pool size.
Compute MXFP4 gate and up, clipped SwiGLU and down.
Accumulate weighted routes in order per pass, add pass sums in FP32 and round once to FP16.

**Why** Choosing tiles by row count lost time on sparse passes.
Count resident routes instead.
Below 7200 use 32-row tiles and 16 warps per SM, otherwise 40 rows and eight warps.
Serve large tiles early.

**Record** Alternating builds on one V100 with 4092 rows and all 384 experts cut layer 11 from 10,913 to 9,426 µs and layer 12 from 10,788 to 9,458 µs.

**Port** Retune the 80-SM work queue, 1024-thread planner and crossover.
Widen the 32-bit offsets in units of eight bytes before exceeding 7570 places.

**Build** `one v41ram_prompt`

**Proof** Shipped `engine/src/tests/v41ram/test_prompt.py` needs a V100, `--libs` and `--native` pointing to `exl3_native.so`, absent from the manifest.
It compares full, partial and three-pass results bit for bit with native rows and ordered sums.
Swapping two active experts must change the output.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
QPN via Peuqui from Dennis Vertzyas and v100-skinny contributors, MIT.
See `engine/src/csrc/v41ram/LICENSE.v100-skinny`.

### v41ram_mover

**Source** `engine/src/csrc/v41ram/mover.cpp`, `engine/src/csrc/v41ram/moves.h` and `engine/src/csrc/v41ram/moves_file.h`.

**Switch** `VLLM_V41_RAM_KEEPER=1` follows changes in expert use.
For the fixed set left by the last prompt, set `VLLM_V41_RAM_KEEPER`, `VLLM_V41_RAM_CHATS` and `VLLM_V41_RAM_SWEEP` to `0`.
Clear `VLLM_V41_RAM_HURRY`, `VLLM_V41_RAM_PAUSE`, `VLLM_V41_RAM_PIECES` and `VLLM_V41_RAM_FORGET`.
Restart the CPU program and workers.

**Contract** All four workers apply the same prefix of the keeper's log per step to an int32 [40,385] table.
Copy 4,538,368 bytes per rank to a free place.
Show it only after all four copies finish.
After hiding it, wait for all prior readers before reuse.
Suspend moves during prompt loans.

**Why** Whole records compete with CPU requests.
`VLLM_V41_RAM_PAUSE=256` and `VLLM_V41_RAM_PIECES=3,60` allow three 256 KiB pieces in flight.
After 60 µs pause new pieces except urgent moves and those ahead of them.

**Record** At 200 W per V100 and 1,053 MHz memory, eight whole transfers in flight with 96 free places cost 35.0 ms per round versus 24.2 with selective copying.
Several settings changed together in `docs/tried.md`.

**Port** This is a C++20 x86-64-v3 host library.
Preserve pinned table copies, CUDA event order and the runtime function signatures.
Retune piece size and overlap for the bus.

**Build** `one v41ram_mover`

**Proof** Shipped `engine/src/csrc/v41ram/checks/mover_broken.sh` takes a work directory and simulates a card to catch completion before the last piece.
With real records and captured routes, `engine/src/tests/kernels/v41ram/mover_card.py` checks table agreement and 64 words per place before and after each round.
It also needs `fake.so` from `engine/src/tests/v41ram/fake.cpp`.

**Credit** PLI Labs, Apache-2.0.

### v41board

**Source** `engine/src/csrc/v41board/v41board.cu` and `engine/src/vllm/model_executor/kernels/v41_board.py`.

**Switch** `VLLM_V41_BOARD=1` replaces NCCL on four cards.
For `0` to use NCCL or `check` to run both, remove `VLLM_V41_THREAD_STACK=168` to restore the default.
NCCL needs at least 832 bytes here.

**Contract** Gather contiguous bytes or exchange unequal parts between four ranks.
For 1 to 21,000,000 FP16 values scatter and sum then collect.
Add as ((a + b) + c) + d in FP16 with the piece's rank order from `nccl_channels` and `ORDERS`.
Gather then add one FP32 value or up to 4096 integers.

**Why** An 8 MiB mailbox per card replaces NCCL buffers.
Pipeline 16 KiB pieces and fence before raising flags.
Four slots per peer prevent overwrite where three can race.
Counters persist across graph replays.

**Record** Four V100s with 168-byte stacks freed 428 MiB per card including stack savings.
A 164 KB graph call took 12.2 µs versus NCCL's 24.7.
At 10 MB the exchange lost, 379 versus 324 µs.

**Port** Prefer NCCL without full peer access.
Check the SM70 guard and fit up to 40 simultaneous blocks of 512 threads.
Verify rank order on the new wiring.
The table models NCCL 2.27.5 with two links per pair.
Another board differed in low bits.

**Build** `one v41board`

**Proof** Shipped `VLLM_V41_BOARD=check` compares bytes outside graph capture.
Proposed test compares graph replays of unequal transfers and cancellation-sensitive sums with NCCL on the matching board.
Require a mismatch when `-DBREAK=1` replaces `-DBREAK=0` and swaps the last two additions.

**Credit** PLI Labs, Apache-2.0.
NVIDIA NCCL supplied the observed sum order.
Peer buffers use vLLM’s custom all-reduce support through the server, with contributions from SGLang, Apache-2.0.

### v41lean8

**Source** `engine/src/csrc/v41dense8/lean8.cu` and `engine/src/csrc/v41dense8/lean8.cuh`.
See `engine/src/vllm/model_executor/kernels/v41dense8_bind.py` and `engine/src/vllm/models/deepseek_v41/dense8.py`.

**Switch** `scripts/engine_env.sh` sets `VLLM_V41_DENSE8` to the converted file after it reads the profile.
An empty path there selects GGUF Q5_K in a test copy.
That changes weights.
Use the drafter's `v41dk23_ops` dense8 operation for matched addition order or FP32 multiplication of the same decoded weights with a written error rule.

**Contract** Multiply contiguous FP16 `[M,K]`, M=1…6, by one or two packed FP8 matrices described in `v41unpack8`.
Output FP16 `[M,N]` per matrix.
Inputs can be shared or adjacent.
For K=1280,4096,2048,5120,576 use 64 inputs per group and 4,8,4,8,9 chains respectively.
K=5120 uses two splits.
Others use one.
Chain c takes groups c, c+chains and so on within a split.
Accumulate FP32 in four-input MMA steps, rescale at block changes, add chains in order then splits in order and round once to half.

**Why** A prompt-sized FP16 expansion wastes traffic at six rows.
Read packed weights once, overlap the next load and keep the scale in the sum.

**Record** Adapted the `v41lean6` loop to the drafter's byte order.
The `FORMS` note in `v41dense8_bind.py` records a V100 whole-layer replay at 346.5 µs with groups of 64 versus 352.4 µs with 128 on the four larger forms.
The kernel gain was not measured alone.

**Port** Replace the 80-SM scheduling skew, validate dynamic shared memory and retile `m8n8k4` together with the fragment loader.
Try decoded cuBLAS for larger M.
Keep the direct path only where its conversion savings survive layer timing.

**Build** `one v41lean8`

**Proof** Replay each form and both planes, compare exact sums for matched ordering, and recover weights with unit inputs.
A scratch build omitting the last chain must fail on a nonzero contribution.

**Credit** PLI Labs and vLLM contributors, Apache-2.0.
DeepSeek weights, MIT.
Peuqui's block-FP8 tensor-core idea for the draft path.

### v41unpack8

**Source** `engine/src/csrc/v41dense8/unpack8.cu`, `engine/src/vllm/model_executor/kernels/v41dense8_bind.py` and `engine/src/vllm/models/deepseek_v41/draft_pack.py`.

**Switch** The launcher's `VLLM_V41_DENSE8` path selects the FP8 matrices.
Above six rows unpack for the prompt multiply.
Clearing that path restores the GGUF route.
To judge the same weights, independently decode the original E4M3 file.

**Contract** One or two banks contain contiguous uint8 codes `[N/32,K/16,32,16]` and scale bytes `[N/32,K/32]`.
Each lane L selects output `(L&3)+4*(L>>4)+8*((L>>2)&3)` within a tile.
Bytes within each group of four represent input offsets 0,2,1,3.
Use finite E4M3FN codes.
The serving wrapper `v41dense8_bind.pack` requires scale bytes 112 through 134 for exact half conversion.
Compute `float(code) * 2^(scale-127)` exactly, transpose and concatenate into FP16 `[K,sum(N)]`.
K is a positive multiple of 64.
Each N is a multiple of 32.
K and total N are at most 65536.
The destination stride is even, in halves, and at least the width.

**Why** A separate transpose and scale pass would write the weights twice.
Each thread permutes bytes for two adjacent columns, moves sign and magnitude into half words and compensates for the factor of 256 in the exponent.

**Record** The 26 December 2026 single-V100 weight check covered 240 matrices in four partitions each, including subnormals, bit for bit.
Speed was not measured alone.

**Port** Keep signed zero, subnormals and the E4M3FN maximum.
Try the unchanged CUDA arithmetic with four warps per block.
Compare a native conversion only after checking every bit.

**Build** `one v41unpack8`.
For a different card see [Single-card dense test](#single-card-dense-test).

**Proof** Use `v41dense8_bind.pack` on real weight and scale bytes.
If calling `draft_pack.pack_dense8` directly, check every scale byte is 112 through 134.
That shared packer accepts 1 through 246 for other uses.
Decode the unpermuted original with `weight.view(torch.float8_e4m3fn).float()`, expand scales 32 times along each axis, multiply in FP32, transpose and cast to half.
Compare uint16 words including padding sentinels.
In a temporary source copy replace `- 104u` by `- 105u`.
The comparison must detect the halved nonzero weights.

**Credit** PLI Labs, Apache-2.0.
DeepSeek, MIT.
The source pack is credited to LibertAIDAI in [CREDITS.md](CREDITS.md).

### v41ram

**Source** `engine/src/csrc/v41ram/main.cpp`, `engine/src/csrc/v41ram/store.cpp`, `engine/src/csrc/v41ram/lane.cpp`, `engine/src/csrc/v41ram/lane_kernel.h`, `engine/src/csrc/v41ram/turn.cpp`, `engine/src/csrc/v41ram/keeper.cpp` and `engine/src/csrc/v41ram/mailbox.h`.

**Switch** This CPU program is required for `VLLM_V41_RAM_MISS=ask` with `VLLM_V41_RAM_PLACES=3840` at startup.
`bash scripts/ram.sh load` fills the store in tmpfs.
The server starts the program with `--lane`, adds `/turns=1` for prompt work and `--keeper` for background moves.

**Contract** Store v3 holds 40 layers × 4 ranks × 384 records of 4,538,368 bytes, then two FP32 factors per record.
Gate and up codes precede their scales, then down codes and scales.
Each 64-bit scale word packs a 4-bit minimum exponent and up to twenty 3-bit differences.
On four equal mailbox v2 bells process 1 to 6 FP16 rows of width 5120, excluding the groups assigned to cards.
Publish weighted FP16 sums in four 1280-column parts before signaling.

**Why** Compute missing MXFP4 experts in RAM.
Scale inputs to int16 per 32, form exact integer dot products and accumulate in FP32.
Clipped SwiGLU connects the 2304 inner columns to the down projection.

**Record** On busy Zen 2 cores the median for one expert and one row fell from 1.44 to 0.53 ms on eight threads and to 0.40 on sixteen.
Reading alone took 0.37 ms.

**Port** The static C++20 build needs x86-64-v3 with AVX2, FMA and F16C.
Match threads to NUMA placement and retune prefetch.
Keep store offsets, scales and mailbox layout identical on both sides.

**Build** `CXX=g++-13 bash engine/src/csrc/v41ram/build.sh "$BUILD_DIR/bin/v41ram"` with an absolute build directory.

**Proof** With the store loaded and server stopped, shipped `bash scripts/ram.sh check` uses `tools/check_processor.cpp` to compare all 40 layers against FP64 from the packs.
Require relative row L2 error at most 0.001 and exact zeros for empty rows.
For a proposed negative test repeat with the low nibble decoded incorrectly as in `engine/src/tests/kernels/v41ram/lane_right.sh`.

**Credit** PLI Labs, Apache-2.0.
DeepSeek MXFP4, MIT, via LibertAIDAI.
The CPU expert precedent is potatoesndbacon’s maya-volta-deepseek, MIT.
The store follows Dennis Vertzyas’s v100-skinny QPN order, MIT.

## Engine extensions

These are the other native libraries in the sm_70 engine wheel.
They are selected by `engine/src/setup.py` and `engine/src/CMakeLists.txt`.
Some belong to other models supported by the fork.
Their presence does not show that DeepSeek calls them.
There is no per-library off switch in the build recipe.
For a failing operation isolate the dispatcher call, omit it from the test and use the reference below.
Look up each registered operator and its full signature with `git grep -n -F 'OPERATOR' -- engine/src`.
The paths in this section start under `engine/src/`.
`ops/` below means `csrc/sm70_turbomind/ops/`.

After the wheel's CMake configure step use a disposable build tree.
Define this function once after sourcing `scripts/common.sh`.

```bash
wheel_target() (
  set -eu
  target=$1
  set -- "$BUILD_DIR"/engine/build/temp.*/CMakeCache.txt
  test "$#" -eq 1 && test -f "$1" || exit 2
  PATH="$VENV/bin:$CUDA_128/bin:$PATH" CUDA_VISIBLE_DEVICES= \
    "$VENV/bin/cmake" --build "$(dirname "$1")" --target "$target" -j 1
)
```

This compiles a target and its dependencies.
It does not install a wheel.
Use the full build for an integrated test.
`triton_kernels` is a fetched package.
JIT programs compile when specialized.
Trace a JIT failure to the decorated Python function and the exact argument types and strides.
Run it against the unfused operation before and after graph capture.
Poison a masked lane and check that it cannot change a live result.
The package is MIT.
The installed compiler version is pinned separately in `config/requirements.txt`.

Three more libraries enter the wheel through `bundle_flash_attn_v100` and `bundle_flash_qla_sm70` in `engine/src/setup.py`.
They use separate builds.
From the root, after sourcing `scripts/common.sh`, use this helper on the original target.
It selects one extension in a temporary copy of the package and prints the output directory.
Use the complete wheel build to package it and remove build paths.

```bash
bundle() (
  set -eu
  export CUDA_HOME="$CUDA_128" PATH="$VENV/bin:$CUDA_128/bin:$PATH"
  export CC=gcc-14 CXX=g++-14 CUDA_VISIBLE_DEVICES= MAX_JOBS=1 TORCH_CUDA_ARCH_LIST=7.0
  stage=$(mktemp -d)
  echo "$stage"
  case "$1" in
    flash_attn_v100_cuda|paged_kv_utils)
      cp -R engine/src/flash-attention-v100 "$stage/flash"
      cd "$stage/flash"
      grep -Fq 'ext_modules=get_ext_modules(),' setup.py
      sed -i 's/ext_modules=get_ext_modules(),/ext_modules=[e for e in get_ext_modules() if e.name == os.environ["ONE_EXT"]],/' setup.py
      ONE_EXT="$1" "$PY" setup.py build_ext --inplace
      ls "$PWD/$1"*.so ;;
    flash_qla_sm70_gdn_strided)
      "$PY" - "$stage" "$1" <<'PY'
import sys
from torch.utils.cpp_extension import load
src = "engine/src/flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu"
mod = load(name=sys.argv[2], sources=[src], build_directory=sys.argv[1],
           extra_cuda_cflags=["-O3"], extra_cflags=["-O3"], with_cuda=True)
print(mod.__file__)
PY
      ;;
    *) exit 2 ;;
  esac
)
```

### _C


**Source** `csrc/torch_bindings.cpp`, `csrc/custom_all_reduce.cuh`, `ops/gguf_dense_segments_sm70.cuh` and `ops/gguf_dequant_sm70.cu`.

**Switch** Core registration.
Use direct Torch arithmetic and explicit rank gathers for the tested call.

**Contract** The dense restore consumes packed codes and statistics and emits FP16 `[K,N]`.
The peer sum consumes one equal-sized contribution per rank.
Keep its exact reduction tree and stream fences.

**Why** Direct loads avoid unpack buffers.
Peer stores avoid an extra collective launch.

**Record** The fork added Volta-specific paths to the vLLM operators.
Separate history not recorded.
Gain not measured alone.

**Port** Check the `_C` dispatch before changing a side library.
Try library GEMM and an ordered gather on devices without peer access.

**Build** `wheel_target _C`

**Proof** Compare a whole matrix and a four-rank cancellation case with the independent references.
Reject swapped high bits or an omitted rank.

**Credit** vLLM, the server's authors, OpenMMLab, Shanghai AI Laboratory and SGLang Team, Apache-2.0.
Dennis Vertzyas and v100-skinny contributors and ggml, MIT.

### _C_stable_libtorch


**Source** `csrc/libtorch_stable/torch_bindings.cpp` and `csrc/libtorch_stable/activation_kernels.cu`.

**Switch** Registered stable Torch operations.
Isolate the selected op and compare its Torch expression.

**Contract** For gated SiLU, split the last dimension `2D` into gate and value and return `silu(gate)*value` with width D in the input dtype.

**Why** The fused pointwise pass avoids materializing the activation.

**Record** Stable API registration.
Tuning history not recorded.
Gain not measured alone.

**Port** Match the Torch ABI and vector alignment.
Try compiled Torch for odd widths.

**Build** `wheel_target _C_stable_libtorch`

**Proof** Compare against separate activation and multiplication at real widths.
Reject swapping the halves.

**Credit** vLLM and the server's authors, Apache-2.0.
Individual imported operators retain the licences in engine/NOTICE.

### _C_gguf


**Source** `csrc/libtorch_stable/quantization/gguf_upstream/torch_bindings.cpp`, `runtime.cu` and `runtime_dense.cu` there.

**Switch** GGUF registrations.
Use the matching ggml block decoder and a dense multiply as the reference.

**Contract** Decode exactly the requested GGUF block type.
For logical weights `[N,K]` and activations `[M,K]` the dense product has shape `[M,N]`.
Keep block statistics separate from native resident planes.

**Why** A quantized multiply saves the expanded weight read.

**Record** Imported GGUF operators.
Tuning history not recorded.
Gain not measured alone.

**Port** Test the target's unpack-and-GEMM path with conversion counted.

**Build** `wheel_target _C_gguf`

**Proof** Compare every decoded weight before products.
Reject a changed block scale.

**Credit** vllm-gguf-plugin and vLLM, Apache-2.0.
ggml and llama.cpp authors, MIT.

### _moe_C


**Source** `csrc/moe/torch_bindings.cpp`, `csrc/moe/moe_align_sum_kernels.cu` and `csrc/moe/topk_softmax_kernels.cu`.

**Switch** Generic MoE ops.
Compare separate routing, gather, per-expert multiplication and ordered accumulation.

**Contract** Align token-choice IDs by expert into padded blocks.
Exclude padding when reducing routed `[M,choices,H]` rows to `[M,H]`.

**Why** Grouping lets a block reuse an expert's weights.

**Record** Generic vLLM path.
Separate tuning history not recorded.
Gain not measured alone.

**Port** Benchmark a native grouped GEMM with the same route order and padding.

**Build** `wheel_target _moe_C`

**Proof** Compare IDs and sums with a direct loop.
Reject counting the last padded item.

**Credit** vLLM and the server's authors, Apache-2.0.
Marlin components by Elias Frantar, Apache-2.0.

### _sm70_sampler_C


**Source** `ops/sm70_top20_philox_fragment.cpp`, `ops/sm70_top20_philox_sampler.cu` and `ops/sm70_sampler_graph_branch.cu`.

**Switch** Specialized sampler dispatch.
Compare the original sampler at the same Philox state.

**Contract** The batch-one top-20 path takes values and token indices, writes sampled token and sparse IDs and probabilities and advances the generator.

**Why** A short candidate list avoids processing a full vocabulary again.

**Record** Model-specific graph branch.
Earlier trials not recorded.
Gain not measured alone.

**Port** Preserve random-number consumption under replay or use the reference sampler.

**Build** `wheel_target _sm70_sampler_C`

**Proof** Compare IDs, probabilities and next draw.
Reject advancing the counter twice.

**Credit** vLLM and the server's authors, Apache-2.0.

### _sm70_qsa_indexer_C


**Source** `ops/qsa_indexer_sm70.cu`.

**Switch** Shared-key query dispatch.
Use explicit paged key gathers and the score formula in `mqa_multiquery`.

**Contract** FP16 `[M,4,128]` for M=1…64 and FP16 pages `[P,B,1,128]` produce FP32 `[M,columns]` scores.
Keep request rows contiguous and honor position limits.

**Why** A block reuses compressed keys across queries of one request.

**Record** Volta MMA implementation.
Earlier trials not recorded.
Gain not measured alone.

**Port** Retile the four heads with target MMA or use batched dot products.

**Build** `wheel_target _sm70_qsa_indexer_C`

**Proof** Compare scores at page boundaries.
Reject a table lookup from the preceding request.

**Credit** vLLM and the server's authors, Apache-2.0.

### _sm70_qsa_device_C


**Source** `ops/qsa_device_history_sm70.cu`.

**Switch** Device history dispatch.
Gather indexed K and V into a dense reference.

**Contract** FP16 queries `[M,6,256]` read byte or half history `[pages,2,rows,1,256]`, FP32 scales and int32 selection rows of at most 4096 entries.
Preserve page, position and request mapping in attention output.

**Why** Resolve selected history on device instead of staging every past row.

**Record** Indexed history implementation.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try a paged attention backend only if its indexing, masking and scaling match.

**Build** `wheel_target _sm70_qsa_device_C`

**Proof** Compare decoded pages and attended values.
Reject exchanging K and V.

**Credit** vLLM and the server's authors, Apache-2.0.

### _sm70_router_C


**Source** `ops/sm70_router.cu`.

**Switch** Specialized `top10` or `select_quantize`.
Compare the separate selector and Q8_1 packer.

**Contract** FP16 logits `[1…20,512]` yield ten FP32 weights and int32 IDs and source indices per row.
The fused variant also packs FP16 `[M,2560]` into bytes `[M,80,36]`.

**Why** Fuse route selection with input packing for small batches.

**Record** Fixed shapes exclude the 384-expert router.
Earlier trials not recorded.
Gain not measured alone.

**Port** Preserve tie and quantization rules.
Use stock selection for other shapes.

**Build** `wheel_target _sm70_router_C`

**Proof** Check every index and Q8_1 block.
Reject reversing a tie or dropping the last block.

**Credit** vLLM and the server's authors, Apache-2.0.
Q8_1 from ggml, MIT.

### _sm70_exact_reduce_C


**Source** `ops/exact_row_reduce.cu`.

**Switch** Direct four-peer reducer.
Gather the four tensors and evaluate `tree` independently.

**Contract** One byte per FP32 output selects a parenthesization of four FP32 rank values.
Code 0 is `x0+(x1+(x2+x3))`, code 3 is `(x0+x1)+(x2+x3)`.
Round each addition.

**Why** Per-element trees reproduce rank ordering in one peer pass.

**Record** Uses 80 blocks and two epoch barriers.
Earlier trials not recorded.
Gain not measured alone.

**Port** Require progress and system-scope visibility for all peers.
Use ordered local sums after a collective gather otherwise.

**Build** `wheel_target _sm70_exact_reduce_C`

**Proof** Compare bits for every used code.
Reject a wrong tree on cancellation-sensitive elements.

**Credit** vLLM and the server's authors, Apache-2.0.

### _gguf_expert_cache_C


**Source** `csrc/gguf_expert_cache.cpp`.

**Switch** Host cache planner.
Compare with a fully resident expert bank in a small replay.

**Contract** Consume routed IDs in ring order and publish copy and eviction decisions.
A slot must equal the expert's original bytes.

**Why** Host-side planning avoids queuing the release behind a GPU wait.

**Record** The source explains this queue deadlock.
Gain not measured alone.

**Port** Validate mapped host memory and release order.
Use resident storage when it fits.

**Build** `wheel_target _gguf_expert_cache_C`

**Proof** Replay misses and evictions and inspect every slot.
Reject a stale ID after reuse.

**Credit** vLLM and the server's authors, Apache-2.0.

### _h3_w8a16_C


**Source** `ops/h3_w8a16.cu`.

**Switch** H3 weight preparation and GEMM.
Compare explicit dequantization then cuBLAS.

**Contract** INT8 logical `[N,K]` and FP32 channel scales give FP16 weights for `[M,K]` input.
Preserve physical orientation and the requested FP16 or FP32 result.

**Why** Keep weights compressed until the projection needs them.

**Record** Row and column representations are supported.
Earlier trials not recorded.
Gain not measured alone.

**Port** Compare native scaled GEMM including transposes and casts.

**Build** `wheel_target _h3_w8a16_C`

**Proof** Compare per-channel weights and products.
Reject applying scales along K.

**Credit** The server's authors and vLLM contributors, Apache-2.0.

### _h3_flashinfer_C and _h3_flashattn_C


**Source** `flashinfer-sm70/csrc/h3_noncausal_sm70.cu` and `flash-attention-v100/kernel/h3/forward.cu`.

**Switch** Alternative H3 noncausal attention backends.
Compare unmasked Torch scaled dot-product attention with the same scale.

**Contract** FP16 `[batch,sequence,heads,128]` Q, K and V give output shaped like Q.
FlashInfer requires matching contiguous shapes.
The FlashAttention entry accepts a different key length.

**Why** Tiled attention avoids the full matrix of scores.

**Record** H3 Volta specializations.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try stock attention with the correct transpose and causal flag before retuning tile sizes.

**Build** `wheel_target _h3_flashinfer_C` or `wheel_target _h3_flashattn_C`

**Proof** Compare with an FP32 softmax reference on full and partial tiles.
Reject applying a causal mask.

**Credit** FlashInfer community and NVIDIA, Apache-2.0.
FlashAttention contributors, D.
Skryabin, the server's authors and NVIDIA CUTLASS, BSD-3-Clause for the adapted attention sources.

### _sm70_sparse_attention_C


**Source** `flash-attention-v100/kernel/h3/forward_sparse.cu`.

**Switch** Block-sparse H3 dispatch.
Compare dense attention with the block map expanded explicitly.

**Contract** Contiguous FP16 `[B,S,H,128]` Q/K/V, S divisible by 64, plus a per-batch and per-head block map and block sizes.
Return the attended rows with the same layout.

**Why** Exclude unmapped blocks before forming scores.

**Record** Volta sparse specialization.
Earlier trials not recorded.
Gain not measured alone.

**Port** Try native block-sparse attention with identical handling of partially live blocks.

**Build** `wheel_target _sm70_sparse_attention_C`

**Proof** Compare every live row.
Reject admitting a masked block with a nonzero value.

**Credit** The server's authors, FlashAttention contributors, D.
Skryabin and NVIDIA CUTLASS, BSD-3-Clause.

### _vllm_fa2_C


**Source** `cmake/external_projects/vllm_flash_attn.cmake` and `cmake/patches/sm70_flash_attn_d256_pipeline.patch`.
The patch applies to `csrc/flash_attn/flash_api.cpp` inside the FlashAttention-V100 checkout fetched during configuration.

**Switch** Attention backend dispatch.
Compare Torch attention with identical masks, sequence offsets and scale.

**Contract** Match Q/K/V head geometry and output shape to the registered forward variant.
For variable lengths preserve packed token order and cumulative sequence boundaries.

**Why** Fuse the score, online softmax and value passes to limit memory traffic.

**Record** The engine fetches a Volta fork for sm_70.
Earlier trials not recorded.
Gain not measured alone.

**Port** Use the backend supported by the target and Torch version when masks and head widths match.

**Build** `wheel_target _vllm_fa2_C`

**Proof** Compare unequal lengths and boundary rows.
Reject moving a sequence offset by one.

**Credit** FlashAttention contributors and D.
Skryabin, BSD-3-Clause.
Integration by vLLM and the server's authors, Apache-2.0.

### cumem_allocator and spinloop


**Source** `csrc/cumem_allocator.cpp` and `csrc/spinloop.cpp`.

**Switch** Engine support libraries.
Compare an ordinary tensor allocation and a direct host callback loop separately.

**Contract** Preserve allocation size, device, address lifetime and release.
The host wait takes a buffer, callback and timeout and reports whether the callback succeeded.

**Why** Device virtual memory controls residency.
The host loop reduces polling overhead.

**Record** These are engine infrastructure.
Earlier trials not recorded.
Gain not measured alone.

**Port** Check driver virtual memory support and CPU wait instructions independently.
Use standard allocation and waiting where they satisfy the lifetime and latency rules.

**Build** `wheel_target cumem_allocator` and `wheel_target spinloop`

**Proof** Read back a live allocation across the supported mapping cycle and test both wait outcomes.
Reject publishing a stale value or returning success on timeout.

**Credit** vLLM and the server's authors, Apache-2.0.

### flash_attn_v100_cuda


**Source** `flash-attention-v100/setup.py` and `flash-attention-v100/flash_attn_v100/flash_attn_interface.py`.
In `flash-attention-v100/kernel/` see `fused_mha_api.cpp`, `fused_mha_forward.cu`, `fused_mha_forward_paged.cu`, `fp8_kv_bridge.cu`, `flash_decode_paged.cu`, `flash_decode_turboquant.cu` and `fused_mha_backward.cu`.

**Switch** Bundled for CUDA.
Check which binding is called.
Compare plain attention with a masked FP32 calculation on the same Q, K and V.

**Contract** Native `fwd` requires contiguous FP16 Q [B,H,M,D], K,V [B,Hkv,N,D] and any supplied output [B,H,M,D].
A unit last stride alone passes the stride check but does not ensure correct head and row addresses.
Hkv divides H.
D must be 16, 32, 64, 128 or 256.
The Python wrapper takes Q [B,M,H,D] and K,V [B,N,Hkv,D].
It permutes and materializes them, then returns time before heads.
For a causal mask align query i with key `i + max(N-M,0)`.
Apply the specified scale and mask before softmax.
Return FP16 output like Q and FP32 log sums [B,H,M].
Keep dropout zero.
Test the paged, compressed and backward calls separately using the signatures in `kernel/fused_mha_api.cpp` within the package.

**Why** Storing a full score matrix costs memory and another read.
Tile Q and K with Volta WMMA and update the softmax and value sum a piece at a time.

**Record** The source specializes the tile by D.
Earlier attempts not recorded.
Gain not measured alone.

**Port** The package builder accepts 7.0 and 7.2 but plain forward checks for 7.0.
The code contains 80-SM and 96 KiB assumptions.
Start with stock scaled dot product attention on a supported target.
Test causal alignment for M unequal to N.

**Build** `bundle flash_attn_v100_cuda`

**Proof** Compare output and log sums under a declared bound on captured rows.
Reject a variant that drops the causal mask on live rows with future keys.

**Credit** D.
Skryabin and FlashAttention contributors, BSD-3-Clause.
The integration by vLLM and the server's authors is Apache-2.0.

### paged_kv_utils


**Source** `flash-attention-v100/kernel/paged_to_contiguous.cu` and `flash-attention-v100/setup.py`.

**Switch** Bundled with Flash-V100.
Compare `paged_to_contiguous` and `paged_kv_to_contiguous` with direct indexed gathers.

**Contract** FP16 cache [blocks,P,H,D] uses explicit block, token and head strides with consecutive channels.
Use an int32 page table [B,L] and int32 sequence lengths [B].
Copy live tokens in sequence order, then token order, into [B×L×P,H,D] with a zero tail.
Use matching offsets for K and V.

**Why** A page table can point to unrelated physical blocks.
One block per sequence walks the pages and copies the live heads directly, avoiding an intermediate list of rearranged pages.

**Record** The kernel computes earlier lengths in each block and uses 256 threads.
Earlier history not recorded.
Gain not measured alone.

**Port** Check default-stream ordering with the producer and consumer.
Try a prefix sum and parallel gather for a long batch.
Prefer direct paged attention when conversion dominates.

**Build** `bundle paged_kv_utils`

**Proof** Compare every byte including the zero tail with a gather on a real nonconsecutive page table, an empty sequence and a partial page.
Reject a build using the logical page number as a physical one.

**Credit** D.
Skryabin and FlashAttention contributors, BSD-3-Clause.
See `engine/NOTICE` at the repository root.

### flash_qla_sm70_gdn_strided


**Source** `flash_qla/ops/gated_delta_rule/chunk/sm70/fused_fwd.py` and `flash_qla/ops/gated_delta_rule/chunk/sm70/csrc/gdn_forward.cu`.

**Switch** The wheel calls `bundle_flash_qla_sm70` for Volta targets.
For the gated delta rule compare with a direct per-token recurrence.
Check `_load_ext` for a prebuilt override.

**Contract** For the fixed-length forward call use contiguous Q,K [B,T,Hq,128] and V [B,T,Hv,128] of the same FP16, BF16 or FP32 type.
Hv is a multiple of Hq.
Gates and beta are [B,T,Hv].
State S is [B,Hv,128,128].
Take a = exp(g) or a = g for an already exponentiated gate.
In token order compute `delta = beta * (v - a * (k @ S))` then `S = a*S + outer(k,delta)`.
Project with the scaled query using the updated state.
Return output shaped like V and optionally the final state.

**Why** Saving a full state between tokens is costly.
Lanes keep columns in registers and share the dot products with subgroup reductions.

**Record** The bundle compiles ahead of time to avoid nvcc at runtime.
Earlier attempts not recorded.
Gain not measured alone.

**Port** Keep the FP32 state updates, fused operations and subgroup sum order for exact replay.
Retune the columns per group for register pressure.
Compare a supported recurrent implementation at the actual sequence lengths.

**Build** `bundle flash_qla_sm70_gdn_strided`

**Proof** Compare every output and the carried state with an FP64 recurrence under a stated bound, including a split sequence with nonzero initial state.
Reject applying the exponential twice.
Check the alternate state strides separately for variable lengths.

**Credit** Qwen, Alibaba, Flash-QLA, MIT.
See `engine/LICENSES/LICENSE.flash-qla`.
