// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_DENSE8: wq_b, wo_a, wo_b and the shared expert's three matrices for one to six rows, from DeepSeek's own 8-bit codes (lean8.cuh).
#include "lean8.cuh"

struct Args {
  Plane plane[2];
  const half* x;
  int64_t ldx;
  int rows, groups;  // groups of inputs in a plane
  int steps;         // of 32 inputs in a group: 4 or 2
  int chains, splits;
};

namespace {
constexpr int MostWarps = 16;  // a block of more finds no room for its registers

template <int Steps>
__global__ void lean8(const __grid_constant__ Args p) {
  extern __shared__ uint4 data[];
  const int tiles0 = p.plane[0].columns / 32;
  const bool second = blockIdx.x >= tiles0;
  const Plane& plane = p.plane[second];
  // The blocks of a unit come 80 apart, or one after the other: their chains turn.
  lean8_tile<Steps, false, false>(plane, second ? blockIdx.x - tiles0 : blockIdx.x, blockIdx.x + blockIdx.x / 80, p.x + plane.x_off, p.ldx, {p.rows, p.groups, p.chains, p.splits}, data);
}
}  // namespace

// Plane 1 may be empty (no columns). Returns the runtime's error.
extern "C" int lean8_launch(const Args* args, cudaStream_t stream) {
  const Args& p = *args;
  const int warps = p.chains * p.splits, span = p.splits > 0 ? p.groups / p.splits : 0;
  bool good = !odd(p.x, 16) && p.ldx > 0 && p.ldx % 8 == 0 && p.rows >= 1 && p.rows <= Rows && (p.steps == 4 || p.steps == 2) && p.chains >= 1 && p.splits >= 1 && warps >= 4 &&
              warps <= MostWarps && p.groups % p.splits == 0 && span >= p.chains && span <= 256 && p.plane[0].columns > 0;
  for (const Plane& s : p.plane) {
    good = good && s.columns >= 0 && s.columns % 32 == 0 && s.columns <= 1 << 16;
    if (s.columns)
      good = good && !odd(s.codes, 16) && !odd(s.scale, p.steps) && !odd(s.out, 4) && s.out_ld >= s.columns && s.out_ld % 2 == 0 && s.x_off >= 0 && s.x_off % 8 == 0 &&
             s.x_off + int64_t(p.groups) * p.steps * 32 <= p.ldx;
  }
  if (!good) return cudaErrorInvalidValue;
  const auto kernel = p.steps == 4 ? lean8<4> : lean8<2>;
  const int warp_bytes = p.steps == 4 ? WarpBytes<4> : WarpBytes<2>, bytes = warps * warp_bytes;
  // Above 48 KB of shared memory a card refuses a launch, inside a graph too, unless the kernel has asked for it. A limit on the host's side only.
  if (bytes > 48 << 10)
    if (const auto rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, MostWarps * warp_bytes)) return rc;
  kernel<<<int(p.plane[0].columns + p.plane[1].columns) / 32, 32 * warps, bytes, stream>>>(p);
  return cudaGetLastError();
}
