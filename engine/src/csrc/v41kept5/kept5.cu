// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// VLLM_V41_RAM_DRAFT_EXPERTS: the two multiplies of the drafter's routed experts over a table of as many experts as the drafter keeps (kept5).
//
// The kernels are those of v41dk23 (experts.cu), which takes 128 experts and nothing else: the same sums in the same order, the same bytes. Adapted there
// from the grouped SM70 MoE and QPN code in vLLM, derived from dnv2003/v100-skinny (MIT) with the grouped MoE kernel and the MXFP4 scale mode added by its
// contributors; csrc/v41ram/LICENSE.v100-skinny keeps the MIT notice. New here: the weights are read evict-first, because a round reads them once.
//
// The numbers in `ids` count places of the table, 0 to kept - 1: the drafter's router has the kept experts in front and can choose no other
// (vllm/models/deepseek_v41/draft_experts.py).
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cstdint>

#include "../v41ram/fp4.cuh"

struct Kept5 {
  const uint2* code;       // [kept][tile][group][lane 32], packed by draft_pack.pack_experts
  const uint8_t* scale;    // [kept][tile][two groups][lane 32]
  const float* global;     // [kept]
  const half* x;           // up: [5, 5120]; down: [15, 576]
  half* y;                 // up: [15, 1152]; down: [15, 5120]
  const int *perm, *ids, *off;  // routes sorted by expert, the distinct experts' places, where each begins
};

namespace {
constexpr int Routes = 15, Top = 3, Hidden = 5120, Inner = 576;

// Five draft rows give 15 routes, x is indexed by route / 3. Adjacent K=16 steps share one scale. Each of eight warps owns 40 steps; merged in warp order.
__global__ void __launch_bounds__(256, 2) kept5_up(const __grid_constant__ Kept5 a) {
  constexpr int K = Hidden, N = 2 * Inner, G = K / 16;
  const int grp = blockIdx.y, n = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = a.off[grp], end = a.off[grp + 1];
  if (end <= first) return;
  const int e = a.ids[grp];
  const uint2* cb = a.code + ((e * (N / 32) + n) * G + w * 40) * 32 + l;
  const uint8_t* sb = a.scale + ((e * (N / 32) + n) * (G / 2) + w * 20) * 32 + l;
  const half2 gm = __float2half2_rn(a.global[e] * 16384.f);
  const int r = (l & 3) + (l >> 4) * 4;
  __shared__ float2 parts[8][8][16];
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const int slot = a.perm[beg + min(r, rows - 1)];
    const uint4* xr = reinterpret_cast<const uint4*>(a.x) + (slot / Top) * (K / 8) + w * 80;
    float c[8] = {};
#pragma unroll
    for (int j = 0; j < 20; j++) {
      uint2 v[2];
      const unsigned char sc = __ldg(sb + j * 32);
#pragma unroll
      for (int i = 0; i < 2; i++) v[i] = __ldcs(cb + j * 64 + i * 32);
      const half2 sm = __hmul2(e8m0_to_half2(sc), gm);
#pragma unroll
      for (int i = 0; i < 2; i++) dot16byte(c, xr[4 * j + 2 * i], xr[4 * j + 2 * i + 1], v[i], sm);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (l & 1) + (i & 2) + (l >> 4) * 4;
      const int pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows) parts[w][row][pair ^ ((row & 1) * 2)] = make_float2(c[i], c[i + 1]);
    }
    __syncthreads();
    const int row = threadIdx.x / 16, col = threadIdx.x % 16;
    if (row < rows) {
      const int dest = a.perm[beg + row];
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 p = parts[k][row][col ^ ((row & 1) * 2)];
        v.x += p.x;
        v.y += p.y;
      }
      reinterpret_cast<half2*>(a.y)[dest * (N / 2) + n * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}

// Two adjacent tiles of the second matrix share the inputs. Seven warps of five K steps, then the final step in warp 7, which must not read past the end
// of the weights or of a row.
__global__ void __launch_bounds__(256, 3) kept5_down(const __grid_constant__ Kept5 a) {
  constexpr int NT = 2, K = Inner, N = Hidden, G = K / 16;
  const int grp = blockIdx.y, l = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int first = a.off[grp], end = a.off[grp + 1];
  if (end <= first) return;
  const int e = a.ids[grp], tile = e * (N / 32) + blockIdx.x * NT;
  const uint2* cb = a.code + tile * G * 32 + l;
  const uint8_t* sb = a.scale + tile * (G / 2) * 32 + l;
  const half2 gm = __float2half2_rn(a.global[e] * 16384.f);
  const int r = (l & 3) + (l >> 4) * 4;
  __shared__ float2 parts[8][NT][8][16];
  for (int beg = first; beg < end; beg += 8) {
    if (beg != first) __syncthreads();
    const int rows = min(8, end - beg);
    const int slot = r < rows ? a.perm[beg + r] : 0;
    const half* xr = a.x + slot * K;
    float c[NT][8] = {};
    // A warp's five groups use three scales; which of them begin a pair depends on the warp's parity.
    half2 factors[NT][3];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
#pragma unroll
      for (int j = 0; j < 3; j++) factors[t][j] = __hmul2(e8m0_to_half2(__ldg(sb + (min((w * 5) / 2 + j, 17) + t * 18) * 32)), gm);
    }
#pragma unroll
    for (int j = 0; j < 5; j++) {
      const int g = w * 5 + j;
      if (j && w == 7) break;
      uint2 v[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) v[t] = __ldcs(cb + (g + t * G) * 32);
      uint4 p{}, q{};
      if (r < rows) {
        p = *reinterpret_cast<const uint4*>(xr + g * 16);
        q = *reinterpret_cast<const uint4*>(xr + g * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) {
        half2 factor = factors[t][j / 2];
        if (j % 2 && w % 2) factor = factors[t][j / 2 + 1];
        dot16byte(c[t], p, q, v[t], factor);
      }
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int row = (l & 1) + (i & 2) + (l >> 4) * 4;
        const int pair = ((l & 12) + (l & 2) / 2 + (i >> 2) * 2) ^ ((row & 1) * 2);
        if (row < rows) parts[w][t][row][pair] = make_float2(c[t][i], c[t][i + 1]);
      }
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < rows * NT * 16; idx += 256) {
      const int row = idx / (NT * 16), t = (idx / 16) % NT, col = idx % 16;
      const int dest = a.perm[beg + row];
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 p = parts[k][t][row][col ^ ((row & 1) * 2)];
        v.x += p.x;
        v.y += p.y;
      }
      reinterpret_cast<half2*>(a.y)[dest * (N / 2) + (blockIdx.x * NT + t) * 16 + col] = __floats2half2_rn(v.x, v.y);
    }
  }
}
}  // namespace

extern "C" int kept5(int down, const Kept5* a, cudaStream_t stream) {
  if (down)
    kept5_down<<<dim3(Hidden / 64, Routes), 256, 0, stream>>>(*a);
  else
    kept5_up<<<dim3(2 * Inner / 32, Routes), 256, 0, stream>>>(*a);
  return cudaGetLastError();
}
