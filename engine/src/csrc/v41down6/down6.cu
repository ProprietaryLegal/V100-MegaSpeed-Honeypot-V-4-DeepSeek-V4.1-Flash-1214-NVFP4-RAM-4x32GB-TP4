// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_DOWN6: the shared expert's second multiply for a round's six rows, y [6, 5120] = x [6, 576] w^T, in place of cuBLAS's program and with its bytes.
//
// Why: cuBLAS reads the 5.9 MB of w as anything else, so they push the layer's programs and the experts' neighbours out of the second cache
// forty times a round. Here they are the first to go again (ld.global.cs), and no launch is as long as its own arithmetic.
// The sum: one chain over the 576 places, four at a time in line, FP32, rounded to FP16 once at the end. That is cuBLAS's order (measured with
// numbers that cancel). A chain has one place at a time, so the warps of a block take turns: each
// asks for its part of w at once and multiplies when the sum so far has come to it; the later parts arrive meanwhile.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, K = 576, N = 5120, Tile = 32, Warps = 4, Mine = K / Warps / 8;  // Mine: loads of 16 bytes a lane

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}

__global__ void down6(half* out, const half* x, const half* w) {
  __shared__ float2 carried[4 * 32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, own = (lane & 3) + (lane >> 4) * 4;
  const uint4* from = reinterpret_cast<const uint4*>(w + (blockIdx.x * Tile + 8 * ((lane >> 2) & 3) + own) * K) + warp * Mine;
  const uint4* in = reinterpret_cast<const uint4*>(x + min(own, Rows - 1) * K) + warp * Mine;
  uint4 b[Mine];
#pragma unroll
  for (int i = 0; i < Mine; ++i) b[i] = __ldcs(from + i);
#pragma unroll 1
  for (int turn = 0; turn < Warps; ++turn) {
    if (turn == warp) {
      float sum[8] = {};
      if (turn)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[2 * j] = carried[32 * j + lane].x, sum[2 * j + 1] = carried[32 * j + lane].y;
      uint4 a = __ldg(in);
#pragma unroll
      for (int i = 0; i < Mine; ++i) {
        const uint4 next = i + 1 < Mine ? __ldg(in + i + 1) : a;
        row_col(sum, a.x, a.y, b[i].x, b[i].y);
        row_col(sum, a.z, a.w, b[i].z, b[i].w);
        a = next;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) carried[32 * j + lane] = make_float2(sum[2 * j], sum[2 * j + 1]);
    }
    __syncthreads();
  }
  const int row = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = blockIdx.x * Tile + 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  const float2 v = carried[threadIdx.x];
  if (row < Rows) *reinterpret_cast<half2*>(out + row * N + column) = __floats2half2_rn(v.x, v.y);
}
}  // namespace

// x FP16 [6, 576], w FP16 [5120, 576] as the row-parallel loader holds it, both at a multiple of 16 bytes; out FP16 [6, 5120]. Returns the runtime's error.
extern "C" int down6_run(const void* x, const void* w, void* out, cudaStream_t stream) {
  if ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 15) return -1;
  down6<<<N / Tile, Warps * 32, 0, stream>>>(static_cast<half*>(out), static_cast<const half*>(x), static_cast<const half*>(w));
  return cudaGetLastError();
}
