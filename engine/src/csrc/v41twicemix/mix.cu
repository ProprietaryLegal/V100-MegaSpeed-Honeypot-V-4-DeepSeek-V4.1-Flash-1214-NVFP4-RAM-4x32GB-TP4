// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_TWICE_MIX: what lies between two passes of a round that thinks twice (vllm/models/deepseek_v41/think_twice.py: enter, choose), for the V100.
//
//     prepare   U = (s / |s|, a / |a|)  and  f = |a| / |U_s|        s: behind the pass before, a: as the core was entered first; |x| = sqrt(mean x^2 + 1e-6)
//     finish    x = a + blend (U_s f - a) + mix H                   H = (U A) B, two of cuBLAS's own products between the two launches
//     take      a row inside thinking: (S + push (S - R)) brought back to S's size, and S's collapse weights; any other row: the plain pass to the bit
//
// Six rows of four streams of 5,120 FP32 numbers. prepare and take: one block a row and stream, 256 threads, 20 numbers each; a block sums twice
// (the lanes of a warp by shuffles, the eight warps through shared memory) and reads nothing another block writes. finish: four numbers a thread.
// Fixed order everywhere. BREAK builds a form that is wrong on purpose, for the tests.
#ifndef SIM
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#ifndef BREAK
#define BREAK 0
#endif
namespace {
constexpr int Streams = 4, Most = 6, Lanes = 256, Warps = Lanes / 32, Quads = 1280, Each = Quads / Lanes;
constexpr float Eps = 1e-6f, Width = 4 * Quads;

__device__ __forceinline__ float squares(float4 v, float sum) {
  return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmaf_rn(v.x, v.x, sum))));
}
__device__ __forceinline__ float4 scaled(float4 v, float by) { return make_float4(v.x * by, v.y * by, v.z * by, v.w * by); }
// a + by b
__device__ __forceinline__ float4 plus(float4 a, float by, float4 b) {
  return make_float4(__fmaf_rn(by, b.x, a.x), __fmaf_rn(by, b.y, a.y), __fmaf_rn(by, b.z, a.z), __fmaf_rn(by, b.w, a.w));
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int by = 16; by; by >>= 1) v = __fadd_rn(v, __shfl_xor_sync(~0u, v, by));
  return v;
}
// Two sums over the block, the same in every thread: |.| of two vectors. room: 2 Warps floats nobody else uses.
__device__ __forceinline__ float2 sizes(float one, float two, float* room) {
  one = warp_sum(one), two = warp_sum(two);
  const int warp = threadIdx.x >> 5;
  if (!(threadIdx.x & 31)) room[warp] = one, room[Warps + warp] = two;
  __syncthreads();
  one = room[0], two = room[Warps];
#pragma unroll
  for (int w = 1; w < (BREAK == 1 ? Warps - 1 : Warps); w++) one = __fadd_rn(one, room[w]), two = __fadd_rn(two, room[Warps + w]);
  return make_float2(sqrtf(one / Width + Eps), sqrtf(two / Width + Eps));
}

// before, anchor [rows * 4][Quads]; units [rows * 4][2 Quads]; factor [rows * 4]
__global__ void __launch_bounds__(Lanes) prepare(const float4* __restrict__ before, const float4* __restrict__ anchor, float4* __restrict__ units, float* __restrict__ factor) {
  __shared__ float room[4 * Warps];
  const int q = blockIdx.x, lane = threadIdx.x;
  float4 s[Each], a[Each];
  float ss = 0.0f, aa = 0.0f, uu = 0.0f;
#pragma unroll
  for (int i = 0; i < Each; i++) {
    const int at = q * Quads + i * Lanes + lane;
    s[i] = before[at], a[i] = anchor[at];
    ss = squares(s[i], ss), aa = squares(a[i], aa);
  }
  const float2 size = sizes(ss, aa, room);
  const float by_s = 1.0f / size.x, by_a = 1.0f / size.y;
#pragma unroll
  for (int i = 0; i < Each; i++) {
    const int at = 2 * q * Quads + i * Lanes + lane;
    const float4 u = scaled(s[i], by_s);
    uu = squares(u, uu);
    units[at] = u, units[at + Quads] = scaled(a[i], BREAK == 2 ? by_s : by_a);
  }
  const float own = sizes(uu, 0.0f, room + 2 * Warps).x;
  if (!lane) factor[q] = size.y / own;
}

// high [rows * 4][Quads]; mix, blend [4][Quads]; out like anchor
__global__ void finish(const float4* __restrict__ anchor, const float4* __restrict__ units, const float* __restrict__ factor, const float4* __restrict__ high,
                       const float4* __restrict__ mix, const float4* __restrict__ blend, float4* __restrict__ out) {
  const int n = blockIdx.x * Lanes + threadIdx.x, q = n / Quads, at = n - q * Quads, own = (BREAK == 3 ? 0 : q % Streams) * Quads + at;
  const float4 a = anchor[n], u = scaled(units[2 * q * Quads + at], factor[q]), h = high[n], m = mix[own], b = blend[own];
  auto one = [](float a, float u, float h, float m, float b) { return __fmaf_rn(m, h, __fmaf_rn(b, __fsub_rn(u, a), a)); };
  out[n] = make_float4(one(a.x, u.x, h.x, m.x, b.x), one(a.y, u.y, h.y, m.y, b.y), one(a.z, u.z, h.z, m.z, b.z), one(a.w, u.w, h.w, m.w, b.w));
}

struct Marks { int id[3]; };
// plain, before, last, hidden [rows * 4][Quads]; pre_plain, pre_last, pre [rows][4]; tokens, on [rows]
__global__ void __launch_bounds__(Lanes) take(const float4* plain, const float4* before, const float4* last, const float* pre_plain, const float* pre_last, const int* tokens,
                                              float push, Marks marks, float4* __restrict__ hidden, float* __restrict__ pre, half* __restrict__ on) {
  __shared__ float room[2 * Warps];
  const int q = blockIdx.x, lane = threadIdx.x, row = q / Streams;
  bool thinks = true;
  for (int r = 0; r < (BREAK == 4 ? row : row + 1); r++) {  // the mark's own row writes the first word behind it
    const int t = tokens[r];
    thinks = thinks && t != marks.id[0] && t != marks.id[1] && t != marks.id[2];
  }
  if (q % Streams == 0 && lane < Streams) {
    pre[row * Streams + lane] = (thinks ? pre_last : pre_plain)[row * Streams + lane];
    if (!lane) on[row] = __ushort_as_half(thinks ? 0x3c00 : 0);
  }
  if (!thinks) {
#pragma unroll
    for (int i = 0; i < Each; i++) hidden[q * Quads + i * Lanes + lane] = plain[q * Quads + i * Lanes + lane];
    return;
  }
  float4 far[Each];
  float ff = 0.0f, gg = 0.0f;
#pragma unroll
  for (int i = 0; i < Each; i++) {
    const int at = q * Quads + i * Lanes + lane;
    const float4 f = last[at], r = before[at];
    far[i] = plus(f, push, make_float4(f.x - r.x, f.y - r.y, f.z - r.z, f.w - r.w));
    ff = squares(BREAK == 5 ? r : f, ff), gg = squares(far[i], gg);
  }
  const float2 size = sizes(ff, gg, room);
  const float back = size.x / size.y;
#pragma unroll
  for (int i = 0; i < Each; i++) hidden[q * Quads + i * Lanes + lane] = scaled(far[i], back);
}
}  // namespace

#ifndef SIM
// Every tensor contiguous, aligned to 16 bytes, the shapes as above. Each returns the runtime's error, -1 for a number of rows it is not made for.
extern "C" int mix_prepare(void* const* at, int rows, cudaStream_t s) {
  if (rows < 1 || rows > Most) return -1;
  prepare<<<rows * Streams, Lanes, 0, s>>>(static_cast<const float4*>(at[0]), static_cast<const float4*>(at[1]), static_cast<float4*>(at[2]), static_cast<float*>(at[3]));
  return cudaGetLastError();
}
extern "C" int mix_finish(void* const* at, int rows, cudaStream_t s) {
  if (rows < 1 || rows > Most) return -1;
  finish<<<rows * Streams * Each, Lanes, 0, s>>>(static_cast<const float4*>(at[0]), static_cast<const float4*>(at[1]), static_cast<const float*>(at[2]), static_cast<const float4*>(at[3]),
                                                 static_cast<const float4*>(at[4]), static_cast<const float4*>(at[5]), static_cast<float4*>(at[6]));
  return cudaGetLastError();
}
extern "C" int mix_take(void* const* at, int rows, float push, const int* marks, cudaStream_t s) {
  if (rows < 1 || rows > Most) return -1;
  take<<<rows * Streams, Lanes, 0, s>>>(static_cast<const float4*>(at[0]), static_cast<const float4*>(at[1]), static_cast<const float4*>(at[2]), static_cast<const float*>(at[3]),
                                        static_cast<const float*>(at[4]), static_cast<const int*>(at[5]), push, Marks{{marks[0], marks[1], marks[2]}}, static_cast<float4*>(at[6]),
                                        static_cast<float*>(at[7]), static_cast<half*>(at[8]));
  return cudaGetLastError();
}
#endif
