// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_TWICE6: the corrections of a think-twice add-on (vllm/models/deepseek_v41/think_twice.py), written for the V100.
//
//     y1 += (x A1) B1     and, where two projections read the same x,     y2 += (x A2) B2
//
// for the one to six rows of a round, in place, in two launches where torch makes two or four, each of them 15 to 20 us.
//   low    one block a column of A (24, or 48 for two), 256 threads: A lies turned over, so a block reads one stretch of it, and all of x
//   high   one warp a block, a thread for four columns of y: 24 loads of B, one sum a row, y read, added to, rounded once and written
// Sums are FP32 and in one fixed order; a row's numbers do not depend on how many rows there are. A row whose factor is 0 is not written.
// Nothing passes between blocks. BREAK builds a form that is wrong on purpose, for the tests.
#ifndef SIM
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif
#ifndef BREAK
#define BREAK 0
#endif
namespace {
constexpr int Rank = 24, Most = 6, Lanes = 256, Step = 6;

__device__ __forceinline__ float2 pair(unsigned bits) {
  const half2 h = {__ushort_as_half(static_cast<unsigned short>(bits)), __ushort_as_half(static_cast<unsigned short>(bits >> 16))};
  return __half22float2(h);
}
__device__ __forceinline__ float dot4(uint2 a, uint2 b, float sum) {
  const float2 a0 = pair(a.x), a1 = pair(a.y), b0 = pair(b.x), b1 = pair(b.y);
  return __fmaf_rn(a1.y, b1.y, __fmaf_rn(a1.x, b1.x, __fmaf_rn(a0.y, b0.y, __fmaf_rn(a0.x, b0.x, sum))));
}

// x [rows][4 quads], at [Rank or 2 Rank][4 quads], out [rows][columns]
template <int Rows>
__global__ void __launch_bounds__(Lanes) low(const uint2* __restrict__ x, const uint2* __restrict__ at, int quads, float* __restrict__ out) {
  __shared__ float part[Lanes / 32][Rows];
  const int lane = threadIdx.x, column = blockIdx.x;
  float sum[Rows];
#pragma unroll
  for (int r = 0; r < Rows; r++) sum[r] = 0.0f;
  for (int i = lane; i < (BREAK == 1 ? quads - Lanes : quads); i += Lanes) {
    const uint2 a = __ldg(at + column * quads + i);
#pragma unroll
    for (int r = 0; r < Rows; r++) sum[r] = dot4(a, __ldg(x + r * quads + i), sum[r]);
  }
#pragma unroll
  for (int r = 0; r < Rows; r++) {
#pragma unroll
    for (int by = 16; by; by >>= 1) sum[r] = __fadd_rn(sum[r], __shfl_xor_sync(~0u, sum[r], by));
    if (!(lane & 31)) part[lane >> 5][r] = sum[r];
  }
  __syncthreads();
  if (lane < Rows) {
    float all = part[0][lane];
#pragma unroll
    for (int w = 1; w < (BREAK == 2 ? Lanes / 32 - 1 : Lanes / 32); w++) all = __fadd_rn(all, part[w][lane]);
    out[lane * gridDim.x + column] = all;
  }
}

struct Target { const uint2* b; uint2* y; int quads; };  // b [Rank][4 quads], y [rows][4 quads]

template <int Rows>
__global__ void __launch_bounds__(32) high(const float* __restrict__ in, int columns, const half* __restrict__ on, Target first, Target second) {
  __shared__ float s[Most * 2 * Rank];
  const int lane = threadIdx.x;
#pragma unroll 1
  for (int i = lane; i < Rows * columns; i += 32) s[i] = in[i];
  __syncthreads();
  int at = blockIdx.x * 32 + lane;
  const bool late = at >= first.quads;
  const Target t = late ? second : first;
  if (late) at -= first.quads;
  if (late && at >= second.quads) return;
  const float* mine = s + (late && BREAK != 3 ? Rank : 0);
  float sum[Rows][4];
#pragma unroll
  for (int r = 0; r < Rows; r++)
#pragma unroll
    for (int c = 0; c < 4; c++) sum[r][c] = 0.0f;
  // Six columns of A a turn, the next six asked for before these are used: four times round a small program, not 24 lines of it.
  uint2 b[Step], next[Step];
#pragma unroll
  for (int k = 0; k < Step; k++) next[k] = __ldg(t.b + k * t.quads + at);
#pragma unroll 1
  for (int j = 0; j < (BREAK == 6 ? Rank - Step : Rank); j += Step) {
#pragma unroll
    for (int k = 0; k < Step; k++) b[k] = next[k];
    if (j + Step < Rank) {
#pragma unroll
      for (int k = 0; k < Step; k++) next[k] = __ldg(t.b + (j + Step + k) * t.quads + at);
    }
#pragma unroll
    for (int k = 0; k < Step; k++) {
      const float2 b0 = pair(b[k].x), b1 = pair(b[k].y);
#pragma unroll
      for (int r = 0; r < Rows; r++) {
        const float l = mine[r * columns + j + k];
        sum[r][0] = __fmaf_rn(l, b0.x, sum[r][0]), sum[r][1] = __fmaf_rn(l, b0.y, sum[r][1]);
        sum[r][2] = __fmaf_rn(l, b1.x, sum[r][2]), sum[r][3] = __fmaf_rn(l, b1.y, sum[r][3]);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < Rows; r++) {
    if (BREAK != 4 && on && !(__ldg(reinterpret_cast<const unsigned short*>(on) + r) & 0x7fff)) continue;
    uint2* const to = t.y + (BREAK == 5 ? (r + 1) % Rows : r) * t.quads + at;
    const uint2 y = *to;
    const float2 y0 = pair(y.x), y1 = pair(y.y);
    auto two = [](float a, float b) {
      const half2 h = __floats2half2_rn(a, b);
      return static_cast<unsigned>(__half_as_ushort(h.x)) | static_cast<unsigned>(__half_as_ushort(h.y)) << 16;
    };
    *to = make_uint2(two(__fadd_rn(y0.x, sum[r][0]), __fadd_rn(y0.y, sum[r][1])), two(__fadd_rn(y1.x, sum[r][2]), __fadd_rn(y1.y, sum[r][3])));
  }
}
}  // namespace

#ifndef SIM
template <int Rows>
static void launch(const uint2* x, const uint2* at, int quads, int columns, const half* on, float* work, Target first, Target second, cudaStream_t s) {
  low<Rows><<<columns, Lanes, 0, s>>>(x, at, quads, work);
  high<Rows><<<(first.quads + second.quads + 31) / 32, 32, 0, s>>>(work, columns, on, first, second);
}
// at: x, A turned over (one or two of [24][width]), the rows' factors or null, work [rows][24 or 48] FP32, B1, y1, B2, y2 (null, null: one target).
// Every tensor contiguous FP16 but the work, aligned to 8 bytes; widths are multiples of 4. Returns the runtime's error, -1 for a shape it is not made for.
extern "C" int twice6(void* const* at, int rows, int width, int width1, int width2, cudaStream_t s) {
  if (rows < 1 || rows > Most || width < 4 || width % 4 || width1 < 4 || width1 % 4 || width2 < 0 || width2 % 4 || (width2 > 0) != (at[6] != nullptr)) return -1;
  const auto* x = static_cast<const uint2*>(at[0]);
  const auto* a = static_cast<const uint2*>(at[1]);
  const auto* on = static_cast<const half*>(at[2]);
  auto* work = static_cast<float*>(at[3]);
  const Target one{static_cast<const uint2*>(at[4]), static_cast<uint2*>(at[5]), width1 / 4}, two{static_cast<const uint2*>(at[6]), static_cast<uint2*>(at[7]), width2 / 4};
  const int columns = width2 ? 2 * Rank : Rank;
  switch (rows) {
    case 1: launch<1>(x, a, width / 4, columns, on, work, one, two, s); break;
    case 2: launch<2>(x, a, width / 4, columns, on, work, one, two, s); break;
    case 3: launch<3>(x, a, width / 4, columns, on, work, one, two, s); break;
    case 4: launch<4>(x, a, width / 4, columns, on, work, one, two, s); break;
    case 5: launch<5>(x, a, width / 4, columns, on, work, one, two, s); break;
    case 6: launch<6>(x, a, width / 4, columns, on, work, one, two, s); break;
  }
  return cudaGetLastError();
}
#endif
