// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// One tile of 32 outputs of x [1 to 6 rows, inputs] times DeepSeek's own 8-bit matrix, for lean8.cu and join8.cu.
//
// The codes and scales lie as draft_pack.pack_dense8 lays them for v41dk23's dense8, so that a card holds a matrix once. Moving a code's bits gives its
// value times 2^-8 in FP16, subnormal codes too. The block's power of two never touches a weight: the FP32 sum goes from one block's unit to the next
// one's by an exact multiply, and to the true unit at the end, as in dense8.cuh.
// The frame is v41lean6's (lean6.cu): a warp has one group of inputs on its way while it multiplies another, the rows' inputs lie in shared memory, the
// chains' groups turn from block to block. A group is 128 inputs, or 64: then a warp holds half as much, and more of them share a sum. The codes are
// read once a round, so their lines are the first to leave the second cache (ld.global.cs).
//
// A sum: chain c of a split adds groups c, c + chains, ..., four inputs at a time and one rounding; the chains in line, then the splits.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

struct Plane {
  const uint4* codes;     // [tile of 32 columns][16 inputs][lane]
  const uint8_t* scale;   // [tile][32 inputs]
  half* out;
  int64_t out_ld, x_off, columns;
};

namespace {
constexpr int Rows = 6;
template <int Steps>
constexpr int PitchOf = 4 * Steps + 1;  // a row of a group in shared memory, in places of 16 bytes
template <int Steps>
constexpr int WarpBytes = 2 * Rows * PitchOf<Steps> * 16;  // a warp holds two groups

// Rows that another block of the same launch makes: a pair of outputs is Empty until it is written, and again when all its readers have it. No pair of
// outputs is Empty (escape): of the NaNs only this one is changed, into another.
constexpr uint32_t Empty = 0x7f7f7f7fu;
struct Mail {
  uint4* pieces;
  unsigned* seen;     // blocks that are done with it
  int size, readers;  // pieces, blocks
  uint64_t wait;      // ns: a wait that is not over then stops the program; 0: it lasts as long as the rows' maker takes
};

struct Shape {
  int rows, groups, chains, splits;
};

template <int Steps>
struct Group;
template <>
struct Group<4> {
  using Scales = uint32_t;
  using Piece = uint4;  // of a row's inputs: a lane loads it for one row in two
  uint4 code[8];
  uint32_t scale;
};
template <>
struct Group<2> {
  using Scales = uint16_t;
  using Piece = uint32_t;  // every lane for every row
  uint4 code[4];
  uint32_t scale;
};

__device__ __forceinline__ void trap() { asm volatile("trap;"); }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ uint32_t look(const uint32_t* at) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(at) : "memory");
  return v;
}
__device__ __forceinline__ uint4 look(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}
__device__ __forceinline__ bool gone(uint32_t w) { return w == Empty; }
__device__ __forceinline__ bool gone(const uint4& w) { return w.x == Empty | w.y == Empty | w.z == Empty | w.w == Empty; }
// Behind a barrier that all of a block's threads reached with their rows in hand: how many blocks were done with them before this one. Thread 0 asks.
__device__ __forceinline__ unsigned done(const Mail& mail) { return threadIdx.x ? 0 : atomicInc(mail.seen, mail.readers - 1); }
// At a block's end: the last one makes room for the next launch.
__device__ __forceinline__ void clear(const Mail& mail, unsigned before) {
  __shared__ bool last;
  if (threadIdx.x == 0) last = before == mail.readers - 1;
  __syncthreads();
  if (last)
#pragma unroll 1
    for (int i = threadIdx.x; i < mail.size; i += blockDim.x) mail.pieces[i] = make_uint4(Empty, Empty, Empty, Empty);
}
__device__ __forceinline__ uint32_t escape(uint32_t word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
// Four codes of a column: bytes 0 and 2 are inputs 0 and 1, bytes 1 and 3 inputs 2 and 3.
__device__ __forceinline__ void multiply(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t w) {
  const uint32_t low = ((w & 0x007f007fu) << 7) | ((w << 8) & 0x80008000u), high = ((w >> 1) & 0x3f803f80u) | (w & 0x80008000u);
  row_col(c, ax, ay, low, high);
}

// Waits: x comes from other blocks (mail). Mails: the outputs are for other blocks.
template <int Steps, bool Waits, bool Mails>
__device__ __forceinline__ void lean8_tile(const Plane& plane, int tile, int turn, const half* x, int64_t ldx, const Shape p, uint4* data, const Mail mail = {}) {
  constexpr int Pitch = PitchOf<Steps>, Half = Rows * Pitch, Width = 32 * Steps, Own = Steps == 4 ? Rows / 2 : Rows, Apart = Rows / Own;
  using Piece = typename Group<Steps>::Piece;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, row = min((lane & 3) + (lane >> 4) * 4, Rows - 1), span = p.groups / p.splits;
  const uint4* codes = plane.codes + static_cast<size_t>(tile) * p.groups * 2 * Steps * 32 + lane;
  const auto* scales = reinterpret_cast<const typename Group<Steps>::Scales*>(plane.scale) + static_cast<size_t>(tile) * p.groups;
  const int part = warp / p.chains, chain = (warp + turn) % p.chains, first = part * span + chain, end = (part + 1) * span;
  const int which = Steps == 4 ? lane >> 4 : 0, piece = Steps == 4 ? lane & 15 : lane;  // of the rows this lane loads, and of their inputs
  uint4* inputs = data + 2 * Half * warp;
  Group<Steps> here, next;
  Piece rows[Own];
  auto from = [&](int i, int g) { return reinterpret_cast<const Piece*>(x + min(which + Apart * i, p.rows - 1) * ldx + g * Width) + piece; };
  auto fetch = [&](int g) {
    next.scale = __ldcs(scales + g);
#pragma unroll
    for (int i = 0; i < 2 * Steps; ++i) next.code[i] = __ldcs(codes + (g * 2 * Steps + i) * 32);
  };
  auto ask = [&](int g) {
#pragma unroll
    for (int i = 0; i < Own; ++i) rows[i] = Waits ? __ldcg(from(i, g)) : __ldg(from(i, g));
  };
  float sum[8] = {};
  int held = 0, unit = 127;
  fetch(first), ask(first);
#pragma unroll 1
  for (int g = first;;) {
    const int ahead = g + p.chains;
    here = next;
    if (ahead < end) fetch(ahead);  // one group on its way while one is multiplied, or waited for
    if constexpr (Waits) {
      auto missing = [&] {
        bool some = false;
#pragma unroll
        for (int i = 0; i < Own; ++i) some |= gone(rows[i]);
        return __any_sync(0xffffffffu, some);
      };
      if (missing()) {
        const uint64_t until = mail.wait ? now() + mail.wait : ~uint64_t(0);
        do {  // one lane looks for one pair, so that a thousand waiting warps leave the second cache to the others; then all of them once more
          do {
            if (now() > until) trap();
          } while (__any_sync(0xffffffffu, lane == 31 && gone(look(reinterpret_cast<const uint32_t*>(from(Own - 1, g))))));
#pragma unroll
          for (int i = 0; i < Own; ++i) rows[i] = look(from(i, g));
        } while (missing());
      }
    }
#pragma unroll
    for (int i = 0; i < Own; ++i) reinterpret_cast<Piece*>(inputs + held + (which + Apart * i) * Pitch)[piece] = rows[i];
    __syncwarp();
    if (ahead < end) ask(ahead);
#pragma unroll
    for (int step = 0; step < Steps; ++step) {
      const int to = here.scale >> (8 * step) & 255;
      const float move = __uint_as_float(static_cast<uint32_t>(127 + unit - to) << 23);
      unit = to;
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[i] = __fmul_rn(sum[i], move);
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const uint4 q = here.code[2 * step + u], a = inputs[held + row * Pitch + 4 * step + 2 * u], b = inputs[held + row * Pitch + 4 * step + 2 * u + 1];
        multiply(sum, a.x, a.y, q.x);
        multiply(sum, a.z, a.w, q.y);
        multiply(sum, b.x, b.y, q.z);
        multiply(sum, b.z, b.w, q.w);
      }
    }
    if (ahead >= end) break;
    g = ahead;
    held = Half - held;
  }
  const float last = __uint_as_float(static_cast<uint32_t>(unit + 8) << 23);  // a code's bits are its value times 2^-8
  __syncthreads();
  unsigned before = 0;
  if constexpr (Waits) before = done(mail);  // its way to the memory and back lies beside the last sums
  float2* sums = reinterpret_cast<float2*>(data);
#pragma unroll
  for (int j = 0; j < 4; ++j) sums[((part * p.chains + chain) * 4 + j) * 32 + lane] = make_float2(__fmul_rn(sum[2 * j], last), __fmul_rn(sum[2 * j + 1], last));
  __syncthreads();
  const int m = (lane & 1) + (lane >> 4) * 4 + 2 * (warp & 1), column = 8 * ((lane >> 2) & 3) + (lane & 2) + 4 * (warp >> 1);
  if (warp < 4 && m < p.rows) {
    float2 total{};
    const float2* from = sums + threadIdx.x;
#pragma unroll 1
    for (int s = 0; s < p.splits; ++s) {
      float2 one{};
#pragma unroll 1
      for (int c = 0; c < p.chains; ++c, from += 128) one.x += from->x, one.y += from->y;
      total.x = s ? total.x + one.x : one.x;
      total.y = s ? total.y + one.y : one.y;
    }
    const half2 pair = __floats2half2_rn(total.x, total.y);
    half* const to = plane.out + plane.out_ld * m + tile * 32 + column;
    if constexpr (Mails) *reinterpret_cast<volatile uint32_t*>(to) = escape(*reinterpret_cast<const uint32_t*>(&pair));
    else *reinterpret_cast<half2*>(to) = pair;
  }
  if constexpr (Waits) clear(mail, before);
}

bool odd(const void* p, size_t to) { return !p || reinterpret_cast<uintptr_t>(p) % to; }
}  // namespace
