// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// VLLM_V41_PAIR6: the split query projection of a round's six rows (v41split.so: wq_a and wkv, Q8, a quarter on each of a stage's four
// cards, and the query's norm) with the work of a multiplying block dealt out to two kinds of warps. The same bytes and the same mailbox.
//
// Why: the order of a sum makes a chain of 320 multiplies, each of which waits for the one before it, and one warp works alone in its
// quarter of a unit. In v41split.so that warp also reads, stages and unpacks, and the multiplies wait for that too. Here two warps read
// and unpack one group ahead into shared memory, and two only fetch and multiply. Both kinds meet at one barrier, the last line of the
// one loop they share: a block's threads must all reach the same __syncthreads() (CUDA guide, 5.4.4.1), and build.sh counts them in the
// machine code. With a barrier for each kind the words were right and synccheck stopped the program.
//
// The mailbox holds one launch and has no turns: between two launches the caller must have a four-card sum on the same stream (every
// layer has two), which no card passes before all have finished this launch. Waiting blocks: six, behind the 28 that never wait.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Rows = 6, Query = 1280, Wide = 1792, Deep = 5120, Groups = Deep / 128, Chains = 4, Rounds = Groups / Chains;
constexpr int Cards = 4, Tiles = Wide / 32, Share = Tiles / Cards, Senders = 2 * Share;
constexpr int Pack = 8, Slots = Wide / Pack, Packs = Rows * Slots;
constexpr int Workers = 64, Threads = 2 * Workers;  // of a block: those that multiply (or collect), and those that read for them
constexpr unsigned Empty = 0x7f7f7f7fu;
// Shared memory in places of 16 bytes: the rows of two groups for each chain, then the weights of two groups for each pair of chains.
constexpr int Pitch = 17, Stripe = Rows * Pitch, Staged = 2 * Chains * Stripe, Weights = 16 * 32, Places = Staged + 2 * 2 * Weights;

struct Plane {  // Q8, tiles of 32 columns: a step of 32 weights is two words of 16 codes, a group four steps with one scale each
  const uint4 *codes, *scale;
  int tile0;
};
struct Args {
  uint4* box[Cards];  // [6, 224] and one word of the test builds
  int rank, rounds, halves, steps;  // ten groups a chain, two halves or four steps a group: from the host, or the compiler writes them all out
  const uint4* x;     // FP16 [6, 5120]
  Plane s[2];         // wq_a, wkv
  const float* norm;  // [1280]
  half *query, *key;  // [6, 1280], [6, 512]
};

__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ void two(float (&c)[8], const uint4& x, const uint4& w) {
  row_col(c, x.x, x.y, w.x, w.y);
  row_col(c, x.z, x.w, w.z, w.w);
}
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<uint32_t*>(&h); }

__device__ __forceinline__ void send(uint4* dst, uint4 value) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1,%2,%3,%4};"
               : : "l"(dst), "r"(value.x), "r"(value.y), "r"(value.z), "r"(value.w) : "memory");
}
__device__ __forceinline__ uint4 get(const uint4* src) {
  uint4 value;
  asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3}, [%4];"
               : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w) : "l"(src) : "memory");
  return value;
}
// One NaN pattern means "not there yet". Every finite number, zero and infinity passes unchanged. No half of a packet is that pattern, so a
// word of it, which arrives whole, is there when it is no longer two of them.
__device__ __forceinline__ unsigned escape(unsigned word) { return word ^ (__vcmpeq2(word, Empty) & 0x017f017fu); }
__device__ __forceinline__ bool missing(uint4 w) { return w.x == Empty | w.y == Empty | w.z == Empty | w.w == Empty; }

// A load from shared memory that stays between the multiplies it is written between: the compiler moves an ordinary one behind them all.
__device__ __forceinline__ unsigned shared_at(const void* p) {
  unsigned at;
  asm("{ .reg .u64 a; cvta.to.shared.u64 a, %1; cvt.u32.u64 %0, a; }" : "=r"(at) : "l"(p));
  return at;
}
template <int At>
__device__ __forceinline__ uint4 fetch(unsigned base) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4+%5];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(base), "n"(At));
  return v;
}
struct Step {
  uint4 x[4], w[4];
};
constexpr int StepX = 4 * 16, StepW = 4 * 32 * 16;  // bytes from a step to the next
template <int J, int Next = 0>
__device__ __forceinline__ void fetch(Step& s, unsigned x, unsigned w) {
  s.x[J] = fetch<Next * StepX + J * 16>(x), s.w[J] = fetch<Next * StepW + J * 32 * 16>(w);
}

// The group of 128 weights that lies at x and w, onto a warp's two chains.
__device__ __forceinline__ void multiply(float (&acc)[8], const Args& a, unsigned x, unsigned w) {
  const unsigned xb = x + 2 * StepX, wb = w + 2 * StepW;
  Step s[2];
  fetch<0>(s[0], x, w), fetch<1>(s[0], x, w), fetch<2>(s[0], x, w), fetch<3>(s[0], x, w);
#pragma unroll 1
  for (int half = 0; half < a.halves; ++half) {  // the step after the last is the first again, fetched and not used
    const unsigned x1 = half ? xb : x, w1 = half ? wb : w, x2 = half ? x : xb, w2 = half ? w : wb;
    two(acc, s[0].x[0], s[0].w[0]), fetch<0, 1>(s[1], x1, w1);
    two(acc, s[0].x[1], s[0].w[1]), fetch<1, 1>(s[1], x1, w1);
    two(acc, s[0].x[2], s[0].w[2]), fetch<2, 1>(s[1], x1, w1);
    two(acc, s[0].x[3], s[0].w[3]), fetch<3, 1>(s[1], x1, w1);
    two(acc, s[1].x[0], s[1].w[0]), fetch<0>(s[0], x2, w2);
    two(acc, s[1].x[1], s[1].w[1]), fetch<1>(s[0], x2, w2);
    two(acc, s[1].x[2], s[1].w[2]), fetch<2>(s[0], x2, w2);
    two(acc, s[1].x[3], s[1].w[3]), fetch<3>(s[0], x2, w2);
  }
}

struct Group {
  uint4 code[8], scale, x[Rows];
};
// A group that nobody reads: the warps that multiply say so in every round, or the compiler carries the readers' sixty registers round the
// loop for them too.
__device__ __forceinline__ Group nothing() {
  Group g;
#pragma unroll
  for (int i = 0; i < int(sizeof g / 4); ++i) asm("" : "=r"((&g.code[i / 4].x)[i % 4]));
  return g;
}
// 32 weights of a lane, from codes ^ 128 and the step's scale: (code ^ 128) - 128 times the scale, rounded once.
__device__ __forceinline__ uint32_t weight(uint32_t code, int bytes, half2 scale) {
  return as_bits(__hmul2(__hadd2(as_half2(__byte_perm(code, 0x64646464u, bytes)), as_half2(0xe480e480u)), scale));  // 0x64nn is 1024 + nn, 0xe480 -1152
}
// Lay down the rows and the weights of the group `round`, which was on its way, and send for the one after it. The codes first go as they are
// into the last eight of a lane's sixteen places for the weights, which frees their registers for the next loads; then a step at a time comes
// out of there and is unpacked over it: step 0 into places 0 to 3, ... step 2 from 12 and 13 into 8 to 11, step 3 from 14 and 15 into 12 to 15.
__device__ __forceinline__ void read_ahead(const Args& a, const Plane& s, int tile, int chain, int from, int column, int round, Group& group, uint4* rows, uint4* weights) {
  const bool lay = round >= 0 && round < a.rounds;
  uint4 *to = weights + (round & 1) * Weights, scale{};
  if (lay) {
#pragma unroll
    for (int r = 0; r < Rows; ++r) rows[(round & 1) * Stripe + r * Pitch + column] = group.x[r];
#pragma unroll
    for (int i = 0; i < 8; ++i) to[(8 + i) * 32] = group.code[i];
    scale = group.scale;
  }
  if (round + 1 < a.rounds) {
    const unsigned at = (unsigned(tile) * Groups + (round + 1) * Chains + chain) * 32;
    group.scale = __ldcs(s.scale + (at + from));
#pragma unroll
    for (int i = 0; i < 8; ++i) group.code[i] = __ldcs(s.codes + (at * 8 + from) + i * 32);
#pragma unroll
    for (int r = 0; r < Rows; ++r) group.x[r] = __ldg(a.x + ((round + 1) * Chains + chain) * 16 + column + Deep / 8 * r);
  }
  if (!lay) return;
  const uint4* raw = to + 8 * 32;
#pragma unroll 1
  for (int st = 0; st < a.steps; ++st, to += 4 * 32, raw += 2 * 32) {
    const uint4 code[2] = {raw[0], raw[32]};
    const half2 by = as_half2(__byte_perm(scale.x, scale.x, 0x1010));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t c0 = (&code[j / 2].x)[j % 2 * 2] ^ 0x80808080u, c1 = (&code[j / 2].x)[j % 2 * 2 + 1] ^ 0x80808080u;
      to[j * 32] = make_uint4(weight(c0, 0x4140, by), weight(c0, 0x4342, by), weight(c1, 0x4140, by), weight(c1, 0x4342, by));
    }
    scale.x = scale.y, scale.y = scale.z, scale.z = scale.w;
  }
}

// Sixteen columns of one tile.
__device__ __forceinline__ void project(const Args& a, uint4* data) {
  const int tile = a.rank * Share + blockIdx.x / 2, side = blockIdx.x % 2, lane = threadIdx.x & 31, pair = threadIdx.x / 32 % 2;
  const Plane& s = a.s[tile >= Query / 32];
  const int chain = pair * 2 + (lane >> 3 & 1), column = (lane & 7) + (lane >> 4) * 8;
  uint4 *rows = data + 2 * Stripe * chain, *weights = data + Staged + 2 * Weights * pair + lane;
  const unsigned x0 = shared_at(rows + min((lane & 3) + (lane >> 4) * 4, Rows - 1) * Pitch), w0 = shared_at(weights);
  const bool worker = threadIdx.x < Workers;
  float acc[8] = {};
  Group group;
  // In v41split.so's order, groups c, c + 4, ... of a chain c: while group `round` is laid down, the one before it is multiplied.
#pragma unroll 1
  for (int round = -1; round <= a.rounds; ++round) {
    if (!worker)
      read_ahead(a, s, tile - s.tile0, chain, (lane & 23) + side * 8, column, round, group, rows, weights);
    else {
      if (round > 0) multiply(acc, a, x0 + (round - 1 & 1) * Stripe * 16, w0 + (round - 1 & 1) * Weights * 16);
      group = nothing();
    }
    __syncthreads();
  }
  float2* red = reinterpret_cast<float2*>(data);
  if (worker) {
#pragma unroll
    for (int j = 0; j < 4; ++j) red[chain * 64 + j * 16 + column] = make_float2(acc[2 * j], acc[2 * j + 1]);
  }
  __syncthreads();
  // Twelve threads: eight columns of a row each, the chains added from the first to the last.
  if (threadIdx.x < 2 * Rows) {
    const int m = threadIdx.x / 2, half_side = threadIdx.x % 2;
    const float2* own = red + 16 * (m >> 1 & 1) + 8 * (m >> 2) + (m & 1) + 4 * half_side;
    unsigned v[4];
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      float2 sum{};
#pragma unroll
      for (int z = 0; z < Chains; ++z) {
        const float2 part = own[z * 64 + 32 * (i >> 1) + 2 * (i & 1)];
        sum.x += part.x, sum.y += part.y;
      }
      v[i] = escape(as_bits(__floats2half2_rn(sum.x, sum.y)));
    }
#pragma unroll
    for (int r = 0; r < Cards; ++r) send(a.box[r] + m * Slots + tile * 4 + side * 2 + half_side, make_uint4(v[0], v[1], v[2], v[3]));
  }
}

// One row: 224 packets, up to four a thread, which stands for threads t and t + 64 of norm.py's _short_rms.
struct Row {
  uint4 value[3][Workers], weight[3][2][Workers];
  float sum[2];
};
__device__ __forceinline__ void collect(const Args& a, Row& s) {
  const int t = threadIdx.x, row = blockIdx.x - Senders;
  const bool mine = t < Workers;  // the block is as wide as a multiplying one: the others only pass the barrier
  // Its packets in the order of the sum: the thread's eight squares, eight more from 1,024 on (as far as the row
  // goes), then those of thread t + 64, which has only eight. Last the key's, which passes through.
  auto place = [&](int i) { return t + (i == 0 ? 0 : i == 1 ? 2 * Workers : i == 2 ? Workers : Query / Pack); };
  auto there = [&](int i) { return i != 1 || t < Query / Pack - 2 * Workers; };
  float sum = 0.f, first = 0.f;
  if (mine) {
#pragma unroll 1
    for (int i = 0; i < 3; ++i)
      if (there(i)) {
        const uint4* from = reinterpret_cast<const uint4*>(a.norm) + 2 * place(i);
        s.weight[i][0][t] = __ldg(from), s.weight[i][1][t] = __ldg(from + 1);
      }
#pragma unroll 1
    for (int i = 0; i < 4; ++i) {
      if (i == 2) first = sum, sum = 0.f;
      if (!there(i)) continue;
      uint4 *slot = a.box[a.rank] + row * Slots + place(i), w;
      do w = get(slot);
      while (missing(w));
      send(slot, make_uint4(Empty, Empty, Empty, Empty));
      if (i == 3) {
        reinterpret_cast<uint4*>(a.key + row * (Wide - Query))[t] = w;
        break;
      }
      s.value[i][t] = w;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]);
        sum = __fadd_rn(__fadd_rn(sum, __fmul_rn(v.x, v.x)), __fmul_rn(v.y, v.y));
      }
    }
#pragma unroll 1
    for (int step = 16; step; step /= 2) {
      first = __fadd_rn(first, __shfl_xor_sync(0xffffffffu, first, step));
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffffu, sum, step));
    }
    if (t % 32 == 0) s.sum[t / 32] = __fadd_rn(first, sum);
  }
  __syncthreads();
  if (!mine) return;
  float mean, r;
  sum = __fadd_rn(s.sum[0], s.sum[1]);
  const float over = Query;
  asm("div.full.f32 %0,%1,%2;" : "=f"(mean) : "f"(sum), "f"(over));
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(r) : "f"(__fadd_rn(mean, 1.0e-20f)));
#pragma unroll 1
  for (int i = 0; i < 3; ++i)
    if (there(i)) {
      const uint4 w = s.value[i][t], by[2] = {s.weight[i][0][t], s.weight[i][1][t]};
      half2 out[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 v = __half22float2(reinterpret_cast<const half2*>(&w)[j]), n = reinterpret_cast<const float2*>(by)[j];
        out[j] = __floats2half2_rn(__fmul_rn(__fmul_rn(r, v.x), n.x), __fmul_rn(__fmul_rn(r, v.y), n.y));
      }
      reinterpret_cast<uint4*>(a.query + row * Query)[place(i)] = *reinterpret_cast<const uint4*>(out);
    }
}

__global__ void __launch_bounds__(Threads) pair6(const __grid_constant__ Args a) {
  __shared__ uint4 data[Places];
  static_assert(sizeof(Row) <= sizeof(data));
  if (blockIdx.x < Senders)
    project(a, data);
  else
    collect(a, *reinterpret_cast<Row*>(data));
}
}  // namespace

// The entries of v41split.so. A mailbox's bytes, and a new mailbox: every packet "not there yet".
extern "C" long long slim_split_bytes() { return (Packs + 1) * sizeof(uint4); }
extern "C" int slim_split_open(void* box) {
  if (const auto rc = cudaMemset(box, 0x7f, Packs * sizeof(uint4))) return rc;
  return cudaMemset(static_cast<uint4*>(box) + Packs, 0, sizeof(uint4));
}
// box: the four cards' mailboxes. at: x, codes and scales of wq_a, codes and scales of wkv, the norm's weight, query, key.
extern "C" int slim_split6(int rank, void* const* box, void* const* at, cudaStream_t stream) {
  Args a{};
  for (int i = 0; i < Cards; ++i) a.box[i] = static_cast<uint4*>(box[i]);
  a.rank = rank, a.rounds = Rounds, a.halves = 2, a.steps = 4, a.x = static_cast<const uint4*>(at[0]);
  for (int s = 0; s < 2; ++s) a.s[s] = {static_cast<const uint4*>(at[1 + 2 * s]), static_cast<const uint4*>(at[2 + 2 * s]), s * (Query / 32)};
  a.norm = static_cast<const float*>(at[5]), a.query = static_cast<half*>(at[6]), a.key = static_cast<half*>(at[7]);
  pair6<<<Senders + Rows, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}
