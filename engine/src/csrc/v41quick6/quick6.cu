// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_QUICK6: a target layer's attention for the six rows of a round, turn6.cu's work and bytes in a shorter time.
//
// Only two things have to follow one another here, both chains of tensor-core steps, each of which waits for the one before: a
// score's 128 steps over the 512 values of a key, and an output's 160 steps over the row's 640 keys. The rest is done beside
// them or while something else is on its way:
//  - Four warps have the chains. The other four bring what the second chain needs while the first runs, and clear up during the second.
//  - A packed key is taken apart one turn of the loop before its steps, not between them.
//  - Every block makes the rows' own window keys for itself, of the columns it needs, while its other keys come from memory.
//  - Eight lanes read 128 bytes in a row; no two lanes of a warp want one bank of shared memory at a time.
//  - A block says that a score is there by the score: memory between the blocks holds Empty before, which no score is. So no fence
//    is needed, which would wait for every write and throw away what the unit keeps of memory. The last of the four blocks that
//    read a head's scores puts Empty back.
//
// 60 blocks, ten a row, as in turn6: each forms the scores of 64 keys, the first eight those of the chosen keys, the last two
// those of the window; the first eight then wait for the other scores of their row and form 128 output columns of eight heads.
// All 60 fit on the 80 units at once, so a block that waits never keeps another out; two workers on a card start their blocks in
// order, so only one row of a launch can be half in. A wait that is not over after WaitNs stops the program.
//
// The sums: both products run over their inner index in steps of four, ascending, in one chain; the softmax adds eight
// neighbours in a thread, then lanes 16 8 4 2 1 apart, then the groups of 256 keys as (0 + 2) + 1; the norm adds four
// neighbours, places 64 32 16 8 4 apart, then quarters (0 + 2) + (1 + 3).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#ifdef LATE6  // one more block, for the settle before this launch (csrc/v41late6)
#include "../v41late6/balance.cuh"
#endif
#ifdef AHEAD  // and blocks that read the next launch's weights (csrc/v41ahead)
#include "../v41ahead/ahead.cuh"
#endif

// ONCE(address): a read of a chosen key, which nothing after this launch reads. VLLM_V41_EVICT6's build (V41_EVICT) marks it, so that its line is the
// first to leave the second cache and the round's programs stay there. No value changes; without V41_EVICT the machine code is what it was.
#ifdef V41_EVICT
#define ONCE(address) __ldcs(address)
#else
#define ONCE(address) __ldg(address)
#endif

namespace {
constexpr int Heads = 16, Dim = 512, Rows = 6;
constexpr int Near = 128, Far = 512, Keys = Near + Far;  // the window, then the chosen keys
constexpr int Slices = 10, Slice = Keys / Slices;
constexpr int Outs = 8, Out = 128, Half = Heads / 2, Parts = Dim / Out;  // two halves of the heads, four of 128
constexpr int Threads = 256, Chains = 4;  // of its warps, those that have the chains
constexpr int Packed = 288, Stage = 160;  // a key's bytes; 128 columns of two keys in shared memory, codes and scales
constexpr int Turn = 64;                 // the last columns of a key, turned by its position
constexpr float Scale = 0.04419417382415922f;  // 512 ** -0.5
constexpr float Times = 128.f;                 // what an unpacked value lacks (pair())
constexpr float ToLog2 = 1.4426950216293335f;  // 0x3fb8aa3b, as in the server's program
constexpr uint32_t Empty = 0xffffffffu;        // a number that is none; the card's own such results are 0x7fffffff
constexpr uint64_t WaitNs = 10'000'000'000;

struct Args {
  const half* q;             // [6, 16, 512], wq_b's output
  const half* low;           // [6, 512], wkv's output
  const float* norm;         // [512], the window keys' norm
  half* ring;                // [256, 512], the window keys of earlier positions
  const int64_t* positions;  // [6], ascending by one from the first
  const bool* valid;         // [6]
  const int* topk;           // [6, 512], chosen compressed positions, -1 for none
  const uint8_t* hot;        // [rows, 288], rows a power of two
  const float *sink, *angles;  // [16]; [>= 6, 64], a row's cos then sin (step_rope.py)
  uint32_t* scores;          // [6, 16, 640], FP32 between the blocks; Empty before and after a launch
  unsigned* taken;           // [6, 2, 4], for two heads each: how many of the four blocks have read their scores; 0 before and after
  half* made;                // [7, 512], the rows' own window keys, for who comes after; then zeros
  half* out;                 // [6, 16, 512], turned back and rounded to E4M3
  int rows, ratio;
  bool insert;               // put the rows' own keys into the ring
#ifdef STAMPS
  uint64_t* stamps;          // [60, Marks, 2]
#endif
#ifdef LATE6
  late6::Late late;
#endif
#ifdef AHEAD
  ahead::Plan ahead;
#endif
};

// One tensor-core step: c[8 x 8] += a[8 x 4] b[4 x 8]. A lane holds row (lane & 3) + 4 * (lane >> 4) of a, four places of
// K; of b the column with that number, or in row order the K lane & 3 with columns 4 * (lane >> 4) + 0..3.
__device__ __forceinline__ void row_col(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ void row_row(float (&c)[8], uint32_t ax, uint32_t ay, uint32_t bx, uint32_t by) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7]) : "r"(ax), "r"(ay), "r"(bx), "r"(by));
}
__device__ __forceinline__ int frag_row(int lane, int i) { return (lane & 1) + (i & 2) + (lane >> 4) * 4; }
__device__ __forceinline__ int frag_col(int lane, int i) { return ((lane >> 2) & 3) * 8 + (lane & 2) + (i >> 2) * 4 + (i & 1); }
__device__ __forceinline__ half2 as_half2(uint32_t v) { return *reinterpret_cast<const half2*>(&v); }
__device__ __forceinline__ uint32_t as_bits(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }

// 2 ** x with results under 2 ** -126 as 0. The server's keep them; no sum here that has one of 2 ** -102 feels them, and the
// others are added to 1 or more or rounded to FP16.
__device__ __forceinline__ float expo(float a) {
  float z;
  asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(__fmul_rn(a, ToLog2)));
  return z;
}
// div.full.f32 multiplies by this wherever the divisor is neither subnormal nor over 2 ** 126.
__device__ __forceinline__ float inverse(float a) {
  float z;
  asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ float root_of(float a) {
  float z;
  asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(z) : "f"(a));
  return z;
}
__device__ __forceinline__ void trap() { asm volatile("trap;"); }
__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
#ifdef STAMPS
constexpr int Marks = 16;
#define STAMP(i) if (threadIdx.x % 128 == 0) { const int m = (blockIdx.x * Marks + (i) + threadIdx.x / 128 * 8) * 2; a.stamps[m] = now(); a.stamps[m + 1] = clock64(); }
#else
#define STAMP(i)
#endif
__device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }

// Between blocks: two scores in one store of eight bytes, so one of them tells of both.
__device__ __forceinline__ void put(uint32_t* to, float x, float y) {
  *reinterpret_cast<volatile uint64_t*>(to) = uint64_t(__float_as_uint(y)) << 32 | __float_as_uint(x);
}
__device__ __forceinline__ void peek(const uint64_t* src, uint64_t* v) {
  asm volatile("ld.volatile.global.v2.b64 {%0,%1}, [%2];" : "=l"(v[0]), "=l"(v[1]) : "l"(src) : "memory");
}

// A packed key: codes of four bits (sign, two bits of exponent, one of mantissa) and for every sixteen a scale in E4M3. As bits 15
// and 11..9 of an FP16 a code is 2 ** -14 of its value, the two without an exponent as well. A scale is held 2 ** 7 times too
// great, which FP16 has room for. Their product has six significant bits and none below 2 ** -17: exact, 2 ** -7 of the value, and
// so is every sum of a chain it goes into.
//
// A word of eight codes is laid so that codes i and i + 4 are the two halves of one register.
template <int I>
__device__ __forceinline__ uint32_t pair(uint32_t v, half2 scale) {
  const uint32_t size = I < 3 ? v << (9 - 4 * (I < 3 ? I : 0)) : v >> 3, sign = v << (12 - 4 * I);
  return as_bits(__hmul2(as_half2((size & 0x0e000e00u) | (sign & 0x80008000u)), scale));
}
__device__ __forceinline__ half2 lows(half2 v) { return __half2half2(__low2half(v)); }
__device__ __forceinline__ half2 highs(half2 v) { return __half2half2(__high2half(v)); }
// Two scales, bytes 0 and 2 of v.
__device__ __forceinline__ uint32_t scales(unsigned v) {
  v &= 0x007f007fu;
  const unsigned none = ((v + 0x00010001u) >> 7) & 0x00010001u;
  return as_bits(__hmul2(as_half2(v << 7), as_half2(0x78007800u))) | none * 0x7fffu;
}

// (even, odd) turned by the angle whose cosine and sine these are, each product rounded.
__device__ __forceinline__ float2 rotate(float2 v, float c, float s) {
  return make_float2(__fsub_rn(__fmul_rn(v.x, c), __fmul_rn(v.y, s)), __fadd_rn(__fmul_rn(v.x, s), __fmul_rn(v.y, c)));
}
__device__ __forceinline__ half2 turned(half2 v, float c, float s) {
  const float2 u = rotate(__half22float2(v), c, s);
  return __floats2half2_rn(u.x, u.y);
}
// E4M3 round trip with an exact power-of-two scale, as astra_rope._qdq_groups.
__device__ __forceinline__ int trip_exponent(float amax) {
  const float t = __fmul_rn(fmaxf(amax, 1.0e-4f), 1.0f / 448.0f);
  return ((__float_as_int(t) + 0x7fffff) & 0x7f800000) - (6 << 23);
}
__device__ __forceinline__ float trip(float x, int lowest) {
  const float a = fabsf(x);
  const int e = max(__float_as_int(a) & 0x7f800000, lowest);
  const float bias = __int_as_float(e + (20 << 23));
  return copysignf(__fsub_rn(__fadd_rn(a, bias), bias), x);
}
// Four of a group's 128 values, which one warp holds.
__device__ __forceinline__ uint2 tripped(half2 x, half2 y) {
  const float2 f = __half22float2(x), g = __half22float2(y);
  float most = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(g.x), fabsf(g.y)));
#pragma unroll
  for (int d = 16; d; d >>= 1) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  const int lowest = trip_exponent(most);
  return make_uint2(as_bits(__floats2half2_rn(trip(f.x, lowest), trip(f.y, lowest))), as_bits(__floats2half2_rn(trip(g.x, lowest), trip(g.y, lowest))));
}

// Shared memory of a block, in bytes. A window block (8, 9): its 64 keys as FP16, the queries. The others: this block's 128
// columns of all 512 chosen keys, the queries, the 64 keys to score with their scales, where all 512 lie; the probabilities, the
// block's columns of the own keys; when the scores are out, the window's columns over queries and codes, and the sums.
// Both chains read one turn past their end: what lies there is written by nobody at that time.
constexpr int K = 1024;
constexpr int NearAt = 0, NearQueryAt = 64 * K;
constexpr int StageAt = 0, QueryAt = 40 * K, CodeAt = 56 * K, ScaleAt = 72 * K, PlaceAt = 76 * K, ProbAt = 80 * K, OwnAt = 90 * K;
constexpr int WindowAt = 40 * K, SumAt = 76 * K, SharedBytes = 92 * K;
static_assert(StageAt + Far / 2 * Stage == QueryAt && QueryAt + Heads * Dim * 2 == CodeAt && CodeAt + Slice * Dim / 2 == ScaleAt && ScaleAt + Slice * 64 == PlaceAt);
static_assert(PlaceAt + Far * 8 == ProbAt && ProbAt + Keys * Half * 2 == OwnAt && OwnAt + Rows * Out * 2 <= SharedBytes);
static_assert(WindowAt + Near * Out * 2 + K <= SumAt && SumAt + Half * Out * 2 <= ProbAt && NearAt + Slice * Dim * 2 == NearQueryAt && NearQueryAt + Heads * Dim * 2 <= SharedBytes);

template <class T>
__device__ __forceinline__ T* in(uint8_t* shared, int at) { return reinterpret_cast<T*>(shared + at); }
// Where sixteen bytes of a scored key lie, in sixteens: eight neighbouring pieces of a key, or a piece of eight neighbouring keys, in eight different places of 128 bytes.
__device__ __forceinline__ int slot(int piece, int key) { return piece * Slice + (key & ~7) + ((key + piece) & 7); }

// What a row sees of the window: its key k has position first + k; those from the round's first position on are the round's own.
struct Window {
  int first, start;
  unsigned earlier, all;
  __device__ __forceinline__ Window(const Args& a, int row) : first(int(a.positions[row]) - (Near - 1)), start(int(a.positions[0])) {
    const bool valid = a.valid[row];
    earlier = valid ? max(start, 0) : 0, all = valid ? max(start + Rows, 0) : 0;
  }
  __device__ __forceinline__ bool sees(int k) const { return unsigned(first + k) < all; }
  __device__ __forceinline__ bool old(int k) const { return unsigned(first + k) < earlier; }
  __device__ __forceinline__ bool own(int k) const { return sees(k) && !old(k); }
  // Where an earlier key lies; zeros for one that the row does not see, or that is not in memory yet.
  __device__ __forceinline__ const half* key(const Args& a, int k) const { return old(k) ? a.ring + ((first + k) & 255) * Dim : a.made + Rows * Dim; }
};

// The rows' own window keys, a warp a row. A lane has four neighbouring values of every quarter, beginning with quarter `from`.
struct Own {
  uint2 raw[Parts];
  float4 norm[Parts];
  float2 cosine, sine;
  int from;
  __device__ __forceinline__ void ask(const Args& a, int quarter) {
    const int row = threadIdx.x >> 5, lane = threadIdx.x & 31;
    from = quarter;
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
      const int at = ((from + p) & 3) * 32 + lane;
      raw[p] = __ldg(reinterpret_cast<const uint2*>(a.low) + row * (Dim / 4) + at);
      norm[p] = __ldg(reinterpret_cast<const float4*>(a.norm) + at);
    }
    const float2* angle = reinterpret_cast<const float2*>(a.angles + row * Turn) + (lane & 15);
    cosine = __ldg(angle), sine = __ldg(angle + Turn / 4);
  }
  // One over the root of the mean square. Any quarter may come first: 0 + 2 and 1 + 3 stay pairs, and a sum does not feel the order of its two terms.
  __device__ __forceinline__ float root() const {
    float sum[Parts];
#pragma unroll
    for (int p = 0; p < Parts; ++p) {
      const float2 x = __half22float2(as_half2(raw[p].x)), y = __half22float2(as_half2(raw[p].y));
      sum[p] = add(add(add(__fmul_rn(x.x, x.x), __fmul_rn(x.y, x.y)), __fmul_rn(y.x, y.x)), __fmul_rn(y.y, y.y));
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
#pragma unroll
      for (int p = 0; p < Parts; ++p) sum[p] = add(sum[p], __shfl_xor_sync(~0u, sum[p], d));
    return root_of(add(__fmul_rn(add(add(sum[0], sum[2]), add(sum[1], sum[3])), 1.f / Dim), 1.0e-20f));
  }
  // The first quarter still held: normed, turned, rounded. The next one takes its place.
  __device__ __forceinline__ uint2 make(float root) {
    const float2 f = __half22float2(as_half2(raw[0].x)), g = __half22float2(as_half2(raw[0].y));
    half2 x = __floats2half2_rn(__fmul_rn(__fmul_rn(f.x, root), norm[0].x), __fmul_rn(__fmul_rn(f.y, root), norm[0].y));
    half2 y = __floats2half2_rn(__fmul_rn(__fmul_rn(g.x, root), norm[0].z), __fmul_rn(__fmul_rn(g.y, root), norm[0].w));
    if (from == Parts - 1 && (threadIdx.x & 31) >= 16) x = turned(x, cosine.x, sine.x), y = turned(y, cosine.y, sine.y);
#pragma unroll
    for (int p = 1; p < Parts; ++p) raw[p - 1] = raw[p], norm[p - 1] = norm[p];
    ++from;
    return tripped(x, y);
  }
};
// For a block that sums values its own 128 columns; for the one that scores them all. A row's own also goes to the ring, whose place held position - 256, which no row of this round sees.
__device__ __forceinline__ void own_keys(const Args& a, Own& own, const Window& w, int row, bool far, uint8_t* shared) {
  const int j = threadIdx.x >> 5, lane = threadIdx.x & 31, key = w.start + j - w.first - (Near - Slice);
  const float root = own.root();
#pragma unroll 1
  for (int p = 0; p < (far ? 1 : Parts); ++p) {
    const uint2 made = own.make(root);
    const int at = p * 32 + lane;
    if (far) {
      in<uint2>(shared, OwnAt)[threadIdx.x] = made;
      continue;
    }
    if (!row) reinterpret_cast<uint2*>(a.made)[j * (Dim / 4) + at] = made;
    if (w.all && key < Slice) in<uint2>(shared, NearAt)[slot(at >> 1, key) * 2 + (at & 1)] = made;
    if (j == row && a.insert && w.sees(Near - 1)) reinterpret_cast<uint2*>(a.ring + ((w.first + Near - 1) & 255) * Dim)[at] = made;
  }
}

// The queries, [half of the heads][64 pieces][head], so that eight lanes read 128 bytes in a row. The last eight pieces are turned by the row's position.
struct Queries {
  uint4 q[4];
  float4 cosine, sine;
  __device__ __forceinline__ void ask(const Args& a, int row) {
    const int t = threadIdx.x;
    const uint4* query = reinterpret_cast<const uint4*>(a.q) + (row * Heads + (t & 7)) * 64 + (t >> 3);
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = __ldg(query + (i >> 1) * Half * 64 + (i & 1) * 32);
    const float4* angle = reinterpret_cast<const float4*>(a.angles + row * Turn) + ((t >> 3) & 7);
    cosine = __ldg(angle), sine = __ldg(angle + Turn / 8);
  }
  __device__ __forceinline__ uint4 turn(const uint4& v) const {
    return make_uint4(
        as_bits(turned(as_half2(v.x), cosine.x, sine.x)), as_bits(turned(as_half2(v.y), cosine.y, sine.y)),
        as_bits(turned(as_half2(v.z), cosine.z, sine.z)), as_bits(turned(as_half2(v.w), cosine.w, sine.w)));
  }
  __device__ __forceinline__ void keep(uint4* to) {
    const int t = threadIdx.x;
    if (t >= Threads - Turn / 8 * Half) q[1] = turn(q[1]), q[3] = turn(q[3]);
#pragma unroll
    for (int i = 0; i < 4; ++i) to[(i >> 1) * 512 + (i & 1) * 256 + t] = q[i];
  }
};

// Where the chosen keys lie. `kept`: which of the 64 to score the row sees.
__device__ __forceinline__ void find(const Args& a, int row, int slice, uint8_t* shared, bool* kept) {
  const int t = threadIdx.x;
  int r[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) r[i] = __ldg(a.topk + row * Far + i * Threads + t);
  const int seen = a.valid[row] ? (int(a.positions[row]) + 1) >> (a.ratio - 1) : 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const bool sees = r[i] >= 0 && r[i] < seen;
    in<const uint8_t*>(shared, PlaceAt)[i * Threads + t] = sees ? a.hot + size_t(r[i] & (a.rows - 1)) * Packed : reinterpret_cast<const uint8_t*>(a.made + Rows * Dim);
    if ((i * Threads + t) / Slice == slice) kept[t % Slice] = sees;
  }
}
// The 64 keys that a block scores: eight lanes have 128 neighbouring bytes of one, a thread two keys 32 apart.
struct Scored {
  uint4 v[16];
  __device__ __forceinline__ void ask_far(int slice, uint8_t* shared) {
    const int t = threadIdx.x;
    const uint8_t* const* place = in<const uint8_t*>(shared, PlaceAt) + slice * Slice + (t >> 3);
    const uint8_t* key[2] = {place[0], place[32]};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int piece = (i & 1) * 8 + (t & 7);
      v[i] = ONCE(reinterpret_cast<const uint4*>(key[i >> 1]) + piece);
      v[4 + i].x = ONCE(reinterpret_cast<const uint16_t*>(key[i >> 1] + Dim / 2) + piece);
    }
  }
  // Sixteen codes that lie side by side in two words, each word two steps of the chain: places 0 1 2 3 and 4 5 6 7 as (0 4 2 6 | 1 5 3 7).
  __device__ __forceinline__ static uint2 laid(uint32_t a, uint32_t b) {
    const uint32_t p = __byte_perm(a, b, 0x5410), q = __byte_perm(a, b, 0x7632), m = 0x0f0f0f0fu;
    const uint32_t even = (p & m) | ((q << 4) & ~m), odd = ((p >> 4) & m) | (q & ~m);
    return make_uint2(__byte_perm(even, odd, 0x5410), __byte_perm(even, odd, 0x7632));
  }
  __device__ __forceinline__ void keep_far(uint8_t* shared) const {
    const int t = threadIdx.x, key = t >> 3;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int piece = (i & 1) * 8 + (t & 7), k = key + (i >> 1) * 32;
      const uint2 x = laid(v[i].x, v[i].y), y = laid(v[i].z, v[i].w);
      in<uint4>(shared, CodeAt)[slot(piece, k)] = make_uint4(x.x, x.y, y.x, y.y);
      in<uint32_t>(shared, ScaleAt)[piece * Slice + k] = scales(__byte_perm(v[4 + i].x, 0, 0x4140));
    }
  }
  __device__ __forceinline__ void ask_near(const Args& a, const Window& w, int from) {
    const int t = threadIdx.x;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint4* key = reinterpret_cast<const uint4*>(w.key(a, from + h * 32 + (t >> 3))) + (t & 7);
#pragma unroll
      for (int i = 0; i < 8; ++i) v[h * 8 + i] = __ldg(key + i * 8);
    }
  }
  __device__ __forceinline__ void keep_near(const Window& w, int from, uint8_t* shared) const {
    const int t = threadIdx.x, key = t >> 3;
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (!w.own(from + h * 32 + key))  // those are made here
#pragma unroll
        for (int i = 0; i < 8; ++i) in<uint4>(shared, NearAt)[slot(i * 8 + (t & 7), key) + h * 32] = v[h * 8 + i];
  }
};

// Beside the first chain, by the other four warps: this block's 128 columns of all 512 chosen keys, [64 pairs of steps][4 keys of a
// step]: 32 words of codes, then eight pairs of scales. A word has four columns of the first step's key and the same four of the
// second's, columns (0 4 | 1 5) or (2 6 | 3 7) of eight.
__device__ __forceinline__ void bring_stage(int part, uint8_t* shared) {
  const int u = threadIdx.x - Chains * 32, z = u & 3;
#pragma unroll 1
  for (int h = 0; h < 2; ++h) {
    uint4 code[4][2];
    uint32_t scale[4][2];
    const int first = h * 128 + (u >> 2);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
      for (int s = 0; s < 2; ++s) {
        const int at = first + i * 32;
        const uint8_t* key = in<const uint8_t*>(shared, PlaceAt)[(at & ~3) * 2 + s * 4 + (at & 3)];
        code[i][s] = ONCE(reinterpret_cast<const uint4*>(key) + part * 4 + z);
        scale[i][s] = ONCE(reinterpret_cast<const uint16_t*>(key + Dim / 2) + part * 4 + z);
      }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint8_t* to = shared + StageAt + (first + i * 32) * Stage;
      const uint4 &a = code[i][0], &b = code[i][1];
      constexpr unsigned Even = 0x6240, Odd = 0x7351;
      reinterpret_cast<uint4*>(to)[z * 2] = make_uint4(__byte_perm(a.x, b.x, Even), __byte_perm(a.x, b.x, Odd), __byte_perm(a.y, b.y, Even), __byte_perm(a.y, b.y, Odd));
      reinterpret_cast<uint4*>(to)[z * 2 + 1] = make_uint4(__byte_perm(a.z, b.z, Even), __byte_perm(a.z, b.z, Odd), __byte_perm(a.w, b.w, Even), __byte_perm(a.w, b.w, Odd));
      reinterpret_cast<uint2*>(to + Out)[z] = make_uint2(scales(__byte_perm(scale[i][0], scale[i][1], 0x4440)), scales(__byte_perm(scale[i][0], scale[i][1], 0x5551)));
    }
  }
}

// The window's columns for the second product, [warp][32 steps][4 keys][32 columns], eight as (0 4 1 5 2 6 3 7).
struct Columns {
  uint4 v[8];
  __device__ __forceinline__ void ask(const Args& a, const Window& w, int part) {
    const int t = threadIdx.x;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4* key = reinterpret_cast<const uint4*>(w.key(a, h * 32 + (t >> 3))) + part * (Out / 8) + (t & 7);
#pragma unroll
      for (int i = 0; i < 2; ++i) v[h * 2 + i] = __ldg(key + i * 8);
    }
  }
  __device__ __forceinline__ void keep(const Window& w, uint8_t* shared) {
    const int t = threadIdx.x, key = t >> 3, own = w.first + 96 + key - w.start;  // only the last six of the window can be the round's own
    if (w.own(96 + key))
#pragma unroll
      for (int i = 0; i < 2; ++i) v[6 + i] = in<uint4>(shared, OwnAt)[own * (Out / 8) + i * 8 + (t & 7)];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const uint4& c = v[h * 2 + i];
        in<uint4>(shared, WindowAt)[(i * 2 + ((t >> 2) & 1)) * 512 + (h * 32 + key) * 4 + (t & 3)] =
            make_uint4(__byte_perm(c.x, c.z, 0x5410), __byte_perm(c.x, c.z, 0x7632), __byte_perm(c.y, c.w, 0x5410), __byte_perm(c.y, c.w, 0x7632));
      }
  }
};

// Scores of one warp: eight heads, 32 keys, one chain over the 512 values. Every turn of a loop loads and unpacks for the next.
__device__ __forceinline__ void near_scores(float (&c)[8], const uint4* q, const uint4* keys, int key) {
  keys += key & ~7;
  uint4 x = q[0], k = keys[key & 7];
#pragma unroll 2
  for (int i = 1; i <= 64; ++i) {
    const uint4 y = q[i * 8], n = keys[i * Slice + ((key + i) & 7)];
    row_col(c, x.x, x.y, k.x, k.y);
    row_col(c, x.z, x.w, k.z, k.w);
    x = y, k = n;
  }
}
struct Two {  // steps
  uint2 a, b;
};
__device__ __forceinline__ Two unpack(uint32_t v, half2 scale) { return {make_uint2(pair<0>(v, scale), pair<2>(v, scale)), make_uint2(pair<1>(v, scale), pair<3>(v, scale))}; }
__device__ __forceinline__ void two_steps(float (&c)[8], const uint4& q, const Two& k) {
  row_col(c, q.x, q.y, k.a.x, k.a.y);
  row_col(c, q.z, q.w, k.b.x, k.b.y);
}
__device__ __forceinline__ void far_scores(float (&c)[8], const uint4* q, const uint4* keys, int key, const half2* scale) {
  keys += key & ~7, scale += key;
  uint4 v = keys[key & 7], x[4] = {q[0], q[8], q[16], q[24]};
  half2 s = scale[0];
  Two k0 = unpack(v.x, lows(s));
#pragma unroll 2
  for (int p = 1; p <= 16; ++p) {  // pieces of 32 values
    const uint4 w = keys[p * Slice + ((key + p) & 7)];
    const half2 t = scale[p * Slice];
    uint4 y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = q[(p * 4 + i) * 8];
    const Two k1 = unpack(v.y, lows(s)), k2 = unpack(v.z, highs(s)), k3 = unpack(v.w, highs(s)), next = unpack(w.x, lows(t));
    two_steps(c, x[0], k0), two_steps(c, x[1], k1), two_steps(c, x[2], k2), two_steps(c, x[3], k3);
    k0 = next, v = w, s = t;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = y[i];
  }
}

// Lanes 16 8 4 2 1 apart.
__device__ __forceinline__ float over(float x) {
#pragma unroll
  for (int i = 16; i; i >>= 1) x = add(x, __shfl_xor_sync(~0u, x, i));
  return x;
}

// A row's scores of eight heads, one a warp. A thread has eight neighbouring keys of the first 256, of the second 256 and of the
// last 128. Those are for lanes 0..15; the others add zeros there, so all three sums have one form.
struct Scores {
  float e[3][8];
  __device__ __forceinline__ void wait(const Args& a, int row, int head0) {
    const int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint64_t* from = reinterpret_cast<const uint64_t*>(a.scores + size_t(row * Heads + head0 + head) * Keys);
    const uint64_t until = now() + WaitNs;
    uint64_t v[12];
    for (bool there = false; !there;) {
      if (now() > until) trap();
#pragma unroll
      for (int i = 0; i < 6; ++i) peek(from + (i >> 1) * 128 + (i < 4 ? lane : lane & 15) * 4 + (i & 1) * 2, v + 2 * i);
      there = true;
#pragma unroll
      for (int i = 0; i < 12; ++i) there &= uint32_t(v[i]) != Empty;
    }
#pragma unroll
    for (int i = 0; i < 24; ++i) e[i >> 3][i & 7] = i < 16 || lane < 16 ? __uint_as_float(uint32_t(v[i >> 1] >> (i & 1) * 32)) : -INFINITY;
  }
};
// Their probabilities, [80 pairs of steps][head][8 keys].
__device__ __forceinline__ void probabilities(const Args& a, Scores& s, int head0, uint4* prob) {
  const int head = threadIdx.x >> 5, lane = threadIdx.x & 31;
  float(&e)[3][8] = s.e;
  float third[3];
  const float sink = __ldg(a.sink + head0 + head);
  float peak = sink;
#pragma unroll
  for (int i = 0; i < 24; ++i) peak = fmaxf(peak, e[i >> 3][i & 7]);
#pragma unroll
  for (int i = 16; i; i >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, i));
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      e[r][i] = expo(__fsub_rn(e[r][i], peak));
      third[r] = i ? add(third[r], e[r][i]) : e[r][0];
    }
    third[r] = over(third[r]);
  }
  const float part = inverse(add(add(add(third[0], third[2]), third[1]), expo(__fsub_rn(sink, peak))));
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = as_bits(__floats2half2_rn(__fmul_rn(e[r][2 * i], part), __fmul_rn(e[r][2 * i + 1], part)));
    if (r < 2 || lane < 16) prob[(r * 32 + lane) * Half + head] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
// Beside the second chain, by the other four warps, two heads each: the last of the four blocks that have read these scores empties their places.
__device__ __forceinline__ void clear(const Args& a, int row, int head0) {
  const int pair = (threadIdx.x >> 5) - Chains, lane = threadIdx.x & 31;
  unsigned before = 0;
  if (!lane) before = atomicInc(a.taken + (row * 2 + head0 / Half) * Chains + pair, Parts - 1);
  if (__shfl_sync(~0u, before, 0) != Parts - 1) return;
  uint4* to = reinterpret_cast<uint4*>(a.scores + size_t(row * Heads + head0 + pair * 2) * Keys) + lane;
#pragma unroll
  for (int i = 0; i < 2 * Keys / 4 / 32; ++i) to[i * 32] = make_uint4(Empty, Empty, Empty, Empty);
}

// Eight heads by 32 columns, one chain over the 640 keys. c is 2 ** -7 of the sum.
__device__ __forceinline__ void values(const uint4* prob, const uint2* window, const uint8_t* stage, float (&c)[8]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, k = lane & 3, eight = (lane >> 2) & 3, half = lane >> 4;
  prob += k + half * 4;
  window += (warp * Near + k) * 8 + eight * 2 + half;
  uint4 w = prob[0];
  {
    uint2 b0 = window[0], b1 = window[32];
#pragma unroll 2
    for (int m = 1; m <= Near / 8; ++m) {
      const uint4 x = prob[m * Half];
      const uint2 n0 = window[m * 64], n1 = window[m * 64 + 32];
      row_row(c, w.x, w.y, b0.x, b0.y);
      row_row(c, w.z, w.w, b1.x, b1.y);
      w = x, b0 = n0, b1 = n1;
    }
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) c[i] = __fmul_rn(c[i], 1 / Times);
  prob += Near / 8 * Half, stage += k * Stage;
  const uint32_t* code = reinterpret_cast<const uint32_t*>(stage) + warp * 8 + eight * 2 + half;
  const half2* scale = reinterpret_cast<const half2*>(stage + Out) + warp * 2 + (eight >> 1);
  auto unpacked = [&](int m) {
    const uint32_t v = code[m * Stage];
    const half2 s = scale[m * Stage], first = lows(s), second = highs(s);
    return make_uint4(pair<0>(v, first), pair<1>(v, first), pair<2>(v, second), pair<3>(v, second));
  };
  uint4 b = unpacked(0);
#pragma unroll 2
  for (int m = 1; m <= Far / 8; ++m) {
    const uint4 x = prob[m * Half], n = unpacked(m);
    row_row(c, w.x, w.y, b.x, b.y);
    row_row(c, w.z, w.w, b.z, b.w);
    w = x, b = n;
  }
}

__global__ void __launch_bounds__(Threads, 1) quick6_kernel(const __grid_constant__ Args a) {
#ifdef LATE6
#ifdef AHEAD
  if (blockIdx.x > Rows * Slices) return ahead::read(a.ahead, blockIdx.x - Rows * Slices - 1);
  if (blockIdx.x == Rows * Slices && !a.late.sums) return;
#endif
  if (blockIdx.x == Rows * Slices) return late6::coefficients(a.late);
#endif
  extern __shared__ __align__(16) uint8_t shared[];
  __shared__ __align__(16) bool kept[Slice];
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  const int row = blockIdx.x / Slices, slice = blockIdx.x % Slices;
  const int part = slice & 3, head0 = (slice >> 2) * Half;  // of the first eight blocks
  const bool far = slice < Outs, chain = warp < Chains;
  const int from = far ? slice * Slice : (slice - Outs) * Slice;  // the first key to score, among the chosen or in the window

  STAMP(0)
  const Window w(a, row);
  {
    Queries queries;
    Own own;
    Scored scored;
    const bool makes = warp < Rows && (far || slice == Slices - 1);
    queries.ask(a, row);
    if (makes) own.ask(a, far ? part : 0);
    if (far) {
      find(a, row, slice, shared, kept);
      __syncthreads();
      scored.ask_far(slice, shared);
    } else {
      if (t < Slice) kept[t] = w.sees(from + t);
      scored.ask_near(a, w, from);
    }
    STAMP(1)
    queries.keep(in<uint4>(shared, far ? QueryAt : NearQueryAt));
    if (makes) own_keys(a, own, w, row, far, shared);
    STAMP(2)
    if (far)
      scored.keep_far(shared);
    else
      scored.keep_near(w, from, shared);
  }
  __syncthreads();
  STAMP(3)
  if (chain) {
    const int r = (lane & 3) + (lane >> 4) * 4, half0 = (warp >> 1) * Half;
    const int key = (warp & 1) * 32 + ((lane >> 2) & 3) * 8 + r;
    const uint4* q = in<uint4>(shared, far ? QueryAt : NearQueryAt) + (warp >> 1) * 512 + r;
    float c[8] = {}, by = Scale;
    if (far)
      far_scores(c, q, in<uint4>(shared, CodeAt), key, in<half2>(shared, ScaleAt)), by = Scale * Times;
    else
      near_scores(c, q, in<uint4>(shared, NearAt), key);
    const int k = (warp & 1) * 32 + frag_col(lane, 0);
    uint32_t* to = a.scores + size_t(row * Heads + half0 + frag_row(lane, 0)) * Keys + (far ? Near : 0) + from + k;
#pragma unroll
    for (int j = 0; j < 2; ++j) {  // four keys further
      const uint16_t sees = *reinterpret_cast<const uint16_t*>(kept + k + j * 4);
#pragma unroll
      for (int h = 0; h < 2; ++h) {  // two heads further
        const int i = j * 4 + h * 2;
        put(to + h * 2 * Keys + j * 4, sees & 0xff ? __fmul_rn(by, c[i]) : -INFINITY, sees >> 8 ? __fmul_rn(by, c[i + 1]) : -INFINITY);
      }
    }
  } else if (far) {
    bring_stage(part, shared);
  }
  STAMP(4)
  if (!far) return;
  __syncthreads();
  {
    Columns columns;
    Scores scores;
    columns.ask(a, w, part);
    scores.wait(a, row, head0);
    STAMP(5)
    columns.keep(w, shared);
    probabilities(a, scores, head0, in<uint4>(shared, ProbAt));
  }
  __syncthreads();
  STAMP(6)
  half* sum = in<half>(shared, SumAt);  // [8 heads][128 columns], eight as (0 4 1 5 2 6 3 7)
  if (chain) {
    float c[8] = {};
    values(in<uint4>(shared, ProbAt), in<uint2>(shared, WindowAt), shared + StageAt, c);
#pragma unroll
    for (int i = 0; i < 8; i += 2)
      *reinterpret_cast<half2*>(sum + frag_row(lane, i) * Out + warp * 32 + frag_col(lane, i)) = __floats2half2_rn(__fmul_rn(c[i], Times), __fmul_rn(c[i + 1], Times));
  } else {
    clear(a, row, head0);
  }
  __syncthreads();
  // A warp a head: a lane's four columns, turned back, and rounded by the greatest of the 128.
  const uint4 v = reinterpret_cast<const uint4*>(sum)[t >> 1];
  const unsigned four = lane & 1 ? 0x7632 : 0x5410;
  half2 x = as_half2(__byte_perm(v.x, v.y, four)), y = as_half2(__byte_perm(v.z, v.w, four));
  if (part == 3 && lane >= 32 - Turn / 4) {
    const float2* angle = reinterpret_cast<const float2*>(a.angles + row * Turn) + lane - (32 - Turn / 4);
    const float2 c = __ldg(angle), z = __ldg(angle + Turn / 4);
    // 0 - s, as the server writes it: at position 0 the sine stays +0.
    x = turned(x, c.x, __fsub_rn(0.f, z.x)), y = turned(y, c.y, __fsub_rn(0.f, z.y));
  }
  reinterpret_cast<uint2*>(a.out + (size_t(row) * Heads + head0) * Dim + warp * Dim + part * Out)[lane] = tripped(x, y);
  STAMP(7)
}
}  // namespace

// How many counters `taken` has; a library without this name is turn6's own, whose scores may hold anything before a launch.
extern "C" int turn6_counters() { return Rows * 2 * Chains; }
// at: q, low, norm, ring, positions, valid, topk, hot, sink, angles, scores, taken, made, out, and in a build with stamps their
// place. Returns the runtime's error.
static int launch(void* const* at, int rows, int ratio, int insert, cudaStream_t stream, [[maybe_unused]] const void* plan) {
  Args a{};
  a.q = static_cast<const half*>(at[0]), a.low = static_cast<const half*>(at[1]), a.norm = static_cast<const float*>(at[2]);
  a.ring = static_cast<half*>(at[3]), a.positions = static_cast<const int64_t*>(at[4]), a.valid = static_cast<const bool*>(at[5]);
  a.topk = static_cast<const int*>(at[6]), a.hot = static_cast<const uint8_t*>(at[7]);
  a.sink = static_cast<const float*>(at[8]), a.angles = static_cast<const float*>(at[9]);
  a.scores = static_cast<uint32_t*>(at[10]), a.taken = static_cast<unsigned*>(at[11]), a.made = static_cast<half*>(at[12]), a.out = static_cast<half*>(at[13]);
  a.rows = rows, a.ratio = ratio, a.insert = insert;
#ifdef STAMPS
  a.stamps = static_cast<uint64_t*>(at[14]);
#endif
  // Above 48 KB a card refuses the launch unless the kernel has asked for it on that device.
  if (const auto rc = cudaFuncSetAttribute(quick6_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SharedBytes)) return rc;
  int blocks = Rows * Slices;
#ifdef LATE6  // six places more: the partial sums (null: no settle waits), scales, bases, and where the coefficients go
  auto f = [&](int i) { return static_cast<float*>(at[14 + i]); };
  a.late = {f(0), f(1), f(2), f(3), f(4), f(5)}, blocks += a.late.sums != nullptr;
#endif
#ifdef AHEAD
  if (plan) a.ahead = *static_cast<const ahead::Plan*>(plan), blocks = Rows * Slices + 1 + a.ahead.blocks;
#endif
  quick6_kernel<<<blocks, Threads, SharedBytes, stream>>>(a);
  return cudaGetLastError();
}
extern "C" int turn6(void* const* at, int rows, int ratio, int insert, cudaStream_t stream) { return launch(at, rows, ratio, insert, stream, nullptr); }
#ifdef AHEAD  // the same launch, and blocks that read what `plan` says for the launch behind it; the plan is copied
extern "C" int turn6_ahead(void* const* at, int rows, int ratio, int insert, cudaStream_t stream, const ahead::Plan* plan) {
  return launch(at, rows, ratio, insert, stream, plan);
}
#endif
