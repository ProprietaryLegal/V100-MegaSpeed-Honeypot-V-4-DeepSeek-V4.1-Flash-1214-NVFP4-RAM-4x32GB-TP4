// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Derived from Rivet Philbot, philbert440/deepseek-v4.1-v100
// ds41-1214-opt 62af69d4247c154f0e2e970c861717e04a28bbd6,
// csrc/sm70_turbomind/ops/exl3_moe_sm70.cu (1Cat #1102 / #1243).
// exl3_one: the five launches of exl3_slim.cu (1 to 6 decode rows) in one, with the same bytes.
//
// 1,600 blocks of one warp stay on the card and take tickets from one counter. A ticket is one warp's work, in this order:
//   the plan; input chunks (128 of 5,120 values of a route, for gate and for up); gate and up strips (32 columns, a quarter
//   of K, up to eight rows of an expert); down strips.
// The warp that brings the last of a chunk's strips adds their parts in the order 0, 1, 2, 3, whatever order they came in,
// and goes on: gate and up become the activation, down becomes a token's sum over its six routes in their order.
//
// It cannot stand still. A ticket's work waits only for work of lower tickets (the plan is 0; a gate strip needs input
// chunks; a down strip needs its expert's gate and up strips and what their last warp does with them). A ticket is taken by
// a warp that runs, and a running warp is never taken off. So of all tickets taken and not done the lowest waits for
// nothing, ends, and the next is the lowest. This holds with any number of blocks on the card, also with one.
//
// Should it stand still all the same, by a fault not found, no wait outlasts Limit: the warp sets `late` and leaves, a warp
// that would begin to wait after that leaves at once, and the last one out clears the counters as always. The result is
// then not one. `late` stays set for the life of the process; the host reads it with exl3_late and must not use the output.
// That copy tells of one card only, so the warp also writes 1 to the host word that exl3_tell named: a page the workers of
// all cards share, which the one that hands out the tokens reads first. The word is there before the launch ends.
//
// Fences. Whoever counts work in has first made its stores seen (count), and whoever
// acts on a count makes sure it does not read older bytes (wait, and the fence after a last count). Nothing written in this
// launch is read with __ldg: the unit's first cache would not see another unit's store.
//
// A layer may hold experts in a second form, native MXFP4, each split over the four cards (exl3_native.cu; VLLM_V41_EXL3_NATIVE).
// exl3_run_native does both forms in the one launch, with the bytes of exl3_run followed by exl3_native_rows and _add. Its
// further tickets: a second plan; native gate and up strips (32 of 1,152 columns, an eighth of K), handed out in turn with
// EXL3's gate and up strips; native down strips (32 of 5,120 columns, all of K) in turn with EXL3's down strips. The one form
// waits for memory, the other for arithmetic, so side by side they take less than one after the other. What was said of
// waiting holds: native gate and up strips wait for the plans alone, native down strips for the activation of their
// expert, which strips of the phase before make.
//
// The counters are zero between launches: the last warp to leave clears them. They lie in the module, not in the scratch,
// which other kernels use in between. Launches of one process follow each other on one stream, as their scratch demands.
// The EXL3 part only consumes Avifenesh 1214 mul1 strip-major banks. The native
// strips are the sums of slim_experts.cu, adapted from dnv2003/v100-skinny (MIT) through vLLM's grouped SM70 MoE.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace {
constexpr int H = 5120, I = 2304, E = 96, TOP = 6, PITCH = H + I;
constexpr int Rows = 6, Slots = Rows * TOP, Tile = 8, Split = 4;
constexpr int Unroll = 4;                          // groups of 16 K positions in a loop body, read ahead during the one before
// One warp a block, so that what lies in shared memory is the same for a whole block and ptxas knows it: it then needs no
// code for lanes that part, in the products' loop above all. 20 blocks a unit leave each lane 96 registers, which four
// groups read ahead need (a round of the loop waits for the memory once: exl3_slim.cu); 20 warps are also what exl3_windows has.
constexpr int Resident = 20, Blocks = 80 * Resident;
constexpr int WideChunks = I / 128, FullChunks = H / 128;         // of gate and up's output, of an input or a token's sum
constexpr int WideStrips = Split * I / 32, DownStrips = Split * H / 32;  // of one tile: of gate, and as many of up; of down
// Native experts, one card's quarter: gate over up in 36 tiles of 32 columns, down in 160.
constexpr int NI = 576, NUp = 2 * NI, NPieces = NI / 32, NEighths = 8;
constexpr int NUpStrips = NEighths * NUp / 32, NDownStrips = H / 32;
static_assert(H % 128 == 0 && I % 128 == 0 && H % (Split * 16 * Unroll) == 0 && I % (Split * 16 * Unroll) == 0);

struct Plan {
  int tiles;             // experts here, one entry for each eight rows of one
  int want[Rows];        // down strips a chunk of a token's sum waits for
  int route[Slots];      // compact row -> route (token * 6 + place)
  int inverse[Slots];    // route -> compact row, -1: another card's
  int expert[Slots];     // of a compact row
  int4 tile[Slots];      // expert, first compact row, rows
};

struct Counters {
  int ticket;
  alignas(128) int gone;
  int planned;
  alignas(128) int input[Slots];         // chunks of a route's input that are ready
  int wide[Slots][WideChunks];           // gate and up strips of a tile's chunk that are in
  int mid[Slots];                        // chunks of a tile's activation that are ready
  int down[Rows][FullChunks];            // down strips of a token's chunk that are in
};
__device__ Counters counters;            // all zero between launches
struct NativeCounters {
  int up[Slots][NPieces];                // gate and up strips of 32 columns of a tile's activation that are in
  int inter[Slots];                      // pieces of a tile's activation that are ready
};
__device__ NativeCounters native_counters;
__device__ int late;                     // 1 for good, once a wait has lasted longer than Limit
__device__ int* told;                    // the host word that says the same, if there is one
constexpr long long Limit = 15000000000;  // ticks of the unit's clock: 10 s at 1,500 MHz

struct Args {
  const uint32_t* trellis;
  const half* scales;
  const int64_t* offsets;
  const int *bits, *local;
  const half* x;
  const int* ids;
  const float* weights;
  half* result;
  Plan* plan;
  half* input;    // [2][slots][H], for gate and for up
  float* wide;    // [2][Split][slots][I]
  float* down;    // [Split][slots][H]
  half* mid;      // [slots][I]
  int slots;
  static constexpr bool Native = false;
};
// A layer's native experts: NativeSet of exl3_native.cu, codes and scales in the fragment order of this card.
struct NativeSet {
  const uint2* codes[2];     // [count][36 tiles][H / 16][32 lanes] gate over up; [count][160][NI / 16][32] down
  const uint8_t* scales[2];  // one for two groups of 16 K
  const float* globals[2];   // [count]
  const int* slot;           // [384]: place in the set, or `count`
  int count;
};
struct Both : Args {
  NativeSet native;
  Plan* others;    // of the native routes
  float* up;       // [NEighths][slots][NUp]
  half* inter;     // [slots][NI]
  half* rows;      // [slots][H], a native route's row
  static constexpr bool Native = true;
};
constexpr int kIndexBytes = 1 << 20;
constexpr int kSlotBytes = 4 * H + 10 * I;
constexpr int kInputAt = 64 << 10;
static_assert(sizeof(Plan) <= kInputAt);
static_assert(kInputAt + 2 * Slots * H * 2 <= kIndexBytes);
constexpr int kOthersAt = 32 << 10;
static_assert(sizeof(Plan) <= kOthersAt && kOthersAt + sizeof(Plan) <= kInputAt);
constexpr int kNativeSlotBytes = NEighths * NUp * 4 + NI * 2 + H * 2;
constexpr int kNativeCapacity = 64;  // holds six rows of both forms
static_assert(Slots * (Split * (2 * I + H) * 4 + I * 2 + kNativeSlotBytes) <= kNativeCapacity * TOP * kSlotBytes);
static_assert(Slots * (Split * (2 * I + H) * 4 + I * 2) <= 24 * TOP * kSlotBytes);  // the smallest capacity holds six rows

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// exllamav3's mul1 codebook (exllamav3_ext/quant/codebook.cuh,
// decode_mul1_product_2): byte sum of state * 0x83DCD12D on top of 0x6400
// (1024.0), then one fp16 fma with 1/147.7 and -10.39.
__device__ __forceinline__ uint32_t mul1_sum(uint32_t state) {
  return __dp4a(state * 0x83DCD12Du, 0x01010101u, 0x6400u);
}

// {sum0 * k + b, sum1 * k + b}, each rounded once: the join of exl3_windows (mul1_2), one byte permute and one fma.
__device__ __forceinline__ uint32_t pair(uint32_t sum0, uint32_t sum1) {
  half2 h = __halves2half2(__ushort_as_half(static_cast<uint16_t>(sum0)), __ushort_as_half(static_cast<uint16_t>(sum1)));
  h = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  uint2 r = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&r.x));
  float2 f1 = __half22float2(*reinterpret_cast<half2*>(&r.y));
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(p) = r;
}

// Store half pairs 0,4,1,5,2,6,3,7 within each 16-value group.
// Each pair of registers is now an MMA A fragment after a vector read.
__device__ __forceinline__ void store_mma(half* p, const float (&v)[4]) {
  half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
  uint2 r;
  r.x = *reinterpret_cast<uint32_t*>(&h0);
  r.y = *reinterpret_cast<uint32_t*>(&h1);
  const int lane = threadIdx.x & 3;
  half* group = p - 4 * lane;
  uint32_t* dest = reinterpret_cast<uint32_t*>(group);
  dest[(lane & 1) * 4 + (lane >> 1)] = r.x;
  dest[(lane & 1) * 4 + (lane >> 1) + 2] = r.y;
}

// Read afresh by each piece of work: were it threadIdx.x, the compiler would work out all that hangs on it once, before the
// loop over tickets, and the products would lack the registers it then keeps.
__device__ __forceinline__ int lane() {
  int l;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(l));
  return l;
}

// Width B, four successive states. Their union is 16+3B <= 31 bits.
// Index in the group of 32 positions, in the publisher's MSB-first order.
// w[0] is the previous word on the 16x16 ring, w[1..B] the group's B words.
template <int B, int U>
__device__ __forceinline__ uint32_t window(const uint32_t (&w)[B + 1],
                                           int high) {
  constexpr int e0 = (8 * U + 4) * B;
  constexpr int e1 = (8 * U + 8) * B;
  constexpr int i = (e0 - 1) / 32, j = (e1 - 1) / 32;
  // Only a window straddling different source words for the two K halves
  // needs a select. Shift the immediate endpoints before that select.
  if constexpr (i != j) {
    const uint32_t first = __funnelshift_lc(w[i + 1], w[i], e0 - 32 * i);
    const uint32_t second = __funnelshift_lc(w[j + 1], w[j], e1 - 32 * j);
    return high ? second : first;
  }
  const unsigned a = high ? w[j] : w[i];
  const unsigned b = high ? w[j + 1] : w[i + 1];
  // The clamped shift preserves an end exactly at bit 32.
  const int shift = high ? e1 - 32 * j : e0 - 32 * i;
  return __funnelshift_lc(b, a, shift);
}

// Four successive states of a lane end at bit (8U + 4 high + k + 1) * B of its group, k = 0..3, counted from the start of
// word 1, most significant bit first. Shifted right by turn(k) bits, and by 4B more in the lanes of the first K half,
// each ends at a byte, at the same byte in every lane. The shifted words serve all four steps of the group.
template <int B>
struct Bits {
  __host__ __device__ static constexpr int turn(int k) { return (8 - (k + 5) * B % 8) % 8; }
  __host__ __device__ static constexpr int end(int k, int u) { return B * u + ((k + 5) * B + turn(k)) / 8; }
};

// The 16 bits in bytes e-2 and e-1 of w, most significant byte first. At 2 and 4 bits no state crosses two words.
template <int e>
__device__ __forceinline__ uint32_t pick(const uint32_t* w) {
  constexpr int i = (e - 2) / 4, b = (e - 2) % 4;
  static_assert(b != 3);
  if constexpr (b == 0) return w[i] >> 16;
  if constexpr (b == 1) return __byte_perm(w[i], 0, 0x4421);
  return w[i] & 0xffffu;
}

// One group of 16 K positions: four MMA steps in K order.
template <int B>
__device__ __forceinline__ void group16(const uint32_t (&w)[B + 1], int high, const uint4& lo, const uint4& hi,
                                        float (&d)[8]) {
  uint32_t b[4][2];
  if constexpr (B == 2 || B == 4) {
    constexpr int Turns = B == 2 ? 4 : 2;  // at 4 bits k and k + 2 share their words
    uint32_t s[Turns][B];
    const int half = high ? 0 : 4 * B;
#pragma unroll
    for (int k = 0; k < Turns; ++k) {
#pragma unroll
      for (int j = 0; j < B; ++j) s[k][j] = __funnelshift_rc(w[j + 1], w[j], half + Bits<B>::turn(k));
    }
#define STEP(U)                                                                                       \
  b[U][0] = pair(mul1_sum(pick<Bits<B>::end(0, U)>(s[0])), mul1_sum(pick<Bits<B>::end(1, U)>(s[1]))); \
  b[U][1] = pair(mul1_sum(pick<Bits<B>::end(2, U)>(s[2 % Turns])), mul1_sum(pick<Bits<B>::end(3, U)>(s[3 % Turns])));
    STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
  } else {
    const uint32_t v[4] = {window<B, 0>(w, high), window<B, 1>(w, high), window<B, 2>(w, high), window<B, 3>(w, high)};
#pragma unroll
    for (int u = 0; u < 4; ++u) {
#pragma unroll
      for (int i = 0; i < 2; ++i)
        b[u][i] = pair(mul1_sum((v[u] >> ((3 - 2 * i) * B)) & 0xffffu), mul1_sum((v[u] >> ((2 - 2 * i) * B)) & 0xffffu));
    }
  }
  const uint32_t a[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int u = 0; u < 4; ++u) mma884(d, a[u], b[u]);
}

// Two neighboring 16-column tiles occupy exactly 16*B words. All three
// projections use this same ring layout. Widths 2 and 4 allow vector loads.
// `code` points at this lane's B words of group 0, `back` words further is the word before them on the tile's ring.
template <int B>
__device__ __forceinline__ void fetch(const uint32_t* code, const uint4* act, int p, int back, uint32_t (&w)[B + 1],
                                      uint4& lo, uint4& hi) {
  const uint32_t* c = code + p * 16 * B;
  // Lanes 0..3 and 16..19 cover eight consecutive groups. The same
  // mapping holds independently for the other K half and N tile. Take
  // the previous word from the lane to our left, wrapping at each tile.
  if constexpr (B == 5) w[0] = __ldg(c + back);
  if constexpr (B == 2) {
    uint2 v = __ldg(reinterpret_cast<const uint2*>(c));
    w[1] = v.x;
    w[2] = v.y;
  } else if constexpr (B == 4) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(c));
    w[1] = v.x;
    w[2] = v.y;
    w[3] = v.z;
    w[4] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < B; ++j) w[j + 1] = __ldg(c + j);
  }
  lo = act[2 * p];  // written in this launch: no __ldg
  hi = act[2 * p + 1];
}

// One warp produces 32 columns for the expert's rows. Each of four
// contiguous K splits retains the original tile and MMA ordering.
template <int B>
__device__ __forceinline__ void product(const uint32_t* __restrict__ trellis, const half* __restrict__ x, int strip,
                                        int split, int span, float (&d)[8]) {
  const int l = lane();
  const int t = (l >> 3) & 1;
  const int high = (l >> 2) & 1;
  const int row = (l >> 4) * 4 + (l & 3);
  const int base = t * 8 * B + row * B;
  const int back = t * 8 * B + (((row + 7) & 7) + 1) * B - 1 - base;
  const int before = (row + 7) & 7;
  const int source = (l & 12) | ((before & 4) << 2) | (before & 3);
  const uint32_t* code = trellis + (strip * 4 + split) * span * 16 * B + base;
  const uint4* act = reinterpret_cast<const uint4*>(x + split * span * 16);
  uint32_t w[Unroll][B + 1];
  uint4 lo[Unroll], hi[Unroll];
#pragma unroll
  for (int p = 0; p < Unroll; ++p) fetch<B>(code, act, p, back, w[p], lo[p], hi[p]);
#pragma unroll 1
  for (int left = span - Unroll; left >= 0; left -= Unroll) {
    code += Unroll * 16 * B;
    act += Unroll * 2;
#pragma unroll
    for (int p = 0; p < Unroll; ++p) {
      if constexpr (B != 5) w[p][0] = __shfl_sync(0xffffffffu, w[p][B], source);
      group16<B>(w[p], high, lo[p], hi[p], d);
      if (left > 0) fetch<B>(code, act, p, back, w[p], lo[p], hi[p]);
    }
  }
}

// Two FP16 products, in the layout of the registers.
__device__ __forceinline__ uint32_t times(uint32_t a, uint32_t b) {
  const half2 h = __hmul2(*reinterpret_cast<const half2*>(&a), *reinterpret_cast<const half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

// An E8M0 scale of a rebased set, times the expert's global one, for both halves of a register. The FP16 exponent field is b - 112.
__device__ __forceinline__ uint32_t factor(uint8_t b, uint32_t global) {
  const uint32_t e = ((b - 112u) << 10) & 0xffffu;
  return times(e | e << 16, global);
}

// 16 K positions: eight FP4 codes a register, each the high byte of a half word, scaled, then four MMA steps in K order.
__device__ __forceinline__ void native16(uint2 code, uint32_t scale, const uint4& lo, const uint4& hi, float (&d)[8]) {
  uint32_t b[8];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t q = i ? code.y : code.x;
    const uint32_t even = ((q << 4) & 0x80808080u) | ((q << 1) & 0x0e0e0e0eu);
    const uint32_t odd = (q & 0x80808080u) | ((q >> 3) & 0x0e0e0e0eu);
    b[4 * i] = times(__byte_perm(even, 0, 0x2404), scale);
    b[4 * i + 1] = times(__byte_perm(odd, 0, 0x2404), scale);
    b[4 * i + 2] = times(__byte_perm(even, 0, 0x3414), scale);
    b[4 * i + 3] = times(__byte_perm(odd, 0, 0x3414), scale);
  }
  const uint32_t a[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
  for (int u = 0; u < 4; ++u) mma884(d, a[u], {b[2 * u], b[2 * u + 1]});
}

// An eighth of K for 32 columns of gate or up. Its weights are asked for four scales (128 K positions) ahead.
__device__ __forceinline__ void native_up(const uint2* code, const uint8_t* scale, const uint4* x, uint32_t global, float (&d)[8]) {
  constexpr int Ahead = 4, Steps = H / NEighths / 32;
  static_assert(Steps % Ahead == 0);
  uint2 q[Ahead][2];
  uint8_t e[Ahead];
#pragma unroll
  for (int p = 0; p < Ahead; ++p) q[p][0] = __ldcg(code + 64 * p), q[p][1] = __ldcg(code + 64 * p + 32), e[p] = __ldcg(scale + 32 * p);
#pragma unroll 1
  for (int left = Steps - Ahead; left >= 0; left -= Ahead) {
    code += 64 * Ahead;
    scale += 32 * Ahead;
#pragma unroll
    for (int p = 0; p < Ahead; ++p) {
      const uint2 q0 = q[p][0], q1 = q[p][1];
      const uint32_t f = factor(e[p], global);
      if (left > 0) q[p][0] = __ldcg(code + 64 * p), q[p][1] = __ldcg(code + 64 * p + 32), e[p] = __ldcg(scale + 32 * p);
      native16(q0, f, x[4 * p], x[4 * p + 1], d);
      native16(q1, f, x[4 * p + 2], x[4 * p + 3], d);
    }
    x += 4 * Ahead;
  }
}

// All of K for 32 columns of down: sums of five groups of 16 positions, added in their order from zero.
__device__ __forceinline__ void native_down(const uint2* code, const uint8_t* scale, const uint4* x, uint32_t global, float (&d)[8]) {
  constexpr int Part = 5, Groups = NI / 16, Parts = Groups / Part;
  static_assert(Groups % Part == 1);
  uint2 q[Part];
  uint8_t e[Part];
#pragma unroll
  for (int p = 0; p < Part; ++p) q[p] = __ldcg(code + 32 * p), e[p] = __ldcg(scale + p / 2 * 32);
#pragma unroll 1
  for (int part = 1; part <= Parts; ++part) {
    float c[8] = {};
#pragma unroll
    for (int p = 0; p < Part; ++p) {
      const uint2 now = q[p];
      const uint32_t f = factor(e[p], global);
      const int g = part * Part + p;
      if (g < Groups) q[p] = __ldcg(code + 32 * g), e[p] = __ldcg(scale + g / 2 * 32);
      native16(now, f, x[2 * (g - Part)], x[2 * (g - Part) + 1], c);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = __fadd_rn(d[i], c[i]);
  }
  float c[8] = {};
  native16(q[0], factor(e[0], global), x[2 * Groups - 2], x[2 * Groups - 1], c);
#pragma unroll
  for (int i = 0; i < 8; ++i) d[i] = __fadd_rn(d[i], c[i]);
}

// All lanes' stores so far are seen by whoever sees the count. Returns the count before.
__device__ __forceinline__ int count(int* p) {
  __shared__ int before;
  __threadfence();
  __syncthreads();
  if (lane() == 0) before = atomicAdd(p, 1);
  __syncthreads();
  return before;
}

// Until every lane's count stands at `full`; what was stored before those counts is seen afterwards. False for the whole
// warp: it has not come within Limit, or a wait before this one failed; the warp then has nothing more to do here.
__device__ __forceinline__ bool wait(const int* p, int full) {
  if (!__all_sync(0xffffffffu, *const_cast<const volatile int*>(p) == full)) {
    if (__any_sync(0xffffffffu, *const_cast<const volatile int*>(&late) != 0)) return false;
    const long long end = clock64() + Limit;
    while (!__all_sync(0xffffffffu, *const_cast<const volatile int*>(p) == full)) {
      if (__any_sync(0xffffffffu, clock64() > end)) {
        if (lane() == 0) {
          atomicExch(&late, 1);
          if (int* word = told) {
            *const_cast<volatile int*>(word) = 1;
            __threadfence_system();
          }
        }
        return false;
      }
    }
  }
  __threadfence();
  return true;
}

// 128-point Walsh-Hadamard (Sylvester order) in registers, lane l holds elements 4l .. 4l + 3, of v[i] * by[i]. Its first
// sums are fused as the serving kernels' machine code has them: v0 * by0 exact, v1 * by1 rounded. With by = 1 they are the
// plain sums of the serving kernels' other transforms, bit for bit. All roundings are explicit.
__device__ __forceinline__ void fwht128(float (&v)[4], const float (&by)[4]) {
  const int l = lane();
  const float p = __fmul_rn(v[1], by[1]), q = __fmul_rn(v[3], by[3]);
  const float a = __fmaf_rn(v[0], by[0], p), b = __fmaf_rn(v[0], by[0], -p);
  const float c = __fmaf_rn(v[2], by[2], q), d = __fmaf_rn(v[2], by[2], -q);
  v[0] = __fadd_rn(a, c);
  v[1] = __fadd_rn(b, d);
  v[2] = __fsub_rn(a, c);
  v[3] = __fsub_rn(b, d);
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = __fadd_rn(o, (l & dl) ? -v[i] : v[i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = __fmul_rn(v[i], 0.08838834764831845f);  // 1 / sqrt(128)
}

// The four K parts of this lane's values, added in the order 0, 1, 2, 3 from zero; `part` is the distance between two.
__device__ __forceinline__ void parts(const float* p, int64_t part, float (&v)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = 0.f;
#pragma unroll
  for (int z = 0; z < Split; ++z) {
    const float4 f = *reinterpret_cast<const float4*>(p + z * part);
    v[0] = __fadd_rn(v[0], f.x);
    v[1] = __fadd_rn(v[1], f.y);
    v[2] = __fadd_rn(v[2], f.z);
    v[3] = __fadd_rn(v[3], f.w);
  }
}

// The first ticket. The routes of this card, grouped by expert, and tiles of at most eight rows. One warp, so 36 routes in
// two turns. The second, where there are native experts: the same for the routes of those.
template <bool Others, class A>
__device__ __forceinline__ void make_plan(const A& a) {
  const int l = lane();
  __shared__ int expert[Slots], place[Slots];
  Plan* made = a.plan;
  if constexpr (Others) made = a.others;
  Plan& plan = *made;
#pragma unroll 1
  for (int s = l; s < Slots; s += 32) {
    int e = -1;
    if (s < a.slots) {
      const int id = a.ids[s];
      if (static_cast<unsigned>(id) >= 384) asm volatile("trap;");
      if constexpr (Others) {
        e = a.native.slot[id];
        if (e >= a.native.count) e = -1;
      } else {
        e = a.local[id];
      }
    }
    expert[s] = e;
  }
  __syncthreads();
#pragma unroll 1
  for (int s = l; s < Slots; s += 32) {
    int same = 0;
#pragma unroll 2
    for (int i = 0; i < Slots; ++i) same += expert[i] == expert[s] && i < s;
    place[s] = expert[s] < 0 ? 1 : same;  // 1: starts no tile
  }
  __syncthreads();
#pragma unroll 1
  for (int s = l; s < a.slots; s += 32) {
    const int e = expert[s];
    int row = 0, tile = 0, tiles = 0, all = 0;
#pragma unroll 2
    for (int i = 0; i < Slots; ++i) {
      const int other = expert[i], start = place[i] % Tile == 0;
      const bool before = other < e || (other == e && i < s);
      row += other >= 0 && before;
      tile += start && before;
      tiles += start;
      all += other == e;
    }
    plan.inverse[s] = e < 0 ? -1 : row;
    if (e >= 0) {
      plan.route[row] = s;
      plan.expert[row] = e;
      if (place[s] % Tile == 0) plan.tile[tile] = make_int4(e, row, min(all - place[s], Tile), 0);
    }
    if (s == 0) plan.tiles = tiles;
    if (s % TOP == 0) {
      int here = 0;
#pragma unroll 1
      for (int i = 0; i < TOP; ++i) here += expert[s + i] >= 0;
      plan.want[s / TOP] = here * (Others ? 4 : Split * 4);
    }
  }
  count(&counters.planned);
}

// 128 values of a route's input, scaled and transformed for gate and for up. A token without an expert here gets its zeros.
template <class A>
__device__ __forceinline__ void input_chunk(const A& a, int r, int chunk) {
  const int l = lane();
  const int o = chunk * 128 + l * 4;
  if (r % TOP == 0) {
    int here = 0;
#pragma unroll 1
    for (int i = 0; i < TOP; ++i) {
      here += a.local[a.ids[r + i]] >= 0;
      if constexpr (A::Native) here += a.native.slot[a.ids[r + i]] < a.native.count;
    }
    if (!here) *reinterpret_cast<uint2*>(a.result + r / TOP * H + o) = make_uint2(0, 0);
  }
  const int e = a.local[a.ids[r]];
  if (e < 0) return;
#pragma unroll 1
  for (int j = 0; j < 2; ++j) {
    float v[4], by[4];
    load4h(a.x + r / TOP * H + o, v);
    load4h(a.scales + (j * E + e) * PITCH + o, by);
    fwht128(v, by);
    store_mma(a.input + (j * a.slots + r) * H + o, v);
  }
  count(&counters.input[r]);
}

// The last of a chunk's 32 gate and up strips is in: the activation of these 128 values for each row of the tile.
__device__ __forceinline__ void activate(const Args& a, int tile, int chunk) {
  const int l = lane();
  const int4 desc = a.plan->tile[tile];
  const int o = chunk * 128 + l * 4;
  const half* scale = a.scales + desc.x * PITCH;
#pragma unroll 1
  for (int s = desc.y; s < desc.y + desc.z; ++s) {
    float gate[4], v[4], by[4];
#pragma unroll 1
    for (int turn = 0; turn < 3; ++turn) {  // gate, up, activation: the transform is in the program once
      if (turn < 2) {
        parts(a.wide + (turn * Split * a.slots + s) * I + o, a.slots * I, v);
#pragma unroll
        for (int i = 0; i < 4; ++i) by[i] = 1.f;
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // clamped SwiGLU of DeepSeek-V4.1: gate <= 10, |up| <= 10
          const float g = fminf(gate[i], 10.f), u = fminf(fmaxf(v[i], -10.f), 10.f);
          v[i] = __fmul_rn(g / __fadd_rn(1.f, __expf(-g)), u);
        }
        load4h(scale + 2 * E * PITCH + o, by);
      }
      fwht128(v, by);
      if (turn == 2) break;
      load4h(scale + turn * E * PITCH + H + o, by);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = __fmul_rn(v[i], by[i]);
        if (turn == 0) gate[i] = v[i];
      }
    }
    store_mma(a.mid + s * I + o, v);
  }
  count(&counters.mid[tile]);
}

// The last of the 16 strips of 32 gate and 32 up columns is in: each column's eighths added in their order from zero and
// rounded to FP16, then the activation, for each row of the tile. Roundings and clamps are those of v41tiles's act.cu.
__device__ __forceinline__ void native_activate(const Both& a, int tile, int piece) {
  const int l = lane();
  const int4 desc = a.others->tile[tile];
#pragma unroll 1
  for (int s = desc.y; s < desc.y + desc.z; ++s) {
    float v[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const float* p = a.up + s * NUp + (m * NPieces + piece) * 32 + l;
      float sum = 0.f;
#pragma unroll
      for (int z = 0; z < NEighths; ++z) sum = __fadd_rn(sum, p[z * a.slots * NUp]);
      v[m] = __half2float(__float2half_rn(sum));
    }
    float g = v[0], u = v[1];
    g = g > 10.f ? 10.f : g;
    u = u > 10.f ? 10.f : u;
    u = u < -10.f ? -10.f : u;
    a.inter[s * NI + piece * 32 + l] = __float2half_rn(__fmul_rn(__fdiv_rn(g, __fadd_rn(1.f, expf(-g))), u));
  }
  count(&native_counters.inter[tile]);
}

// The last down strip of these 128 values of a token is in: its routes on this card, in their order. A layer with native
// experts: that sum, rounded, added to the sum of the native routes, in their order, and rounded once more.
template <class A>
__device__ __forceinline__ void token_sum(const A& a, int token, int chunk) {
  const int l = lane();
  const int o = chunk * 128 + l * 4;
  float sum[4] = {};
#pragma unroll 1
  for (int s = token * TOP; s < token * TOP + TOP; ++s) {
    const int r = a.plan->inverse[s];
    if (r < 0) continue;
    float v[4], by[4] = {1.f, 1.f, 1.f, 1.f};
    parts(a.down + r * H + o, a.slots * H, v);
    fwht128(v, by);
    load4h(a.scales + (2 * E + a.plan->expert[r]) * PITCH + I + o, by);
    const float p = a.weights[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = __fmaf_rn(__fmul_rn(p, v[i]), by[i], sum[i]);
  }
  if constexpr (A::Native) {
    float all[4] = {};
#pragma unroll 1
    for (int s = token * TOP; s < token * TOP + TOP; ++s) {
      const int r = a.others->inverse[s];
      if (r < 0) continue;
      float v[4];
      load4h(a.rows + r * H + o, v);
      const float p = a.weights[s];
#pragma unroll
      for (int i = 0; i < 4; ++i) all[i] = __fmaf_rn(p, v[i], all[i]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sum[i] = __fadd_rn(all[i], __half2float(__float2half_rn(sum[i])));
  }
  store4h(a.result + token * H + o, sum);
}

struct Item { int tile, matrix, column, split; };  // matrix 0 gate, 1 up, 2 down; native: 3 gate and up, 4 down

// `ours` of `all` tickets are native, spread evenly. True: ticket t is one, and t becomes its place among them; else among the rest.
__device__ __forceinline__ bool in_turn(unsigned& t, unsigned ours, unsigned all) {
  const unsigned before = t * ours / all;
  const bool one = (t + 1) * ours / all > before;
  t = one ? before : t - before;
  return one;
}

// Of a ticket that is counted from the first gate strip.
template <class A>
__device__ __forceinline__ Item item(const A& a, unsigned t) {
  const unsigned wide = a.plan->tiles * 2u * WideStrips;
  if constexpr (A::Native) {
    const unsigned tiles = a.others->tiles, up = tiles * NUpStrips, down = tiles * NDownStrips;
    static_assert(1ull * Slots * (2 * WideStrips + NUpStrips) * Slots * NUpStrips < 1ull << 32);
    const bool later = t >= wide + up;
    if (later) t -= wide + up;
    if (in_turn(t, later ? down : up, later ? down + a.plan->tiles * DownStrips : up + wide)) {
      const unsigned strips = later ? NDownStrips : NUpStrips, at = t % strips, columns = later ? NDownStrips : NUp / 32;
      return {static_cast<int>(t / strips), later ? 4 : 3, static_cast<int>(at % columns), static_cast<int>(at / columns)};
    }
    if (later) t += wide;
  }
  if (t < wide) {
    const unsigned at = t % WideStrips, m = t / WideStrips;
    return {static_cast<int>(m / 2), static_cast<int>(m % 2), static_cast<int>(at % (I / 32)), static_cast<int>(at / (I / 32))};
  }
  t -= wide;
  const unsigned at = t % DownStrips;
  return {static_cast<int>(t / DownStrips), 2, static_cast<int>(at % (H / 32)), static_cast<int>(at / (H / 32))};
}

// The product of a native strip. False: what it needs did not come.
__device__ __forceinline__ bool native_strip(const Both& a, const Item& it, float (&d)[8]) {
  const int l = lane();
  const int4 desc = a.others->tile[it.tile];
  const int r = desc.y + min(desc.z - 1, (l >> 4) * 4 + (l & 3));
  const int down = it.matrix == 4;
  const half2 g = __float2half2_rn(a.native.globals[down][desc.x] * 16384.f);
  const uint32_t global = *reinterpret_cast<const uint32_t*>(&g);
  if (!down) {
    const int at = (desc.x * (NUp / 32) + it.column) * (H / 32) + it.split * (H / 32 / NEighths);
    native_up(a.native.codes[0] + at * 64 + l, a.native.scales[0] + at * 32 + l,
              reinterpret_cast<const uint4*>(a.x + a.others->route[r] / TOP * H) + it.split * (H / 8 / NEighths), global, d);
    return true;
  }
  if (!wait(&native_counters.inter[it.tile], NPieces)) return false;
  const int at = (desc.x * (H / 32) + it.column) * (NI / 32);
  native_down(a.native.codes[1] + at * 64 + l, a.native.scales[1] + at * 32 + l, reinterpret_cast<const uint4*>(a.inter + r * NI), global, d);
  return true;
}

// One strip: 32 columns, a quarter of K. False: what it needs did not come.
template <class A>
__device__ __forceinline__ bool strip(const A& a, const int* ticket) {
  float d[8] = {};
  bool others = false;
  if constexpr (A::Native) {
    const Item it = item(a, *ticket);
    others = it.matrix > 2;
    if (others && !native_strip(a, it, d)) return false;
  }
  if (!others) {
    const int l = lane();
    const Item it = item(a, *ticket);
    const bool down = it.matrix == 2;
    const int4 desc = a.plan->tile[it.tile];
    // Unused rows read the last one's input again and never store a sum.
    const int r = desc.y + min(desc.z - 1, (l >> 4) * 4 + (l & 3)), route = a.plan->route[r];
    if (!wait(down ? &counters.mid[it.tile] : &counters.input[route], down ? WideChunks : FullChunks)) return false;
    const uint32_t* trellis = a.trellis + a.offsets[it.matrix * E + desc.x];
    const half* x = down ? a.mid + r * I : a.input + (it.matrix * a.slots + route) * H;
    const int span = down ? I / 64 : H / 64;
    switch (a.bits[(down ? E : 0) + desc.x]) {
      case 2: product<2>(trellis, x, it.column, it.split, span, d); break;
      case 3: product<3>(trellis, x, it.column, it.split, span, d); break;
      case 4: product<4>(trellis, x, it.column, it.split, span, d); break;
      case 5: product<5>(trellis, x, it.column, it.split, span, d); break;
      default: asm volatile("trap;");
    }
  }
  // Read again, not kept: the products need every register.
  const int l = lane();
  const Item it = item(a, *const_cast<const volatile int*>(ticket));
  const Plan* plan = a.plan;
  if constexpr (A::Native) {
    if (it.matrix > 2) plan = a.others;
  }
  const bool down = it.matrix == 2 || (A::Native && it.matrix == 4);
  const int4 desc = plan->tile[it.tile];
  const int chunk = it.column / 4;
  int n = down ? H : I;
  float* first = down ? a.down : a.wide + it.matrix * Split * a.slots * I;
  if constexpr (A::Native) {
    if (it.matrix == 3) n = NUp, first = a.up;
  }
  const int at = it.column * 32 + ((l >> 2) & 3) * 8 + (l & 2);
  float* y = first + (it.split * a.slots + desc.y) * n + at;
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const int r = (l & 1) + (i & 2) + (l >> 4) * 4;
    if (r >= desc.z) continue;
    if constexpr (A::Native) {
      if (it.matrix == 4) {
        *reinterpret_cast<half2*>(a.rows + (desc.y + r) * H + at + (i & 4)) = __floats2half2_rn(d[i], d[i + 1]);
        continue;
      }
    }
    *reinterpret_cast<float2*>(y + r * n + (i & 4)) = make_float2(d[i], d[i + 1]);
  }
  if constexpr (A::Native) {
    if (it.matrix == 3) {
      const int piece = it.column % NPieces;
      if (count(&native_counters.up[it.tile][piece]) == 2 * NEighths - 1) {
        __threadfence();
        native_activate(a, it.tile, piece);
      }
      return true;
    }
  }
  if (!down) {
    if (count(&counters.wide[it.tile][chunk]) == 2 * Split * 4 - 1) {
      __threadfence();
      activate(a, it.tile, chunk);
    }
    return true;
  }
  __shared__ int before[Tile];  // as count, for all rows behind one fence
  __threadfence();
  __syncthreads();
  if (l < desc.z) before[l] = atomicAdd(&counters.down[plan->route[desc.y + l] / TOP][chunk], 1);
  __syncthreads();
#pragma unroll 1
  for (int r = 0; r < desc.z; ++r) {
    const int token = plan->route[desc.y + r] / TOP;
    int want = a.plan->want[token];
    if constexpr (A::Native) want += a.others->want[token];
    if (before[r] == want - 1) {
      __threadfence();
      token_sum(a, token, chunk);
    }
  }
  return true;
}

__device__ __forceinline__ void clear(void* p, size_t bytes) {
  int* words = static_cast<int*>(p);
#pragma unroll 1
  for (int i = lane(); i < static_cast<int>(bytes / sizeof(int)); i += 32) words[i] = 0;
}

template <class A>
__global__ void __launch_bounds__(32, Resident) one(const A a) {
  constexpr int Plans = A::Native ? 2 : 1;
  __shared__ int ticket;
  bool planned = false;
  for (;;) {
    __syncthreads();
    if (lane() == 0) ticket = atomicAdd(&counters.ticket, 1) - Plans - a.slots * FullChunks;  // from the first gate strip
    __syncthreads();
    const int t = ticket;
    if (t < 0) {
      const int c = t + a.slots * FullChunks;
      if constexpr (A::Native) {
        if (c < -1) {
          make_plan<true>(a);
          continue;
        }
      }
      if (c < 0) make_plan<false>(a);
      else input_chunk(a, c / FullChunks, c % FullChunks);
      continue;
    }
    if (!planned && !wait(&counters.planned, Plans)) break;
    planned = true;
    int all = a.plan->tiles * (2 * WideStrips + DownStrips);
    if constexpr (A::Native) all += a.others->tiles * (NUpStrips + NDownStrips);
    if (t >= all) break;
    if (!strip(a, &ticket)) break;
  }
  // Nobody touches a counter after this one; the last warp out leaves them all at zero for the next launch.
  if (count(&counters.gone) == static_cast<int>(gridDim.x) - 1) {
    if constexpr (A::Native) clear(&native_counters, sizeof(NativeCounters));
    clear(&counters, sizeof(Counters));
  }
}
}  // namespace

extern "C" size_t exl3_scratch(int capacity) {
  if (capacity < 24 || capacity > 1024) return 0;
  return kIndexBytes + capacity * TOP * kSlotBytes;
}

namespace {
Args arguments(const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* local, const half* x, const int* ids,
               const float* weights, half* out, uint8_t* scratch, int slots) {
  Args a{tr, scales, off, bits, local, x, ids, weights, out};
  a.plan = reinterpret_cast<Plan*>(scratch);
  a.input = reinterpret_cast<half*>(scratch + kInputAt);
  a.wide = reinterpret_cast<float*>(scratch + kIndexBytes);
  a.down = a.wide + 2 * Split * slots * I;
  a.mid = reinterpret_cast<half*>(a.down + Split * slots * H);
  a.slots = slots;
  return a;
}
}  // namespace

extern "C" int exl3_run(cudaStream_t stream, const uint32_t* tr,
                        const half* scales, const int64_t* off, const int* bits,
                        const int* local, const half* x, const int* ids,
                        const float* weights, half* out, uint8_t* scratch,
                        int capacity, int tokens) {
  if (!exl3_scratch(capacity) || tokens < 1 || tokens > Rows)
    return cudaErrorInvalidValue;
  const Args a = arguments(tr, scales, off, bits, local, x, ids, weights, out, scratch, tokens * TOP);
  one<Args><<<Blocks, 32, 0, stream>>>(a);
  return cudaGetLastError();
}

// A layer with native experts `set` beside those of the EXL3 bank, or with nothing but native ones (every place of `local` -1).
extern "C" int exl3_run_native(cudaStream_t stream, const uint32_t* tr, const half* scales, const int64_t* off, const int* bits, const int* local,
                               const half* x, const int* ids, const float* weights, half* out, uint8_t* scratch, int capacity, int tokens,
                               const NativeSet* set) {
  if (!exl3_scratch(capacity) || capacity < kNativeCapacity || tokens < 1 || tokens > Rows || set->count < 1 || set->count > 384)
    return cudaErrorInvalidValue;
  const int slots = tokens * TOP;
  Both a{arguments(tr, scales, off, bits, local, x, ids, weights, out, scratch, slots)};
  a.native = *set;
  a.others = reinterpret_cast<Plan*>(scratch + kOthersAt);
  a.up = reinterpret_cast<float*>(a.mid + slots * I);
  a.inter = reinterpret_cast<half*>(a.up + NEighths * slots * NUp);
  a.rows = a.inter + slots * NI;
  one<Both><<<Blocks, 32, 0, stream>>>(a);
  return cudaGetLastError();
}

// *word: 1 if a launch of this process gave up waiting. Only after the stream of the launches has been waited for.
extern "C" int exl3_late(int* word) { return cudaMemcpyFromSymbol(word, late, sizeof(int)); }

// Where a launch that gives up writes 1: a host word as the card sees it (cudaHostGetDevicePointer), or none. Before the first launch.
extern "C" int exl3_tell(int* word) { return cudaMemcpyToSymbol(told, &word, sizeof(word)); }
