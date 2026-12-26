// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// v41ram_prompt.so: the routed experts of a prompt chunk or a turn that have a place in the pool (pool.h), for 1 to 4,096 rows at a time.
// Routes whose expert has none are left out; so a chunk can go in several passes, with other experts in the pool each time, part added to part.
//
//   plan    one block: the routes by expert, the tiles they make (up to 32 or 40 rows of one expert), each tile's place in the pool. Only this
//           launch reads the table: a place may be filled anew as soon as the pass that uses it has ended, not before.
//   strips  gate and up with the activation; then down; in the shape that the plan has chosen, the other one's launches find nothing. A fixed number of blocks takes the tiles from a list, the largest first.
//   gather  a token's routes in their order in FP32, rounded once: into FP16 or FP32, alone or added to what is there. Of a pass that adds in FP32,
//           tokens without a route are left as they are: +0 would be added, and what is there is never -0, for it began with +0.
//
// The multiplies are those of sm70_turbomind/ops/exl3_native_prompt.cu: the same products, partial sums, order and roundings, byte for byte those
// of exl3_native_rows, in its two shapes, for what is not a product of the tensor core is added to its time:
//  - a turn: tiles of up to 32 rows, 16 warps a unit with a strip of 32 columns each, so that few and short tiles find many hands;
//  - a chunk: up to 40 rows, eight warps a unit with two strips each (gate and up of the same columns), which bring the inputs once for both.
// New is where the weights are, an expert's place in the pool, and that twenty scales are one word (scale_word.h): a block brings the words of its
// columns into shared memory first, for a chunk's sums leave no register free. Addresses are 32-bit numbers in units of 8 bytes up to 7,570 places, 34 GB, more than a card has (the launch
// refuses more).
// Weights: fp4.cuh (from dnv2003/v100-skinny, MIT, see LICENSE.v100-skinny), in the card's fragment order.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fp4.cuh"
#include "mailbox.h"
#include "pool.h"

namespace {
using namespace v41ram;
constexpr int E = kExperts, H = kHidden, INTER = kInter, TOP = kTop, MaxRows = 4096, MaxRoutes = MaxRows * TOP;
constexpr int ChunkFrom = 7200;  // routes of a pass from which on its tiles are the chunk's: at 5,400 both shapes are alike, at 8,400 it is 2 to 4 % faster
constexpr int Units = 80, OnUnit = 4;  // blocks on a unit
template <bool Chunk>
struct Shape {
  static constexpr int Tall = Chunk ? 40 : 32, Strips = Chunk ? 2 : 1, Warps = 4 / Strips, Threads = 32 * Warps;  // rows of a tile, strips a warp
};
constexpr int MaxTiles = E + MaxRoutes / Shape<false>::Tall;

struct Pool {
  const char* base;       // [places][kRecord]
  const int* table;       // [layers][385]
  const float2* factors;  // [layers][384]: gate and up, down
  int places;
};
struct Tile {
  int expert, first, rows, place;
};
// `next`: items handed out, of each shape's first multiply and second. The plan writes all of it.
struct Work {
  int tiles[2], next[2][2], routes;  // tiles: of a turn's shape, of a chunk's, one of them 0; routes: that have a place
  Tile tile[MaxTiles];
};
// What a block works on, in its shared memory: a tile's strip of columns; part below 0: nothing is left.
struct Item {
  int first, rows, part;
  uint32_t global;        // the expert's own factor, twice in FP16
  uint32_t codes, words;  // where the multiply's codes and scales begin at the expert's place, from the pool's start in units of 8 bytes
};

// The routes whose expert has a place, expert by expert, and the tiles they make: one block of 1,024 threads. order[n]: the route that lies n-th;
// where[route]: its n, or -1. In which order the experts come is left to chance: the sums do not know it.
__global__ void __launch_bounds__(1024) plan(const int* __restrict__ ids, const int* __restrict__ table, int places, int routes, int capacity, Work* work, int* __restrict__ order, int* __restrict__ where) {
  constexpr int Mine = MaxRoutes / 1024;
  constexpr int Heights = 6;  // of a tile, in groups of eight rows, and 0
  __shared__ int size[E], cursor[E], place[E], tiles[Heights], next[Heights + 1];  // next: of every height, and of the routes
  const int t = threadIdx.x;
  int key[Mine];
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    const int s = u * 1024 + t;
    key[u] = s < routes ? ids[s] : -1;
  }
  if (t < E) size[t] = 0, place[t] = table[t];
  if (t <= Heights) next[t] = 0;
  if (t < Heights) tiles[t] = 0;
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Mine; ++u) {
    if (key[u] >= E) asm volatile("trap;");
    const int s = u * 1024 + t;
    if (key[u] >= 0 && static_cast<uint32_t>(place[key[u]]) >= static_cast<uint32_t>(places)) key[u] = -1;
    if (s < routes && key[u] < 0) where[s] = -1;
    if (key[u] >= 0) atomicAdd(&size[key[u]], 1);
  }
  __syncthreads();
  if (t < E) atomicAdd(&next[Heights], size[t]);
  __syncthreads();
  // Tiles by their number of groups of eight rows, most first, so that at any time nearly all blocks run the program of one height (in the experts'
  // own order a chunk took up to 44 % longer, MEASURED); whole ones are cut from the front of an expert's routes.
  const int all = *const_cast<volatile int*>(&next[Heights]);
  const bool chunk = all >= ChunkFrom;
  const int tall = chunk ? Shape<true>::Tall : Shape<false>::Tall;
  const int n = t < E ? size[t] : 0, whole = n / tall, rest = n - whole * tall, height = (rest + 7) / 8;  // of the last tile, which may be none
  if (n) {
    atomicAdd(&tiles[tall / 8], whole);
    if (rest) atomicAdd(&tiles[height], 1);
  }
  __syncthreads();
  if (!t) next[Heights] = 0;
  __syncthreads();
  if (n) {
    const int start = atomicAdd(&next[Heights], n), at = place[t];
    cursor[t] = start;
    if (start + n > capacity) asm volatile("trap;");  // the caller's buffers hold fewer routes
    const int first = atomicAdd(&next[tall / 8], whole);
    for (int i = 0; i < whole; ++i) work->tile[first + i] = {t, start + i * tall, tall, at};
    if (rest) {
      int before = 0;
      for (int h = height + 1; h < Heights; ++h) before += tiles[h];
      work->tile[before + atomicAdd(&next[height], 1)] = {t, start + whole * tall, rest, at};
    }
  }
  if (!t) {
    int sum = 0;
    for (int h = 1; h < Heights; ++h) sum += tiles[h];
    work->tiles[chunk] = sum, work->tiles[!chunk] = 0, work->routes = all;
    for (int i = 0; i < 4; ++i) work->next[i / 2][i % 2] = 0;
  }
  __syncthreads();
#pragma unroll
  for (int u = 0; u < Mine; ++u)
    if (key[u] >= 0) {
      const int at = atomicAdd(&cursor[key[u]], 1), route = u * 1024 + t;
      order[at] = route, where[route] = at;
    }
}

__device__ __forceinline__ void mma(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
      : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// Eight positions of K: four pairs of weights, times their scale.
__device__ __forceinline__ void weights_of(uint32_t code, uint32_t scale, uint32_t (&w)[4]) {
  byte_fp4(code, w);
#pragma unroll
  for (int i = 0; i < 4; ++i) asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(w[i]) : "r"(w[i]), "r"(scale));
}

// How a multiply's partial sums and strips lie. Columns come in strips of 32; where a warp makes two of them, the other one lies `Other` strips
// further: gate and up of the same columns, or two neighbours of the second multiply. A partial sum has `Partial` groups of 16 positions of K.
// InLine: the inputs of a tile's rows lie one behind the other.
template <class M> struct Way;
template <> struct Way<Up> {
  static constexpr int Partial = 40, Other = INTER / 32;  // gate's strips, then up's
  static constexpr bool InLine = false;
};
template <> struct Way<Down> {
  static constexpr int Partial = 5, Other = 1;
  static constexpr bool InLine = true;
};

// How a tile of 8 G rows is worked on: `Groups` groups of K a round, whose inputs the threads of the block bring together, `Per` pieces
// each. Few rows are soon done: such a tile takes more of K at once, so that its weights are asked for early enough.
template <class S, class M, int G>
struct Round {
  static constexpr int Groups = G == 1 && M::Groups % 8 == 0 ? 8 : G <= 4 ? 4 : 2, Slices = 2 * Groups, Next = S::Threads / Slices;  // Next: rows to a thread's next piece
  static constexpr int Per = (8 * G + Next - 1) / Next, Row = Slices + 1, Stage = Per * Next * Row;  // in shared memory: a row with one pad, a round
};
constexpr int most(int a, int b) { return a > b ? a : b; }
template <class S, class M, int G>
constexpr int stage() {
  if constexpr (G == 0) return 0;
  else return most(Round<S, M, G>::Stage, stage<S, M, G - 1>());
}
template <class S, class M>
using Shared = uint4[2 * stage<S, M, S::Tall / 8>()];  // the inputs of two rounds
template <class S, class M>
using Scales = uint2[M::Words][S::Strips][S::Threads];  // every lane's words for the whole of K

// The sums of one warp's strips and 8 G rows. `code`, `word`: this lane's first ones of the first strip. `rows`, `row_of`: how many rows there
// are, and which row of x each is.
template <class S, class M, int G, class RowOf>
__device__ __forceinline__ void multiply(const uint2* __restrict__ code, const uint2* __restrict__ word, const volatile uint32_t& global, const uint4* __restrict__ x, int rows, RowOf row_of, Shared<S, M>& shared,
                                         volatile Scales<S, M>& scales, float (&sum)[S::Strips][G][8]) {
  using R = Round<S, M, G>;
  using W = Way<M>;
  constexpr int Groups = R::Groups, Per = R::Per, Rounds = M::Groups / Groups, Pointers = W::InLine ? 1 : Per, Strips = S::Strips;
  constexpr int Code = W::Other * M::Groups * 32, Word = W::Other * M::Words * 32;  // from a strip to the warp's other one
  static_assert(M::Groups % Groups == 0 && Groups % 2 == 0 && 2 * kStretch % Groups == 0);
  const int t = threadIdx.x, l = t & 31;
  uint2 q[Strips][Groups], own[M::Words][Strips];
  uint4 in[Per];
  const uint4* from[Pointers];
  bool mine[Per];  // no: a row this tile does not have
#pragma unroll
  for (int i = 0; i < Per; ++i) {
    const int row = t / R::Slices + i * R::Next;
    mine[i] = row < rows;
    if (i < Pointers) from[i] = x + (mine[i] ? row_of(row) * (M::K / 8) + t % R::Slices : 0);
    in[i] = make_uint4(0, 0, 0, 0);
  }
  // What a round needs is asked for one round before it.
  auto load = [&] {
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (mine[i]) in[i] = __ldg(from[W::InLine ? 0 : i] + (W::InLine ? i * R::Next * (M::K / 8) : 0));
  };
#pragma unroll
  for (int k = 0; k < Strips; ++k) {
#pragma unroll
    for (int j = 0; j < Groups; ++j) q[k][j] = __ldg(code + k * Code + j * 32);
#pragma unroll
    for (int i = 0; i < M::Words; ++i) own[i][k] = __ldg(word + k * Word + i * 32);
  }
  load();
#pragma unroll
  for (int i = 0; i < M::Words; ++i)
#pragma unroll
    for (int k = 0; k < Strips; ++k) scales[i][k][t].x = own[i][k].x, scales[i][k][t].y = own[i][k].y;  // read by this thread alone
  float c[Strips][G][8] = {};
#pragma unroll
  for (int k = 0; k < Strips; ++k)
#pragma unroll
    for (int m = 0; m < G; ++m)
#pragma unroll
      for (int i = 0; i < 8; ++i) sum[k][m][i] = 0.f;
  auto close = [&] {
#pragma unroll
    for (int k = 0; k < Strips; ++k)
#pragma unroll
      for (int m = 0; m < G; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) sum[k][m][i] += c[k][m][i], c[k][m][i] = 0.f;
  };
#pragma unroll 1
  for (int left = Rounds - 1; left >= 0; --left) {
    uint4* stage = shared + (left & 1) * R::Stage;
#pragma unroll
    for (int i = 0; i < Per; ++i)
      if (mine[i]) stage[t / R::Slices * R::Row + t % R::Slices + i * (R::Next * R::Row)] = in[i];
    __syncthreads();
    uint32_t s[Strips][Groups / 2];
    const int at = (Rounds - 1 - left) * (Groups / 2);  // the round's first scale
#pragma unroll
    for (int k = 0; k < Strips; ++k) {
      const volatile uint2& kept = scales[M::Words == 1 ? 0 : at / kStretch][k][t];
      const uint64_t twenty = static_cast<uint64_t>(kept.y) << 32 | kept.x;
#pragma unroll
      for (int j = 0; j < Groups / 2; ++j) {
        const uint32_t one = scale_twice(twenty, (M::Words == 1 ? at : at % kStretch) + j);
        asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(s[k][j]) : "r"(one), "r"(global));
      }
    }
    if (left) {
      code += Groups * 32;
#pragma unroll
      for (int i = 0; i < Pointers; ++i) from[i] += R::Slices;
      load();
    }
#pragma unroll
    for (int j = 0; j < Groups; ++j) {
      uint2 v[Strips];
#pragma unroll
      for (int k = 0; k < Strips; ++k) v[k] = q[k][j];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t w[Strips][4];
#pragma unroll
        for (int k = 0; k < Strips; ++k) {
          weights_of(h ? v[k].y : v[k].x, s[k][j / 2], w[k]);
          if (h && left) q[k][j] = __ldg(code + k * Code + j * 32);
        }
        const uint4* place = stage + ((l & 3) + (l >> 4) * 4) * R::Row + 2 * j + h;
#pragma unroll
        for (int m = 0; m < G; m += Strips) {  // with two strips two times eight rows at once: a product waits for the one before it in its sum
          uint4 a[Strips];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
            if (m + u < G) a[u] = place[8 * (m + u) * R::Row];
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G) mma(c[k][m + u < G ? m + u : 0], a[u].x, a[u].y, w[k][0], w[k][1]);
#pragma unroll
          for (int u = 0; u < Strips; ++u)
#pragma unroll
            for (int k = 0; k < Strips; ++k)
              if (m + u < G) mma(c[k][m + u < G ? m + u : 0], a[u].z, a[u].w, w[k][2], w[k][3]);
        }
      }
      // A partial sum ends after 40 groups (whole rounds) or five, and with the last group.
      if ((W::Partial % Groups || j == Groups - 1) && ((Rounds - 1 - left) * Groups + j) % W::Partial == W::Partial - 1) close();
    }
  }
  if constexpr (M::Groups % W::Partial != 0) close();  // the last one, shorter
}

// A lane holds rows 8 m + (l & 1) + {0, 2} + (l >> 4) * 4 and, of eight columns, pairs 0 and 2 or 1 and 3. After the exchange with
// lane l ^ 2 it holds four columns in a row, (l & 14) / 2 the number of the four.
__device__ __forceinline__ uint2 four(uint32_t left, uint32_t right) {
  const int l = threadIdx.x & 31;
  const uint32_t peer = __shfl_xor_sync(0xffffffffu, (l & 2) ? left : right, 2);
  return (l & 2) ? make_uint2(peer, right) : make_uint2(left, peer);
}

// act.cu's activation: clamp, libdevice's expf, one rounding each.
__device__ __forceinline__ uint32_t swiglu(uint32_t gate, uint32_t up) {
  auto apply = [](float a, float b) {
    a = a > 10.f ? 10.f : a;
    b = b > 10.f ? 10.f : b;
    b = b < -10.f ? -10.f : b;
    return __fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), b);
  };
  const float2 a = __half22float2(*reinterpret_cast<half2*>(&gate)), b = __half22float2(*reinterpret_cast<half2*>(&up));
  return as_uint(__floats2half2_rn(apply(a.x, b.x), apply(a.y, b.y)));
}

// Two strips of a route's activations.
template <class S, int G>
__device__ __forceinline__ void up_tile(const uint2* pool, const uint4* x, const int* order, half* inter, const volatile Item& tile, Shared<S, Up>& shared, volatile Scales<S, Up>& scales) {
  constexpr int Lanes = 64;
  const int t = threadIdx.x, l = t & 31;
  const bool up = t >= Lanes;  // a warp with one strip makes gate or up
  auto column = [&] { return tile.part * 2 + t % Lanes / 32; };  // of 18; read again after the loop, which needs the register
  const uint32_t strip = column() + (up ? Way<Up>::Other : 0);
  float sum[S::Strips][G][8];
  multiply<S, Up, G>(pool + (tile.codes + strip * (Up::Groups * 32) + l), pool + (tile.words + strip * (Up::Words * 32) + l), tile.global, x, tile.rows,
                     [&](int row) { return order[tile.first + row] / TOP; }, shared, scales, sum);
  uint32_t v[S::Strips][G][4];
#pragma unroll
  for (int k = 0; k < S::Strips; ++k)
#pragma unroll
    for (int m = 0; m < G; ++m)
#pragma unroll
      for (int i = 0; i < 4; ++i) v[k][m][i] = as_uint(__floats2half2_rn(sum[k][m][2 * i], sum[k][m][2 * i + 1]));
  uint4* hand = shared + t % Lanes;
  if constexpr (S::Strips == 1) {  // the up warps hand their values to the gate warp of the same columns, lane by lane
    static_assert(Lanes * G * sizeof(uint4) <= sizeof(shared));
    __syncthreads();
    if (up)
#pragma unroll
      for (int m = 0; m < G; ++m) hand[m * Lanes] = make_uint4(v[0][m][0], v[0][m][1], v[0][m][2], v[0][m][3]);
    __syncthreads();
    if (up) return;
  }
#pragma unroll 1
  for (int m = 0; m < G; ++m) {  // in the program once: the next eight rows' values move to the front
    uint4 u;
    if constexpr (S::Strips == 1) u = hand[m * Lanes];
    else u = make_uint4(v[1][0][0], v[1][0][1], v[1][0][2], v[1][0][3]);
    const uint32_t a[4] = {swiglu(v[0][0][0], u.x), swiglu(v[0][0][1], u.y), swiglu(v[0][0][2], u.z), swiglu(v[0][0][3], u.w)};
#pragma unroll
    for (int k = 0; k < S::Strips; ++k)
#pragma unroll
      for (int n = 0; n + 1 < G; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) v[k][n][i] = v[k][n + 1][i];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      const uint2 out = four(a[i], a[i + 2]);
      if (row < tile.rows) reinterpret_cast<uint2*>(inter)[(tile.first + row) * (INTER / 4) + column() * 8 + ((l & 14) >> 1)] = out;
    }
  }
}

// Four strips of a route's results, which lie one after the other in the order of the routes by expert.
template <class S, int G>
__device__ __forceinline__ void down_tile(const uint2* pool, const uint4* inter, half* y, const volatile Item& tile, int part, Shared<S, Down>& shared, volatile Scales<S, Down>& scales) {
  const int t = threadIdx.x, l = t & 31, column = part * 4 + (t >> 5) * S::Strips;
  float sum[S::Strips][G][8];
  multiply<S, Down, G>(pool + (tile.codes + static_cast<uint32_t>(column) * (Down::Groups * 32) + l), pool + (tile.words + static_cast<uint32_t>(column) * (Down::Words * 32) + l), tile.global, inter, tile.rows,
                       [&](int row) { return tile.first + row; }, shared, scales, sum);
#pragma unroll
  for (int m = 0; m < G; ++m)
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int row = 8 * m + (l & 1) + 2 * i + (l >> 4) * 4;
      uint2 out[S::Strips];
#pragma unroll
      for (int k = 0; k < S::Strips; ++k)
        out[k] = four(as_uint(__floats2half2_rn(sum[k][m][2 * i], sum[k][m][2 * i + 1])), as_uint(__floats2half2_rn(sum[k][m][2 * i + 4], sum[k][m][2 * i + 5])));
      if (row < tile.rows) {
        uint2* to = reinterpret_cast<uint2*>(y) + (tile.first + row) * (H / 4) + column * 8 + ((l & 14) >> 1);
#pragma unroll
        for (int k = 0; k < S::Strips; ++k) to[k * 8] = out[k];
      }
    }
}

// The blocks take items until none is left: of the first multiply two strips of a tile's columns, gate and up, of the second, whose strips are
// short, four times four.
template <bool Chunk, bool Second>
__global__ void __launch_bounds__(Shape<Chunk>::Threads, OnUnit) strips(const char* __restrict__ base, const float2* __restrict__ factors, const void* __restrict__ in, half* __restrict__ out, const int* __restrict__ order, Work* work) {
  using S = Shape<Chunk>;
  using M = std::conditional_t<Second, Down, Up>;
  constexpr int Step = Second ? 4 : 1, Parts = Second ? H / 128 / Step : INTER / 64;
  __shared__ Shared<S, M> shared;
  __shared__ Scales<S, M> scales;
  __shared__ Item item;
  const volatile Item& now = item;
  const auto* pool = reinterpret_cast<const uint2*>(base);
  for (;;) {
    if (!threadIdx.x) {
      const int number = atomicAdd(&work->next[Chunk][Second], 1);
      item.part = number < work->tiles[Chunk] * Parts ? number % Parts * Step : -1;
      if (item.part >= 0) {
        const Tile tile = work->tile[number / Parts];
        const float2 factor = factors[tile.expert];
        item.first = tile.first, item.rows = tile.rows;
        item.codes = codes_from<M>(tile.place, 0), item.words = words_from<M>(tile.place, 0);
        item.global = as_uint(__float2half2_rn((Second ? factor.y : factor.x) * 16384.f));
      }
    }
    __syncthreads();
    if (now.part < 0) return;
    const auto* x = static_cast<const uint4*>(in);
    auto run = [&](auto groups) {
      constexpr int G = decltype(groups)::value;
      if constexpr (8 * G > S::Tall) {
        asm volatile("trap;");
      } else if constexpr (Second) {
#pragma unroll 1
        for (int s = 0; s < Step; ++s) {
          down_tile<S, G>(pool, x, out, now, now.part + s, shared, scales);
          __syncthreads();
        }
      } else {
        up_tile<S, G>(pool, x, order, out, now, shared, scales);
      }
    };
    switch ((now.rows + 7) / 8) {
      case 1: run(std::integral_constant<int, 1>()); break;
      case 2: run(std::integral_constant<int, 2>()); break;
      case 3: run(std::integral_constant<int, 3>()); break;
      case 4: run(std::integral_constant<int, 4>()); break;
      case 5: run(std::integral_constant<int, 5>()); break;
      default: asm volatile("trap;");
    }
    __syncthreads();
  }
}

// Eight columns of a token a thread. Wide: the sums leave in FP32. More: added to what is there, before the one rounding.
template <bool Wide, bool More>
__global__ void __launch_bounds__(128, 8) gather(const int* __restrict__ where, const float* __restrict__ weights, const uint4* __restrict__ rows, void* __restrict__ out, int tokens) {
  constexpr int Parts = kEight / 128;
  for (int i = blockIdx.x; i < tokens * Parts; i += gridDim.x) {
    const int token = i / Parts, column = i % Parts * 128 + threadIdx.x;
    int n[TOP], none = -1;
    float w[TOP], s[8] = {};
    uint4 v[TOP];
#pragma unroll
    for (int j = 0; j < TOP; ++j) n[j] = where[token * TOP + j], none &= n[j];
    if (Wide && More && none < 0) continue;
#pragma unroll
    for (int j = 0; j < TOP; ++j) w[j] = weights[token * TOP + j];
#pragma unroll
    for (int j = 0; j < TOP; ++j)
      if (n[j] >= 0) v[j] = rows[n[j] * kEight + column];
#pragma unroll
    for (int j = 0; j < TOP; ++j)
      if (n[j] >= 0) {
        const uint32_t* bits = &v[j].x;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 p = __half22float2(*reinterpret_cast<const half2*>(bits + k));
          s[2 * k] = __fmaf_rn(w[j], p.x, s[2 * k]), s[2 * k + 1] = __fmaf_rn(w[j], p.y, s[2 * k + 1]);
        }
      }
    if constexpr (Wide) {
      auto* to = static_cast<float4*>(out) + static_cast<int64_t>(token) * (H / 4) + 2 * column;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        float4 a = make_float4(s[4 * k], s[4 * k + 1], s[4 * k + 2], s[4 * k + 3]);
        if constexpr (More) {
          const float4 b = to[k];
          a = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
        }
        to[k] = a;
      }
    } else {
      auto* to = static_cast<uint4*>(out) + token * kEight + column;
      uint4 a;
      if constexpr (More) a = *to;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        if constexpr (More) {
          const float2 b = __half22float2(*reinterpret_cast<const half2*>(&a.x + k));
          s[2 * k] = __fadd_rn(s[2 * k], b.x), s[2 * k + 1] = __fadd_rn(s[2 * k + 1], b.y);
        }
        (&a.x)[k] = as_uint(__floats2half2_rn(s[2 * k], s[2 * k + 1]));
      }
      *to = a;
    }
  }
}

// FP32 sums of several passes, rounded once.
__global__ void __launch_bounds__(256) round_sums(const float4* __restrict__ sums, uint2* __restrict__ out, int64_t fours) {
  for (int64_t i = int64_t{blockIdx.x} * 256 + threadIdx.x; i < fours; i += int64_t{gridDim.x} * 256) {
    const float4 v = sums[i];
    out[i] = make_uint2(as_uint(__floats2half2_rn(v.x, v.y)), as_uint(__floats2half2_rn(v.z, v.w)));
  }
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }
bool bad(const void* p, int n) { return !p || reinterpret_cast<uintptr_t>(p) % n; }

template <bool Chunk, bool Second>
void multiply_all(cudaStream_t stream, const Pool* pool, const float2* factors, const void* in, half* out, const int* order, Work* work) {
  constexpr int Threads = Shape<Chunk>::Threads;
  strips<Chunk, Second><<<Units * OnUnit, Threads, 0, stream>>>(pool->base, factors, in, out, order, work);
}
}  // namespace

extern "C" {
// Beside x and the result: the plan with the order of the routes, the activations; and the routes' own results. `routes`: the most that have
// a place in one pass, rows * 6 at most; a pass with more ends the program (trap).
size_t v41ram_prompt_side(int rows, int routes) { return aligned(sizeof(Work)) + aligned(size_t(4) * routes) + aligned(size_t(4) * rows * TOP) + aligned(size_t(2) * routes * INTER); }
size_t v41ram_prompt_wide(int routes) { return aligned(size_t(2) * routes * H); }

// The sum of the routes whose expert has a place, for each row. `table`: [384] places on this card, pool->places or more for none; the layer's row of the
// pool's table or the caller's own. `factors`: the layer's row. `fp32`: out is FP32, else FP16; `add`: to what lies in out.
int v41ram_prompt_rows(cudaStream_t stream, const Pool* pool, const int* table, const void* factors, const void* x, const int* ids, const float* weights, int rows, void* side, void* wide,
                       int routes, void* out, int fp32, int add) {
  if (rows < 1 || rows > MaxRows || routes < 1 || routes > rows * TOP || pool->places < 1 || pool->places > kMaxPlaces || bad(pool->base, 128) || bad(table, 4) || bad(factors, 8) ||
      bad(x, 16) || bad(ids, 4) || bad(weights, 4) || bad(side, 16) || bad(wide, 16) || bad(out, 16))
    return cudaErrorInvalidValue;
  auto* at = static_cast<char*>(side);
  auto* work = reinterpret_cast<Work*>(at);
  auto* order = reinterpret_cast<int*>(at += aligned(sizeof(Work)));
  auto* where = reinterpret_cast<int*>(at += aligned(size_t(4) * routes));
  auto* inter = reinterpret_cast<half*>(at += aligned(size_t(4) * rows * TOP));
  const auto* f = static_cast<const float2*>(factors);
  const bool may = routes >= ChunkFrom;  // else the pass is none of a chunk's shape, whatever the plan finds
  plan<<<1, 1024, 0, stream>>>(ids, table, pool->places, rows * TOP, routes, work, order, where);
  multiply_all<false, false>(stream, pool, f, x, inter, order, work);
  if (may) multiply_all<true, false>(stream, pool, f, x, inter, order, work);
  multiply_all<false, true>(stream, pool, f, inter, static_cast<half*>(wide), order, work);
  if (may) multiply_all<true, true>(stream, pool, f, inter, static_cast<half*>(wide), order, work);
  auto* sums = fp32 ? (add ? gather<true, true> : gather<true, false>) : (add ? gather<false, true> : gather<false, false>);
  sums<<<Units * 8, 128, 0, stream>>>(where, weights, static_cast<const uint4*>(wide), out, rows);
  return cudaGetLastError();
}

int v41ram_prompt_round(cudaStream_t stream, const void* sums, void* out, int rows) {
  if (rows < 1 || bad(sums, 16) || bad(out, 8)) return cudaErrorInvalidValue;
  round_sums<<<Units * 8, 256, 0, stream>>>(static_cast<const float4*>(sums), static_cast<uint2*>(out), int64_t{rows} * (H / 4));
  return cudaGetLastError();
}
}
