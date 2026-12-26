// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// v41ram_card.so: the routed experts of a layer for a round's one to six rows, when the cards hold about a third of all experts and the
// processor computes the rest where they lie (mailbox.h). Five launches a layer, as many as with every expert on the cards:
//
//   begin   block 0 looks which routes' experts have no place on the card; if there is one it writes this card's quarter of the rows (card 0
//           the routes too) to the host, fences and rings its bell. Block 1 plans the rest: the routes by expert, each expert's place.
//           With a share both first divide the experts that are not here (share.h): by a fixed number of blocks, or by the table that came with
//           the last answer. A draft that was given up before the round (Live) has no part in either: its row's sum is 0.
//   up, swiglu, down
//           the experts that are here, from the one pool of places for all layers (pool.h). With a share also a part of those that are not,
//           read where they lie in the host's memory, over PCIe: the first blocks of the inner columns. The processor leaves these out. Their
//           blocks start first, so that the slow reads run beside the other experts' work. An expert that the guess before named first the
//           processor has probably read already: that one it computes whole.
//   sum     each row's routes that are here, in their order, in FP32. If the layer asked, the block of this card's quarter of the columns
//           waits for the answer and adds it; then one rounding to FP16. What comes after is the four cards' sum, as with all experts here.
//           Before it waits it tells the host how long the card's own part took, and with the answer it takes the next table.
//
// And one beside them, on a stream of its own: guess, what the next layer will ask, by its router on the rows as they are now. The processor
// reads these experts ahead. The next layer's begin waits for it.
//
// A layer that asks nothing rings nothing and waits for nothing. What a graph must not know beforehand, the turn's number above all, lies
// in card memory (Desk). No wait is endless: after `limit` cycles the block writes who gave up into Head.fault and leaves; from then on
// this card asks no more, so that the round ends soon, and the host, which reads the fault after the round, throws it away.
//
// The multiplies are slim_experts.cu's, which serves when every expert is on the cards (adapted from the grouped SM70 MoE and QPN code in
// vLLM, derived from dnv2003/v100-skinny, MIT, see LICENSE.v100-skinny here): the same sums in the same order. New is where the weights
// are: an expert's place in the pool, formed once a block in 64 bits. The activation is act.cu's, the sum exl3_native.cu's.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

#include "fp4.cuh"
#include "mailbox.h"
#include "pool.h"

#ifndef BREAK  // 1 to 14: builds that must fail the test. 1: the bell before the rows; 2: no wait for the answer; 3: a place's address in 32 bits;
#define BREAK 0  // 4: the neighbour's quarter of the answer; 5: the routes that are not here count too; 6: a guess names experts that are here;
#endif           // 7: it listens to drafts that do not count; 8: a block of the share is missing; 9: drafts that do not count ask;
                 // 10: they stand in Seen; 11: they do not count in a prompt's six rows either; 12: card 3 keeps the first table it gets;
                 // 13: a table is taken before the answer; 14: the cards' whole experts are the first ones, not those with the most rows

namespace {
using namespace v41ram;

// The routes of one expert that is here: order[first] .. order[first + rows - 1]. No rows: no expert. With a share also of one that is not:
// its place is then -1 - expert, and only the first `blocks` blocks of its inner columns are the cards' work, else all kParts.
struct alignas(16) Group {
  int place;
  uint16_t first;
  uint8_t rows, blocks;
  uint32_t up, down;  // the expert's factors times 2^14, twice in FP16
};
constexpr int kAlone = 2;  // the first names of a guess that may be the processor's alone
// Card memory, one a card, all zeros before the first launch. The layers of a round follow each other on one stream.
struct Desk {
  uint64_t here;    // this layer: bit route, the card has a result for it: its expert lies here, or is shared
  uint32_t asked;   // the turn this layer waits for; 0: none
  uint32_t turn;    // askings so far
  uint32_t round;   // rounds so far
  uint32_t first;   // the entries of Seen from this layer on have no number yet
  uint32_t lost;    // 1: a wait ran out
  uint32_t guesses;  // so far
  uint64_t rang;     // when this layer's bell rang, ns
  alignas(16) uint32_t answered;  // the last answer's turn and, as it came with it,
  Table table;                    // how to divide the next ask
  // What the last guess left to the processor alone, for an even layer and for an odd one: while begin reads one, a guess writes the other.
  struct Alone {
    int layer, experts, expert[kAlone];
  } alone[2];
  int order[kRoutes];
  Group group[kRoutes];
  alignas(16) float scored[kRows][kExperts];  // the next layer's scores with their bias
  int scoring;                               // blocks that have written theirs; 0 between two guesses
};
struct Pool {
  const char* base;      // [places][kRecord]
  const int* table;      // [layers][385]
  const float2* factors;  // [layers][384]: gate and up, down
  int places;
};

struct Word { uint32_t a, b, c, d; };
__device__ __forceinline__ Word get(const void* p) {
  Word w;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
// Past the first cache, whole lines at a time: what another device wrote while this launch ran.
__device__ __forceinline__ Word get_new(const void* p) {
  Word w;
  asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ uint32_t fresh(const uint32_t* p) {
  uint32_t w;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(w) : "l"(p));
  return w;
}
__device__ __forceinline__ void put(void* p, const Word& w) {
  asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory");
}
// 16 bytes in one piece, past every cache: for what another device writes in one piece.
__device__ __forceinline__ Word fresh_word(const void* p) {
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ uint64_t nanoseconds() {  // the card's clock, the same for all its blocks
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
__device__ __forceinline__ void put(uint32_t* p, uint32_t w) { asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(w), "l"(p) : "memory"); }
__device__ __forceinline__ void fence() { asm volatile("membar.sys;" ::: "memory"); }

// Which rows count. The router gives a draft whose token is `dead` the experts of row 0 (live_rows.py), and nobody reads what becomes of its row:
// asked for with the others it would have the processor compute row 0's experts once more for every such row.
struct Live {
  const int *tokens, *drafts;  // [rows], [1]: whether rows 1 to 5 are drafts; both null: every row counts
  int dead;
};
__device__ __forceinline__ bool counts(const Live& live, int row) {
  return !live.tokens || !row || live.tokens[row] != live.dead || (!*live.drafts && BREAK != 11);
}

struct Layer {
  const char* x;  // FP16 [rows][5120]
  const int* ids;
  const float* weights;
  const int* table;  // this layer's
  const float2* factors;
  Desk* desk;
  Box* box;
  int places, layer, rows, card, share;
  Live live;
};

// Whether the guess before has left this layer's expert to the processor alone.
__device__ __forceinline__ bool left_alone(const Layer& a, int id) {
  const Desk::Alone& left = a.desk->alone[a.layer & 1];
  bool is = false;
#pragma unroll
  for (int i = 0; i < kAlone; ++i) is |= i < left.experts && left.expert[i] == id;
  return is && left.layer == a.layer && a.share;
}

// What both blocks of `begin` know first. Of all routes, as bits: whose expert is not here, and which count. Of the thread's own route: its expert, the
// expert's place, whether it counts, and how many blocks of an expert that is not here are the cards' own work.
struct Looked {
  uint64_t gone, counting;
  int id, place, blocks, kind, divided;
  bool counts;
};
constexpr int Threads = 32 * kRows;
__device__ __forceinline__ Looked look(const Layer& a) {
  __shared__ uint32_t bits[2][2];
  __shared__ int asked[kRoutes], lead[kRoutes];
  const int t = threadIdx.x;
  const Word told = get(&a.desk->answered);
  Looked own{0, 0, 0, a.places, 0, kKinds, 0, false};
  bool gone = false, divided = false;
  if (t < 64) {
    if (t < a.rows * kTop) {
      own.id = a.ids[t], own.place = a.table[own.id], own.counts = counts(a.live, t / kTop);
      gone = (own.counts || BREAK == 9) && own.place >= a.places, divided = gone && a.share && !left_alone(a, own.id);
    }
    const uint32_t away = __ballot_sync(~0u, gone), live = __ballot_sync(~0u, own.counts);
    if (!(t & 31)) bits[0][t >> 5] = away, bits[1][t >> 5] = live;
    if (t < kRoutes) asked[t] = divided ? own.id : -1 - t;
  }
  __syncthreads();
  own.gone = bits[0][0] | static_cast<uint64_t>(bits[0][1]) << 32, own.counting = bits[1][0] | static_cast<uint64_t>(bits[1][1]) << 32;
  if (!a.share || !own.gone) return own;
  int first = t, rows = 0;
  if (t < kRoutes) {
    const int mine = asked[t];
#pragma unroll 4
    for (int u = kRoutes - 1; u >= 0; --u)
      if (asked[u] == mine) first = u, ++rows;
    // An expert's first route speaks for it: those with the most rows come first, among equals the one that a route names first.
    lead[t] = divided && first == t ? rows * 64 + 63 - t : 0;
  }
  __syncthreads();
  if (t >= kRoutes) return own;
  const int mine = lead[first];
  int experts = 0, routes = 0, before = 0;
#pragma unroll 4
  for (int u = 0; u < kRoutes; ++u) {
    const int v = lead[u];
    experts += v > 0, routes += v >> 6, before += BREAK == 14 ? (v & 63) > (mine & 63) : v > mine;
  }
  own.divided = experts;
  if (a.share == kLearned && experts) {
    own.kind = kind_of(experts, routes);
    const uint32_t word = own.kind < 4 ? told.b : own.kind < 8 ? told.c : told.d;
    if (divided) own.blocks = blocks_of(blocks_of_all(word >> own.kind % 4 * 8 & 255, experts), before);
  } else if (divided) {
    own.blocks = a.share;
  }
  return own;
}

// The rows that want an expert that is not here, the routes and the bell to the host. A thread carries Turns times 16 bytes of the card's quarter.
constexpr int Turns = kRows * kQuarterEight / Threads;
static_assert(Threads * Turns == kRows * kQuarterEight);
__device__ __forceinline__ void ask(const Layer& a) {
  __shared__ uint32_t has[2];
  const int t = threadIdx.x, routes = a.rows * kTop;
  const bool scribe = !a.card && t < routes;
  Word part[Turns];
#pragma unroll
  for (int i = 0; i < Turns; ++i)
    if (t + i * Threads < a.rows * kQuarterEight) part[i] = get(a.x + int64_t{own_at(a.card, t + i * Threads)} * 16);
  const uint32_t before = a.desk->turn, rounds = a.desk->round, first = a.desk->first, lost = a.desk->lost;
  const float weight = scribe ? a.weights[t] : 0.f;
  const Looked own = look(a);
  const uint64_t gone = own.gone, live = BREAK == 10 ? ~uint64_t{0} >> (64 - routes) : own.counting;  // whole rows of six
  const bool asks = gone && !lost;
  const uint32_t turn = before + asks, round = rounds + !a.layer;
  Seen* seen = a.box->seen[seen_line(round)];
  Ask& to = a.box->ask;
  if (scribe) {
    if (live >> t & 1) seen[a.layer].expert[__popcll(live & ((uint64_t{1} << t) - 1))] = static_cast<uint16_t>(own.id);
    if (!t) seen[a.layer].rows = __popcll(live) / kTop;
  }
  if (asks) {
#if BREAK == 1
    if (!t) put(&a.box->bell[a.card].turn, turn);
#endif
#pragma unroll
    for (int i = 0; i < Turns; ++i)
      if (const int at = t + i * Threads; at < a.rows * kQuarterEight && gone >> at / kQuarterEight * kTop & 63) put(reinterpret_cast<char*>(to.x[a.card]) + at * 16, part[i]);
    if (scribe) {
      to.expert[t] = static_cast<uint16_t>(own.id), to.weight[t] = weight, to.blocks[t] = static_cast<uint8_t>(own.blocks);
      if (!t) to.layer = a.layer, to.rows = a.rows, to.routes = gone, to.kind = own.kind, to.divided = own.divided;
    }
  }
  if (t < 64) {
    const uint32_t results = __ballot_sync(~0u, own.counts && (own.place < a.places || own.blocks));
    if (!(t & 31)) has[t >> 5] = results;
  }
  __syncthreads();
  if (t) return;
  const uint32_t from = a.layer ? first : 0;
  const bool numbers = !a.card && (asks || a.layer == kLayers - 1);  // one fence serves the bell and all entries since the last one
  if (asks || numbers) fence();  // once, after the block's barrier: it covers what all threads wrote
#if BREAK != 1
  if (asks) put(&a.box->bell[a.card].turn, turn);
#endif
  Desk& d = *a.desk;
  d.rang = nanoseconds();
  if (numbers)
#pragma unroll 1
    for (int i = from; i <= a.layer; ++i) put(&seen[i].round, round);
  d.here = has[0] | static_cast<uint64_t>(has[1]) << 32, d.asked = asks ? turn : 0, d.turn = turn, d.round = round, d.first = numbers ? a.layer + 1 : from;
}

// The routes that count and whose expert is here by expert, stable, as exl3_native.cu's plan_six, behind those whose expert the cards share: a
// launch starts its blocks in this order. An expert's place and factors go with its group, so that a block of a multiply reads one word before it
// can start.
__device__ __forceinline__ void plan(const Layer& a) {
  constexpr unsigned All = ~0u;
  constexpr int Warps = Threads / 32, None = 2 * kExperts;
  static_assert(kRoutes % Warps == 0);
  __shared__ int key[kRoutes], sorted[kRoutes], from[kRoutes], place[kRoutes];
  __shared__ uint32_t factor[kRoutes][2];
  __shared__ uint8_t blocks[kRoutes];
  const Looked own = look(a);
  const int t = threadIdx.x, l = t & 31;
  if (t < kRoutes) {
    const bool here = own.place < a.places;
    float2 f = {};
    if (own.counts) f = a.factors[own.id];
    key[t] = ((!own.counts ? None : here ? kExperts + own.id : own.blocks ? own.id : None) << 6) + t;
    place[t] = here ? own.place : -1 - own.id, blocks[t] = static_cast<uint8_t>(here ? kParts : own.blocks);
    factor[t][0] = as_uint(__float2half2_rn(f.x * 16384.f)), factor[t][1] = as_uint(__float2half2_rn(f.y * 16384.f));
  }
  __syncthreads();
  const int k = key[l], h = l < kRoutes - 32 ? key[32 + l] : INT_MAX;
#pragma unroll 1
  for (int i = t >> 5; i < kRoutes; i += Warps) {
    const int v = key[i], rank = __popc(__ballot_sync(All, k < v)) + __popc(__ballot_sync(All, h < v));
    if (!l) sorted[rank] = v >> 6, from[rank] = i, a.desk->order[rank] = i;
  }
  __syncthreads();
  if (t >= 32) return;
  auto live = [&](int p) { return p < kRoutes && sorted[p] < None; };
  auto head = [&](int p) { return live(p) && (!p || sorted[p - 1] != sorted[p]); };
  const bool l0 = live(t), l1 = live(32 + t), h0 = head(t), h1 = head(32 + t);
  const int end = __popc(__ballot_sync(All, l0)) + __popc(__ballot_sync(All, l1));
  const uint64_t heads = __ballot_sync(All, h0) | static_cast<uint64_t>(__ballot_sync(All, h1)) << 32;
  const int groups = __popcll(heads);
#pragma unroll 1
  for (int p = t; p < kRoutes; p += 32) {
    if (p >= groups) a.desk->group[p] = Group{};
    if (!(heads >> p & 1)) continue;
    const uint64_t after = heads >> p >> 1;
    const int next = after ? p + __ffsll(after) : end, r = from[p];
    a.desk->group[__popcll(heads & ((uint64_t{1} << p) - 1))] = {place[r], static_cast<uint16_t>(p), static_cast<uint8_t>(next - p), blocks[r], factor[r][0], factor[r][1]};
  }
}

struct Next {
  const char* x;         // FP16 [rows][5120], the rows as this layer's router saw them
  const uint16_t* gate;  // the next layer's router, BF16 [384][5120]
  const float* bias;     // [384]
  const int* table;      // the next layer's places
  Desk* desk;
  Box* box;
  int places, layer, rows, card;  // layer: the next one
  int alone;                      // the processor computes alone what the guess names first: up to so many experts,
  float sure;                     // each at least so far above a row's sixth
  Live live;                      // which rows count, here and in the next layer
};

// The scores of the next layer's router, four experts a block, with choose6.cu's formula but not all its roundings. The block that is through
// last takes the eight experts without a place here that are most likely asked: those that pass a row's sixth score by most, or miss it by least.
constexpr int Per = 4, GuessBlocks = kExperts / Per, Own = kExperts / 32, Fifths = 5, Fifth = kEight / Fifths, Pieces = Fifth / 32;
constexpr int GuessThreads = 32 * kRows;
static_assert(Fifth % 32 == 0 && kRows >= Fifths && Per * kRows <= GuessThreads);

__device__ __forceinline__ float bf16(uint32_t two, int i) { return __uint_as_float(i ? two & 0xffff0000u : two << 16); }
__device__ __forceinline__ float score_of(float g) {  // sqrt(softplus(g))
  float s;
  asm("ex2.approx.f32 %0,%1;" : "=f"(s) : "f"(fminf(g, 64.f) * 1.44269504f));
  asm("lg2.approx.f32 %0,%1;" : "=f"(s) : "f"(1.f + s));
  asm("sqrt.approx.ftz.f32 %0,%1;" : "=f"(s) : "f"(s * 0.693147181f));
  return s;
}
// A warp has 384 values, a lane twelve of them. The next in falling order, equal ones by their number, behind (under, id); before the first
// one INFINITY and -1, after the last -INFINITY. Equal ones are common: every row's sixth expert passes the sixth score by 0.
__device__ __forceinline__ float next_below(const float* twelve, float under, int& id) {
  const int first = (threadIdx.x & 31) * Own;
  float own = -INFINITY;
  int at = 0;
#pragma unroll 1
  for (int i = 0; i < Own; ++i) {
    const float v = twelve[i];
    if (v > own && (v < under || (v == under && first + i > id))) own = v, at = i;
  }
  float most = own;
#pragma unroll 1
  for (int d = 16; d; d /= 2) most = fmaxf(most, __shfl_xor_sync(~0u, most, d));
  id = __shfl_sync(~0u, first + at, __ffs(__ballot_sync(~0u, own == most)) - 1);
  return most;
}

__global__ void __launch_bounds__(GuessThreads) guess(const Next a) {
  __shared__ float sums[kRows][Fifths][Per], above[kRows][kExperts];
  __shared__ int last;
  Desk& desk = *a.desk;
  const int t = threadIdx.x, l = t & 31, w = t >> 5, first = blockIdx.x * Per;
  if (w < Fifths) {  // a warp has a fifth of the columns, a lane four pieces of eight of them
    const char* gate = reinterpret_cast<const char*>(a.gate) + int64_t{first * kEight + w * Fifth + l} * 16;
    const char* row = a.x + int64_t{w * Fifth + l} * 16;
    Word g[Per][Pieces], v[Pieces];
#pragma unroll
    for (int e = 0; e < Per; ++e)
#pragma unroll
      for (int p = 0; p < Pieces; ++p) g[e][p] = get(gate + (e * kEight + p * 32) * 16);
#pragma unroll
    for (int p = 0; p < Pieces; ++p) v[p] = get(row + p * 32 * 16);
#pragma unroll 1
    for (int r = 0; r < a.rows; ++r) {
      Word next[Pieces] = {};
      row += kHidden * 2;
      if (r + 1 < a.rows)  // the next row comes while this one is multiplied
#pragma unroll
        for (int p = 0; p < Pieces; ++p) next[p] = get(row + p * 32 * 16);
      float dot[Per][Pieces] = {};
#pragma unroll
      for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int p = 0; p < Pieces; ++p) {
          const float x = __half2float(reinterpret_cast<const half*>(&v[p])[i]);
#pragma unroll
          for (int e = 0; e < Per; ++e) dot[e][p] = fmaf(x, bf16(reinterpret_cast<const uint32_t*>(&g[e][p])[i / 2], i & 1), dot[e][p]);
        }
#pragma unroll
      for (int e = 0; e < Per; ++e) {
        float sum = (dot[e][0] + dot[e][1]) + (dot[e][2] + dot[e][3]);
#pragma unroll
        for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(~0u, sum, d);
        if (!l) sums[r][w][e] = sum;
      }
#pragma unroll
      for (int p = 0; p < Pieces; ++p) v[p] = next[p];
    }
  }
  __syncthreads();
  if (t < Per * a.rows) {
    const int e = t % Per, r = t / Per;
    float total = 0.f;
#pragma unroll 1
    for (int i = 0; i < Fifths; ++i) total += sums[r][i][e];
    desk.scored[r][first + e] = score_of(total) + a.bias[first + e];
    __threadfence();  // this thread's words are there before its block is counted
  }
  __syncthreads();
  if (!t) last = atomicAdd(&desk.scoring, 1) == GuessBlocks - 1;
  __syncthreads();
  if (!last) return;
  __threadfence();
  // A warp a row. A draft that does not count asks nothing.
  float* mine = above[w] + l * Own;
  float most = INFINITY;
  int id = -1;
  if (w < a.rows) {
#pragma unroll 1
    for (int i = 0; i < Own; ++i) mine[i] = __ldcg(&desk.scored[w][l * Own + i]);
    const bool asks = counts(a.live, w) || BREAK == 7;
#pragma unroll 1
    for (int j = 0; j < kTop; ++j) most = next_below(mine, most, id);
#pragma unroll 1
    for (int i = 0; i < Own; ++i) mine[i] = asks ? mine[i] - most : -INFINITY;
  }
  __syncthreads();
  if (w) return;
#pragma unroll 1
  for (int i = 0; i < Own; ++i) {
#pragma unroll 1
    for (int r = 1; r < a.rows; ++r) mine[i] = fmaxf(mine[i], above[r][l * Own + i]);
    if (a.table[l * Own + i] < a.places && BREAK != 6) mine[i] = -INFINITY;
  }
  Ahead& to = a.box->ahead;
  Desk::Alone& left = desk.alone[a.layer & 1];
  int n = 0, sure = 0;
  most = INFINITY, id = -1;
#pragma unroll 1
  for (; n < kGuesses; ++n) {
    most = next_below(mine, most, id);
    if (most == -INFINITY) break;
    if (n < a.alone && most >= a.sure) ++sure;
    if (!l && n < kAlone) left.expert[n] = id;
    if (!l && !a.card) to.expert[n] = static_cast<uint16_t>(id), to.above[n] = most;
  }
  if (l) return;
  left.layer = a.layer, left.experts = sure, desk.scoring = 0;
  if (a.card) return;
  to.layer = static_cast<uint16_t>(a.layer), to.experts = static_cast<uint16_t>(n);
  const uint32_t number = ++desk.guesses;
  fence();
  put(&to.number, number);
}

__global__ void __launch_bounds__(Threads) begin(const Layer a) {
  if (blockIdx.x)
    plan(a);
  else
    ask(a);
}

struct Multiply {
  const char* pool;
  const char* store;  // this layer's and card's 384 records in the host's memory
  const half* x;      // the rows; the activations
  half* y;
  const Desk* desk;
};
__device__ __forceinline__ Group group_of(const Desk* desk, int i) {
  const Word w = get(desk->group + i);
  Group g = *reinterpret_cast<const Group*>(&w);
  if (BREAK == 8 && g.place < 0) --g.blocks;
  return g;
}
// An expert's place, or, where it has none, its record in the host's memory. That way goes over PCIe: a launch reads the cards' blocks alone. A
// block of 32 inner columns is a tile of gate, a tile of up and two groups of down.
__device__ __forceinline__ const char* record(const Multiply& p, const Group& g) {
  if (g.place < 0) return p.store + int64_t{-1 - g.place} * static_cast<int64_t>(kRecord);
  const int64_t at = place_at(g.place);
  return p.pool + (BREAK == 3 ? static_cast<uint32_t>(at) : at);
}
__device__ __forceinline__ half2 twice(uint32_t bits) { return *reinterpret_cast<const half2*>(&bits); }
// A lane's stretch of up to 20 scales.
template <class M> __device__ __forceinline__ uint64_t scales_of(const char* place, int tile, int stretch, int lane) {
  const uint2 w = __ldg(reinterpret_cast<const uint2*>(place + M::ScalesAt) + word_at<M>(tile, stretch, lane));
  return static_cast<uint64_t>(w.y) << 32 | w.x;
}

// slim_up<4>: a block makes 32 columns of gate or of up for one expert's rows, eight at a time; a warp takes 40 of the 320 groups of K, whose
// scales are one word a lane.
__global__ void __launch_bounds__(256, 2) up(const Multiply p) {
  constexpr int Steps = Up::Groups / 8 / 2;
  const int n = blockIdx.x, l = threadIdx.x & 31, w = threadIdx.x >> 5, r = (l & 3) + (l >> 4) * 4;
  const Group g = group_of(p.desk, blockIdx.y);
  if (!g.rows || n % kParts >= g.blocks) return;
  const char* place = record(p, g);
  const uint2* cb = reinterpret_cast<const uint2*>(place + Up::CodesAt) + code_at<Up>(n, w * 2 * Steps, l);
  static_assert(Steps == kStretch);
  const uint64_t scales = scales_of<Up>(place, n, w, l);
  const half2 gm = twice(g.up);
  const int end = g.first + g.rows;
  __shared__ float2 parts[8][8][16];
#pragma unroll 1
  for (int beg = g.first; beg < end; beg += 8) {
    if (beg != g.first) __syncthreads();
    const int rows = min(8, end - beg);
    const uint4* xr = reinterpret_cast<const uint4*>(p.x + row_at(p.desk->order[beg + min(r, rows - 1)] / kTop, w * 32 * Steps));
    float c[8] = {};
#pragma unroll 4
    for (int j = 0; j < Steps; j++) {
      uint2 v[2];
      uint4 a[4];
#pragma unroll
      for (int i = 0; i < 2; i++) v[i] = __ldcg(cb + j * 64 + i * 32);
#pragma unroll
      for (int i = 0; i < 4; i++) a[i] = xr[4 * j + i];
      const half2 sm = __hmul2(twice(scale_twice(scales, j)), gm);
#pragma unroll
      for (int i = 0; i < 2; i++) dot16byte(c, a[2 * i], a[2 * i + 1], v[i], sm);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
      if (row < rows) parts[w][row][pair ^ ((row & 1) * 2)] = make_float2(c[i], c[i + 1]);
    }
    __syncthreads();
    const int row = threadIdx.x / 16, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      *reinterpret_cast<half2*>(p.y + gate_at(p.desk->order[beg + row], n * 32 + col * 2)) = __floats2half2_rn(v.x, v.y);
    }
  }
}

// slim_down<1>: two tiles of 32 columns share the activations. Warp w has groups 5 w .. 5 w + 4 of 36; warp 7 one.
__global__ void __launch_bounds__(256, 3) down(const Multiply p) {
  constexpr int NT = 2, G = Down::Groups;
  const int l = threadIdx.x & 31, w = threadIdx.x >> 5, tile = blockIdx.x * NT, r = (l & 3) + (l >> 4) * 4;
  const Group g = group_of(p.desk, blockIdx.y);
  if (!g.rows) return;
  const char* place = record(p, g);
  const uint2* cb = reinterpret_cast<const uint2*>(place + Down::CodesAt) + code_at<Down>(tile, 0, l);
  uint64_t scales[NT];
#pragma unroll
  for (int t = 0; t < NT; t++) scales[t] = scales_of<Down>(place, tile + t, 0, l);
  const half2 gm = twice(g.down);
  const int end = g.first + g.rows, groups = 2 * g.blocks;
  __shared__ float2 parts[8][NT][8][16];
#pragma unroll 1
  for (int beg = g.first; beg < end; beg += 8) {
    if (beg != g.first) __syncthreads();
    const int rows = min(8, end - beg);
    const half* xr = p.x + inter_at(r < rows ? p.desk->order[beg + r] : 0, 0);
    float c[NT][8] = {};
#pragma unroll 1
    for (int k = w * 5; k < min(w * 5 + 5, groups); k++) {
      uint2 v[NT];
      half2 factor[NT];
#pragma unroll
      for (int t = 0; t < NT; t++) {
        v[t] = __ldcs(cb + (k + t * G) * 32);
        factor[t] = __hmul2(twice(scale_twice(scales[t], k / 2)), gm);
      }
      uint4 a{}, b{};
      if (r < rows) {
        a = *reinterpret_cast<const uint4*>(xr + k * 16);
        b = *reinterpret_cast<const uint4*>(xr + k * 16 + 8);
      }
#pragma unroll
      for (int t = 0; t < NT; t++) dot16byte(c[t], a, b, v[t], factor[t]);
    }
#pragma unroll
    for (int t = 0; t < NT; t++) {
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        const int row = (l & 1) + (i & 2) + (l >> 4) * 4, pair = (l & 12) + (l & 2) / 2 + (i >> 2) * 2;
        if (row < rows) parts[w][t][row][pair ^ ((row & 1) * 2)] = make_float2(c[t][i], c[t][i + 1]);
      }
    }
    __syncthreads();
    const int row = threadIdx.x / 32, t = (threadIdx.x / 16) % NT, col = threadIdx.x % 16;
    if (row < rows) {
      float2 v{};
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const float2 q = parts[k][t][row][col ^ ((row & 1) * 2)];
        v.x += q.x, v.y += q.y;
      }
      *reinterpret_cast<half2*>(p.y + row_at(p.desk->order[beg + row], (tile + t) * 32 + col * 2)) = __floats2half2_rn(v.x, v.y);
    }
  }
}

// act.cu's: min(silu(gate), 10) in its order of roundings, times up between -10 and 10. A route has 288 pairs of columns.
constexpr int Pairs = kInter / 2, ActThreads = 192;
__global__ void __launch_bounds__(ActThreads) swiglu(const half2* __restrict__ in, half2* __restrict__ out) {
  const int base = blockIdx.x * ActThreads + threadIdx.x, from = base + base / Pairs * Pairs;
  auto apply = [](float a, float b) {
    a = a > 10.f ? 10.f : a;
    b = b > 10.f ? 10.f : b;
    b = b < -10.f ? -10.f : b;
    return __fmul_rn(__fdiv_rn(a, __fadd_rn(1.f, expf(-a))), b);
  };
  const float2 a = __half22float2(in[from]), b = __half22float2(in[from + Pairs]);
  out[base] = __floats2half2_rn(apply(a.x, b.x), apply(a.y, b.y));
}

struct Last {
  const char* rows;  // FP16 [rows * 6][5120], the routes' results
  const float* weights;
  Desk* desk;
  Box* box;
  char* out;
  int64_t limit;  // cycles
  int layer, card;
};

// False: no answer within the limit, or a fault that somebody has told already. With the answer comes the next table, in the same 16 bytes.
__device__ __forceinline__ bool answered(const Last& a, uint32_t turn) {
  const uint64_t took = nanoseconds() - a.desk->rang;
  asm volatile("st.volatile.global.v2.u32 [%2], {%0,%1};" ::"r"(turn), "r"(static_cast<uint32_t>(took)), "l"(&a.box->own[turn & 1][a.card]) : "memory");
  const int64_t until = clock64() + a.limit;
  Word w = fresh_word(&a.box->answer.turn);
  const Word early = w;
#if BREAK != 2
  for (int looks = 1; w.a != turn; ++looks) {
    if (!(looks & 63) && (clock64() > until || fresh(&a.box->head.fault))) return false;  // a look goes over PCIe and takes a microsecond
    w = fresh_word(&a.box->answer.turn);
  }
#endif
  fence();
  if (BREAK != 12 || a.card != 3 || !a.desk->answered) put(&a.desk->answered, BREAK == 13 ? early : w);
  return true;
}

// Four blocks, each a card's quarter of the columns for all rows; a thread has eight columns of one row. One of them waits for the answer, and of it
// one thread: what waits keeps its place on the card from everything else that runs meanwhile, and fills the line to the host with its looks.
constexpr int SumThreads = kRows * kQuarterEight;
__global__ void __launch_bounds__(SumThreads) sum(const Last a) {
  __shared__ int late;
  const int t = threadIdx.x % kQuarterEight, row = threadIdx.x / kQuarterEight, at = row * kEight + blockIdx.x * kQuarterEight + t;
  Word v[kTop];
  float w[kTop];
#pragma unroll
  for (int j = 0; j < kTop; j++) v[j] = get(a.rows + (int64_t{row * kTop + j} * kEight + blockIdx.x * kQuarterEight + t) * 16), w[j] = a.weights[row * kTop + j];
  const Word d = get(a.desk);  // here, asked, turn
  const uint32_t here = static_cast<uint32_t>((d.a | static_cast<uint64_t>(d.b) << 32) >> row * kTop);
  float s[8] = {};
  auto add = [&](const Word& x, float weight, bool whole) {
    const float2 p[4] = {__half22float2(twice(x.a)), __half22float2(twice(x.b)), __half22float2(twice(x.c)), __half22float2(twice(x.d))};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      s[2 * i] = whole ? __fadd_rn(s[2 * i], p[i].x) : __fmaf_rn(weight, p[i].x, s[2 * i]);
      s[2 * i + 1] = whole ? __fadd_rn(s[2 * i + 1], p[i].y) : __fmaf_rn(weight, p[i].y, s[2 * i + 1]);
    }
  };
#pragma unroll
  for (int j = 0; j < kTop; j++)
    if (BREAK == 5 || here >> j & 1) add(v[j], w[j], false);
  if (d.c && blockIdx.x == a.card) {
    if (!threadIdx.x) {
      late = !answered(a, d.c);
      if (late) {
        Head& head = a.box->head;
        if (!fresh(&head.fault)) {
          put(&head.fault_turn, d.c), put(&head.fault_layer, a.layer);
          fence();
          put(&head.fault, 1 + a.card);
        }
        put(&a.desk->lost, 1u);
      }
    }
    __syncthreads();
    if (!late) add(get_new(reinterpret_cast<const char*>(a.box->answer.y[BREAK == 4 ? (a.card + 1) % kCards : a.card][row]) + t * 16), 1.f, true);
  }
  auto two = [&](int i) { return as_uint(__floats2half2_rn(s[i], s[i + 1])); };
  put(a.out + int64_t{at} * 16, {two(0), two(2), two(4), two(6)});
}

constexpr size_t aligned(size_t bytes) { return (bytes + 255) / 256 * 256; }
bool bad(const void* p, int n) { return !p || reinterpret_cast<uintptr_t>(p) % n; }
bool bad_live(const int* tokens, const int* drafts) { return (tokens || drafts) && (bad(tokens, 4) || bad(drafts, 4)); }
bool bad_round(int layer, int card, int rows) { return layer < 0 || layer >= kLayers || card < 0 || card >= kCards || rows < 1 || rows > kRows; }
}  // namespace

extern "C" {
size_t v41ram_desk_bytes() { return sizeof(Desk); }
size_t v41ram_desk_group() { return offsetof(Desk, group); }  // for the test: 36 times place, first and rows and blocks, two factors
size_t v41ram_desk_alone() { return offsetof(Desk, alone); }  // for the test: two times layer, how many, the experts
size_t v41ram_box_bytes() { return sizeof(Box); }
uint32_t v41ram_box_version() { return kVersion; }
// Of `rows` rows: the activations; the routes' gate and up, and in their place their results.
size_t v41ram_side_bytes(int rows) { return aligned(sizeof(half) * rows * kTop * kInter); }
size_t v41ram_wide_bytes(int rows) { return aligned(sizeof(half) * rows * kTop * kHidden); }

// share: of the blocks of inner columns of every expert that is not here the cards compute the first so many themselves (v41ram_rows), 0 to kParts;
// kLearned: as many as the table says that came with the last answer, none before the first.
// tokens, drafts, dead: which rows count (Live); null: all.
int v41ram_begin(cudaStream_t stream, const Pool* pool, void* desk, void* box, int layer, int card, const void* x, const int* ids, const float* weights, int rows, int share, const int* tokens,
                 const int* drafts, int dead) {
  if (bad_round(layer, card, rows) || share < 0 || share > kLearned || bad(pool->table, 4) || bad(pool->factors, 8) || bad(desk, 16) || bad(box, 4096) || bad(x, 16) || bad(ids, 4) || bad(weights, 4) || pool->places < 1 ||
      bad_live(tokens, drafts))
    return cudaErrorInvalidValue;
  begin<<<2, Threads, 0, stream>>>({static_cast<const char*>(x), ids, weights, pool->table + layer * (kExperts + 1), pool->factors + layer * kExperts, static_cast<Desk*>(desk), static_cast<Box*>(box),
                                    pool->places, layer, rows, card, share, {tokens, drafts, dead}});
  return cudaGetLastError();
}

// What the layer behind `layer` will ask, by its router `gate` and `bias` on this layer's rows. May run beside everything but the begin of the
// layer behind and another guess; `x` must stay as it is until then. alone, sure: which of its names a share leaves to the processor whole.
int v41ram_guess(cudaStream_t stream, const Pool* pool, void* desk, void* box, int layer, int card, const void* x, int rows, const void* gate, const float* bias, int alone, float sure, const int* tokens,
                 const int* drafts, int dead) {
  if (bad_round(layer, card, rows) || layer == kLayers - 1 || bad(pool->table, 4) || bad(desk, 16) || bad(box, 4096) || bad(x, 16) || bad(gate, 16) || bad(bias, 4) || pool->places < 1 || alone < 0 || alone > kAlone ||
      bad_live(tokens, drafts))
    return cudaErrorInvalidValue;
  guess<<<GuessBlocks, GuessThreads, 0, stream>>>({static_cast<const char*>(x), static_cast<const uint16_t*>(gate), bias, pool->table + (layer + 1) * (kExperts + 1), static_cast<Desk*>(desk),
                                                   static_cast<Box*>(box), pool->places, layer + 1, rows, card, alone, sure, {tokens, drafts, dead}});
  return cudaGetLastError();
}

// The routes that `begin` found here, their results into `wide`; the others' places there hold anything. When it had a share also the cards' blocks of
// the others, from `store`, this layer's and card's 384 records in the host's memory; null: begin had none.
int v41ram_rows(cudaStream_t stream, const Pool* pool, const void* desk, const void* store, const void* x, void* side, void* wide, int rows) {
  if (bad_round(0, 0, rows) || reinterpret_cast<uintptr_t>(store) % 4096 || bad(pool->base, 128) || bad(desk, 16) || bad(x, 16) || bad(side, 16) || bad(wide, 16)) return cudaErrorInvalidValue;
  const int routes = rows * kTop;
  const auto* d = static_cast<const Desk*>(desk);
  const auto* host = static_cast<const char*>(store);
  up<<<dim3(Up::Tiles, routes), 256, 0, stream>>>({pool->base, host, static_cast<const half*>(x), static_cast<half*>(wide), d});
  if (int rc = cudaGetLastError()) return rc;
  swiglu<<<routes * Pairs / ActThreads, ActThreads, 0, stream>>>(static_cast<const half2*>(wide), static_cast<half2*>(side));
  if (int rc = cudaGetLastError()) return rc;
  down<<<dim3(Down::Tiles / 2, routes), 256, 0, stream>>>({pool->base, host, static_cast<const half*>(side), static_cast<half*>(wide), d});
  return cudaGetLastError();
}

int v41ram_sum(cudaStream_t stream, void* desk, void* box, int layer, int card, const void* wide, const float* weights, void* out, int rows, int64_t limit) {
  if (bad_round(layer, card, rows) || bad(desk, 16) || bad(box, 4096) || bad(wide, 16) || bad(weights, 4) || bad(out, 16) || limit < 1) return cudaErrorInvalidValue;
  sum<<<kCards, rows * kQuarterEight, 0, stream>>>({static_cast<const char*>(wide), weights, static_cast<Desk*>(desk), static_cast<Box*>(box), static_cast<char*>(out), limit, layer, card});
  return cudaGetLastError();
}
}
