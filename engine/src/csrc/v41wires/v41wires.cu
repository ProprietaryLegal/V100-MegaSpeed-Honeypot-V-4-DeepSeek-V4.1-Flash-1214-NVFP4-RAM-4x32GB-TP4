// SPDX-License-Identifier: Apache-2.0
// The four cards of one board trade rows by copy engine, while their cores do other work.
//
//   post:   on three lanes (streams), one a peer, a copy engine writes this card's bytes into the peer's box and then, in the same
//           lane, one word into the peer's `arrived`: the number of the call. The word is copied after the bytes have landed.
//   arrive: one thread of one block waits on the caller's stream until the three peers' words show the call. It holds no cores that
//           another launch could want, and it has its own end: after `limit` cycles it writes the call's number to the host's status
//           word and leaves, and the host raises an error.
//   sum:    adds the four quarters a scatter brought together, in FP16, in the order NCCL adds them.
//
// Measured on V100-SXM2 with two links a pair: copy engines 143 GB/s a card with all four sending, kernel stores 136 to 141,
// kernel loads 122 to 127; so nothing is pulled and nothing is stored by a kernel.
//
// Nothing here waits for a peer to have READ what lies in its box. The caller keeps that order (v41_wires.py, Place).
// NCCL's order of adding: v41lk23_exchange.cu, whose sum this repeats.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <new>

#ifndef BREAK  // 1 to 6: builds that must fail the test
#define BREAK 0
#endif

namespace {
constexpr int Cards = 4, Peers = Cards - 1, Ring = 16, Numbers = 4096;
constexpr int Blocks = 320, Threads = 256, Unit = 16, Tile = 16384, Pass = Threads * Unit, Steps = Tile / Pass;

struct Word { uint32_t a, b, c, d; };

struct Wires {
  int self;
  char* box[Cards];  // [k]: the box of the card k places after this one; its first 16 bytes are its `arrived`
  cudaStream_t lane[Peers];
  cudaEvent_t ready, sent[Ring][Peers];
  uint32_t* numbers;  // on the card: 0, 1, ... 4095, what the lanes copy into `arrived`
};

__device__ __forceinline__ Word get(const char* p) {
  Word w;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
// Past the L1 cache: another card's copy engine writes these while the thread looks.
__device__ __forceinline__ Word fresh(const void* p) {
  Word w;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
  return w;
}
__device__ __forceinline__ void store(char* p, const Word& w) {
  asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory");
}
__device__ __forceinline__ uint32_t add(uint32_t x, uint32_t y) {
  half2 a, b;
  *reinterpret_cast<uint32_t*>(&a) = x;
  *reinterpret_cast<uint32_t*>(&b) = y;
  a = __hadd2(a, b);
  return *reinterpret_cast<uint32_t*>(&a);
}
__device__ __forceinline__ Word add(const Word& x, const Word& y) {
  return {add(x.a, y.a), add(x.b, y.b), add(x.c, y.c), add(x.d, y.d)};
}
__device__ __forceinline__ Word pick(bool take, const Word& x, const Word& y) {
  return {take ? x.a : y.a, take ? x.b : y.b, take ? x.c : y.c, take ? x.d : y.d};
}

// The words count modulo 4,096; calls in flight are a handful, so "at or past" is the nearer half of the circle.
__device__ __forceinline__ bool past(uint32_t word, uint32_t call) { return ((word - call) & (Numbers - 1)) < Numbers / 2; }

__global__ void arrive(const Word* arrived, int self, uint32_t call, int64_t limit, uint32_t* status) {
  const int64_t until = clock64() + limit;
  while (true) {
    const Word w = fresh(arrived);
    if ((self == 0 || past(w.a, call)) && (self == 1 || past(w.b, call)) && (self == 2 || past(w.c, call)) && (self == 3 || past(w.d, call)))
      return;
    if (clock64() > until) {
      asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(call), "l"(status) : "memory");
      return;
    }
  }
}

struct Sum {
  const char* in[Cards];  // [k]: the quarter of the card k places after this one
  char* out;
  uint64_t order[3];      // 48 pieces x 4 bits: third card, fourth card (rotated)
  int bytes;
  int64_t first, channel, tail;  // numbers: start of this quarter, a channel's piece, the last channel's piece
};
// The byte a thread of a block works on: tile, step within it, thread.
__host__ __device__ __forceinline__ int place(int tile, int step, int thread) { return tile * Tile + step * Pass + thread * Unit; }
struct Pieces { int here, after, cut; };  // of NCCL's 48: the one a tile begins in, the next, and at which number of the tile it begins
__host__ __device__ __forceinline__ Pieces pieces_of(const Sum& a, int tile) {
  const int64_t n = a.first + int64_t{tile} * (Tile / 2), body = 44 * a.channel;
  const bool last = n >= body;
  const int64_t size = last ? a.tail : a.channel, in = last ? n - body : n, left = (in / size + 1) * size - in;
  const int here = static_cast<int>(in / size) + (last ? 44 : 0);
  return {here, here < 47 ? here + 1 : 47, static_cast<int>(left < Tile ? left : Tile)};
}
__device__ __forceinline__ int order_of(const Sum& a, int piece) {
  const uint64_t w = piece < 16 ? a.order[0] : piece < 32 ? a.order[1] : a.order[2];
  return static_cast<int>(w >> (4 * (piece & 15))) & 15;
}
// ((p + q) + third) + fourth; p and q are the two cards left over, and p + q = q + p.
__device__ __forceinline__ Word sum(const Word& w0, const Word& w1, const Word& w2, const Word& w3, int code) {
#if BREAK == 1
  code = (code >> 2) | ((code & 3) << 2);
#endif
  const int third = code & 3, fourth = code >> 2;
  const Word c = pick(third < 2, pick(third == 0, w0, w1), pick(third == 2, w2, w3));
  const Word d = pick(fourth < 2, pick(fourth == 0, w0, w1), pick(fourth == 2, w2, w3));
  const bool not0 = third == 0 || fourth == 0, not1 = third == 1 || fourth == 1, not3 = third == 3 || fourth == 3;
  const Word p = pick(!not0, w0, pick(!not1, w1, w2));
  const Word q = pick(!not3, w3, pick(!(third == 2 || fourth == 2), w2, w1));
  return add(add(add(p, q), c), d);
}
__global__ void add_quarters(const Sum a) {
  for (int u = blockIdx.x; u < (a.bytes + Tile - 1) / Tile; u += Blocks) {
    const Pieces at_tile = pieces_of(a, u);
    const int here = order_of(a, at_tile.here), after = BREAK == 3 ? here : order_of(a, at_tile.after);
#pragma unroll
    for (int s = 0; s < Steps; ++s) {
      const int at = place(u, s, threadIdx.x), number = (at - u * Tile) / 2;
      if (at < a.bytes)
        store(a.out + at, sum(get(a.in[0] + at), get(a.in[1] + at), get(a.in[2] + at), get(a.in[3] + at), number < at_tile.cut ? here : after));
    }
  }
}

bool aligned(const void* p) { return p && reinterpret_cast<uintptr_t>(p) % Unit == 0; }
#define TRY(x) do { if (const cudaError_t code_ = (x)) return code_; } while (0)
}  // namespace

// boxes: the four cards' shared memory by card number, zeroed, each with its 16 bytes of `arrived` first.
extern "C" int v41wires_new(void* const* boxes, int self, void** made) {
  if (!boxes || self < 0 || self >= Cards || !made) return cudaErrorInvalidValue;
  auto* w = new (std::nothrow) Wires{};
  if (!w) return cudaErrorMemoryAllocation;
  w->self = self;
  for (int k = 0; k < Cards; ++k) {
    w->box[k] = static_cast<char*>(boxes[(self + k) % Cards]);
    if (!aligned(w->box[k])) return cudaErrorInvalidValue;
  }
  for (auto& lane : w->lane) TRY(cudaStreamCreateWithFlags(&lane, cudaStreamNonBlocking));
  TRY(cudaEventCreateWithFlags(&w->ready, cudaEventDisableTiming));
  for (auto& call : w->sent)
    for (auto& e : call) TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  uint32_t numbers[Numbers];
  for (int i = 0; i < Numbers; ++i) numbers[i] = i;
  TRY(cudaMalloc(reinterpret_cast<void**>(&w->numbers), sizeof numbers));
  TRY(cudaMemcpy(w->numbers, numbers, sizeof numbers, cudaMemcpyHostToDevice));
  *made = w;
  return cudaSuccess;
}

// What the work already on `stream` leaves in from[k - 1] goes to place at[k - 1] of the box of the card k places after this one.
// No bytes: the word alone. The sources must stay as they are until this card's own arrive() of the call or a later one.
extern "C" int v41wires_post(void* made, uint32_t call, const void* const* from, const int64_t* at, const int64_t* bytes, cudaStream_t stream) {
  auto* w = static_cast<Wires*>(made);
  if (!w || !call) return cudaErrorInvalidValue;
  TRY(cudaEventRecord(w->ready, stream));
  for (int k = 1; k < Cards; ++k) {
    cudaStream_t lane = w->lane[k - 1];
    if (bytes[k - 1] < 0 || (bytes[k - 1] && (!from[k - 1] || at[k - 1] < Unit))) return cudaErrorInvalidValue;
#if BREAK != 5
    TRY(cudaStreamWaitEvent(lane, w->ready, 0));
#endif
#if BREAK == 6  // the word before the bytes
    TRY(cudaMemcpyAsync(w->box[k] + 4 * w->self, w->numbers + call % Numbers, 4, cudaMemcpyDeviceToDevice, lane));
#endif
    if (bytes[k - 1])
      TRY(cudaMemcpyAsync(w->box[k] + at[k - 1], from[k - 1], bytes[k - 1] - (BREAK == 2 && k == 2 ? 4096 : 0), cudaMemcpyDeviceToDevice, lane));
#if BREAK != 6
    TRY(cudaMemcpyAsync(w->box[k] + 4 * w->self, w->numbers + call % Numbers, 4, cudaMemcpyDeviceToDevice, lane));
#endif
    TRY(cudaEventRecord(w->sent[call % Ring][k - 1], lane));
  }
  return cudaSuccess;
}

// After this, on `stream`: the three peers' bytes of the call lie in this card's box, and its own have left.
extern "C" int v41wires_arrive(void* made, uint32_t call, int64_t limit, uint32_t* status, cudaStream_t stream) {
  auto* w = static_cast<Wires*>(made);
  if (!w || !call || limit <= 0 || !status) return cudaErrorInvalidValue;
#if BREAK != 4
  arrive<<<1, 1, 0, stream>>>(reinterpret_cast<const Word*>(w->box[0]), w->self, call, limit, status);
  TRY(cudaGetLastError());
#endif
  for (cudaEvent_t e : w->sent[call % Ring]) TRY(cudaStreamWaitEvent(stream, e, 0));
  return cudaSuccess;
}

// The finished rows of this card's quarter of a sum of FP16 [rows, 5120]. own: its own partial numbers of them; arrived: at which
// places of its box the three quarters lie, from the card 1, 2, 3 places after it. out may be own.
// order: for each of NCCL's 48 pieces the third card and 4 * the fourth card, as plain card numbers.
extern "C" int v41wires_sum(void* made, const void* own, const int64_t* arrived, void* out, int rows, int width, const uint8_t* order,
                            cudaStream_t stream) {
  auto* w = static_cast<Wires*>(made);
  if (!w || !aligned(own) || !aligned(out) || width != (rows + 3) / 4 || rows <= 3 * width) return cudaErrorInvalidValue;
  const int64_t n = int64_t{rows} * 5120, channel = (n + 49151) / 49152 * 4096, tail = n - 11 * channel;
  if (tail / 4 < Tile / 2 || channel < tail) return cudaErrorInvalidValue;
  Sum a{};
  a.in[0] = static_cast<const char*>(own);
  for (int k = 1; k < Cards; ++k) {
    a.in[k] = w->box[0] + arrived[k - 1];
    if (arrived[k - 1] < Unit || !aligned(a.in[k])) return cudaErrorInvalidValue;
  }
  a.out = static_cast<char*>(out);
  for (int i = 0; i < 48; ++i) {
    const int third = order[i] & 3, fourth = order[i] >> 2;
    if (fourth > 3 || third == fourth) return cudaErrorInvalidValue;
    a.order[i / 16] |= static_cast<uint64_t>(((third - w->self) & 3) | ((fourth - w->self) & 3) << 2) << (4 * (i % 16));
  }
  a.bytes = (w->self == Cards - 1 ? rows - 3 * width : width) * 10240;
  a.first = int64_t{w->self} * width * 5120, a.channel = channel / 4, a.tail = tail / 4;
  add_quarters<<<Blocks, Threads, 0, stream>>>(a);
  return cudaGetLastError();
}

#ifdef ADDRESSES
// On the CPU: every byte place of the sum's launch at every row count and on every card lies inside its quarter, each is met once, and
// each takes the order of the piece NCCL cuts it into.
#include <cstdio>
#include <vector>
int main() {
  long places = 0;
  for (int rows = 820; rows <= 4096; ++rows)
    for (int self = 0; self < Cards; ++self) {
      const int width = (rows + 3) / 4;
      const int64_t n = int64_t{rows} * 5120, channel = (n + 49151) / 49152 * 4096, tail = n - 11 * channel;
      if (tail / 4 < Tile / 2 || channel < tail || channel % 4 || tail % 4) { printf("rows %d refused by the launcher\n", rows); continue; }
      Sum a{};
      a.bytes = (self == Cards - 1 ? rows - 3 * width : width) * 10240, a.first = int64_t{self} * width * 5120, a.channel = channel / 4, a.tail = tail / 4;
      std::vector<unsigned char> met(a.bytes / Unit, 0);
      for (int block = 0; block < Blocks; ++block)
        for (int u = block; u < (a.bytes + Tile - 1) / Tile; u += Blocks) {
          const Pieces p = pieces_of(a, u);
          for (int s = 0; s < Steps; ++s)
            for (int t = 0; t < Threads; ++t) {
              const int at = place(u, s, t);
              if (at >= a.bytes) continue;
              if (at < 0 || at + Unit > a.bytes || at % Unit || met[at / Unit]++) { printf("BAD place rows %d card %d byte %d\n", rows, self, at); return 1; }
              const int64_t e = a.first + at / 2;
              for (int64_t x : {e, e + Unit / 2 - 1}) {
                const int64_t piece = x < 44 * a.channel ? x / a.channel : 44 + (x - 44 * a.channel) / a.tail;
                if (piece > 47 || piece != ((at - u * Tile) / 2 < p.cut ? p.here : p.after)) { printf("BAD piece rows %d card %d number %ld\n", rows, self, long(x)); return 1; }
              }
              ++places;
            }
        }
      for (auto m : met) if (m != 1) { printf("BAD: a place is not met, rows %d card %d\n", rows, self); return 1; }
    }
  printf("rows 820 to 4096, four cards: %ld places of 16 bytes, each inside its quarter, met once, in NCCL's piece\n", places);
}
#endif
