// SPDX-License-Identifier: Apache-2.0
// The four cards of one board trade anything, through a box of 8 MiB a card. In NCCL's place (v41_board.py).
//
//   gather:  every card holds as many bytes, and gets all four cards' behind one another.
//   trade:   card a holds a part for each card b; b gets the four parts meant for it.
//   scatter: a trade of partial sums whose four parts are added as they come, FP16, in the order NCCL adds them.
//   collect: a gather where the last card may hold less.
//
// One kernel does all four. A block owns every `blocks`-th piece of 16 KB of the message. It sends a piece: stores its bytes into the three
// peers' boxes, meets, fences, raises its number there. Then, piece by piece, it sends the next one, waits for the three peers' numbers of
// this one and reads their pieces: the links carry one piece while the card waits for and reads the one before. For each peer it has four
// places, used in turn, and no word has to go back: a peer sends piece t only after it has read this card's t - 2. When this card sends
// piece t, the peers' t - 2 has come, so its own t - 4, which lay where t goes, has been read. With three places it would not be
// (all orders of three cards' steps were tried).
// Few large pieces, for a card carries out the fences of all its blocks one after another. MEASURED (four V100, us, NCCL's time
// beside it): 10 MB a card 379 (324), 1 MB 46 (67), inside a graph 164 KB 12 (25), 16 KB 8 (14). 20 blocks: 425 at 10 MB; 80 of 4 KB: 1,366.
//
// The numbers count on over all calls, one count a block, and live on the card. So a call can stand in a CUDA graph. The cards must
// make the same calls in the same order; the host orders the streams (v41board_* below).
//
// All blocks of a launch must be on the card at once, for each waits for its three partners: at most 40, one on every second unit.
// No wait is endless: a block that has waited `limit` cycles writes its number to the host's status word and leaves; the host raises.
// What a peer writes is read past the L1 cache, which does not know of it: the same place is read more than once in a launch.
//
// NCCL's order (NCCL 2.27.5, four cards, two links a pair): n numbers lie in up to twelve channels of one length, the last takes what is
// left; a channel of c numbers is cut in four pieces of ceil(c / 32) * 8, the last one shorter; each of the 48 pieces has one order
// ((a + b) + c) + d. How long and how many the channels are goes by n: v41_board.py says it.
//
// Everything that depends on the card's number is rotated by the caller: index k means the card k places after this one.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <new>

#ifndef BREAK  // 1 to 9: builds that must fail the test
#define BREAK 0
#endif
#ifndef PIECE  // trial builds (SHAPE in build.sh): another size of a piece, number of blocks, threads a block
#define PIECE 16384
#define BLOCKS 40
#define THREADS 512
#endif

namespace {
constexpr int Cards = 4, Peers = Cards - 1, Banks = 4, Blocks = BLOCKS, Threads = THREADS, Piece = PIECE;
constexpr int Channels = 12, Pieces = 4 * Channels;

struct Word { uint32_t a, b, c, d; };
struct Box {
  Word came[Blocks];      // came[b], word s: number of the last piece that card s has put here for block b
  uint32_t turn[Blocks];  // this card's own: how many pieces block b has traded
  alignas(4096) char data[Peers][Banks][Blocks][Piece];  // [k - 1]: from the card k places after this one
};
static_assert(sizeof(Box) <= 8 << 20 && Piece % (16 * Threads) == 0);

enum class Kind { Same, Parts, Sum };  // one source for all peers; one for each; one for each, and the four are added

struct Args {
  const char* in[Cards];     // [k]: what the card k places after this one gets from here
  char* out[Cards];          // [k]: where that card's bytes go; for a sum only [0]
  int64_t send[Cards], take[Cards];  // bytes
  char* put[Cards];          // [k]: this card's places in card k's box
  char* flag[Cards];         // [k]: this card's word of card k's came[0]
  Box* box;
  int64_t limit;             // cycles
  uint32_t* status;          // pinned host memory
  int pieces, blocks, self, last;  // last: of a sum, the last channel
  uint32_t numbers, first, channel;  // of a sum: all, where this card's part begins, a channel's
  uint64_t order[3];         // 48 pieces x 4 bits: third card, fourth card (rotated)
};

template <int Unit> struct Part;
template <> struct Part<16> { using T = Word; };
template <> struct Part<4> { using T = uint32_t; };
template <> struct Part<1> { using T = uint8_t; };

__device__ __forceinline__ void get(Word& w, const char* p) {
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
}
template <class T> __device__ __forceinline__ void get(T& w, const char* p) { w = *reinterpret_cast<const T*>(p); }
// Past the L1 cache: another card writes these while the kernel runs.
__device__ __forceinline__ void fresh(Word& w, const char* p) {
#if BREAK == 7
  get(w, p);
#else
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p));
#endif
}
template <class T> __device__ __forceinline__ void fresh(T& w, const char* p) { w = *reinterpret_cast<const volatile T*>(p); }
__device__ __forceinline__ void store(char* p, const Word& w) {
  asm volatile("st.global.v4.u32 [%4], {%0,%1,%2,%3};" ::"r"(w.a), "r"(w.b), "r"(w.c), "r"(w.d), "l"(p) : "memory");
}
template <class T> __device__ __forceinline__ void store(char* p, const T& w) { *reinterpret_cast<volatile T*>(p) = w; }
__device__ __forceinline__ void raise(char* p, uint32_t number) {
  asm volatile("st.volatile.global.u32 [%1], %0;" ::"r"(number), "l"(p) : "memory");
}
// The cards take these fences one after another, about 0.24 us each for all blocks together (measured): so one for each piece sent, and none
// after a wait, where a load that acquires says the same: what follows it is read after it.
__device__ __forceinline__ void fence() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }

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

// -- where things lie, also for the test on the CPU
__host__ __device__ __forceinline__ int64_t place(int piece, int step, int thread, int unit) {
  return int64_t{piece} * Piece + step * Threads * unit + thread * unit;
}
__host__ __device__ __forceinline__ int slot(uint32_t turn, int block, int step, int thread, int unit) {
#if BREAK == 2
  turn = 0;
#endif
  return ((turn & (BREAK == 9 ? 1 : Banks - 1)) * Blocks + block) * Piece + step * Threads * unit + thread * unit;
}
// Which of NCCL's 48 pieces the number `at` of `numbers` lies in. Eight numbers from a multiple of eight on lie in one.
// Behind the last number lie zeros that fill a unit: they count to the last piece.
__host__ __device__ __forceinline__ int piece_of(uint32_t at, uint32_t numbers, uint32_t channel, int last) {
  at = at < numbers ? at : numbers - 1;
  int c = static_cast<int>(at / channel);
  c = c < last ? c : last;
  const uint32_t begin = c * channel, left = numbers - begin, count = c == last || left < channel ? left : channel;
  return 4 * c + static_cast<int>((at - begin) / ((count + 31) / 32 * 8));
}

__device__ __forceinline__ bool here(uint32_t word, uint32_t turn) { return static_cast<int32_t>(word - turn) >= 0; }
// One thread waits until the other three cards' numbers show `turn`. False: they did not in time.
__device__ __forceinline__ bool wait(const Word* p, uint32_t turn, int self, int64_t until) {
  while (true) {
    Word w;
#if BREAK == 7  // with plain loads of the pieces: what the L1 cache still holds of an earlier piece is taken for this one
    asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p) : "memory");
#else
    asm volatile("ld.acquire.sys.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(w.a), "=r"(w.b), "=r"(w.c), "=r"(w.d) : "l"(p) : "memory");
#endif
    if ((self == 0 || here(w.a, turn)) && (self == 1 || here(w.b, turn)) && (self == 2 || here(w.c, turn)) &&
        (self == 3 || BREAK == 4 || here(w.d, turn)))
      return true;
    if (clock64() > until) return false;
  }
}

// Piece `piece` of what this card gives goes into the three peers' boxes, then its number `turn`. The whole block.
template <Kind K, int Unit>
__device__ __forceinline__ void send(const Args& a, int piece, uint32_t turn, int block, int tid) {
  using T = typename Part<Unit>::T;
#if BREAK == 3
  if (tid == 0) for (int k = 1; k < Cards; ++k) raise(a.flag[k] + block * int{sizeof(Word)}, turn);
#endif
  for (int s = 0; s < Piece / (Threads * Unit); ++s) {
    const int64_t at = place(piece, s, tid, Unit);
    const int to = slot(turn, block, s, tid, Unit);
    if constexpr (K == Kind::Same) {
      if (at < a.send[0]) {
        T w;
        get(w, a.in[0] + at);
#pragma unroll
        for (int k = 1; k < Cards; ++k) store(a.put[k] + to, w);
        if (a.out[0] != a.in[0]) store(a.out[0] + at, w);
      }
    } else {
#pragma unroll
      for (int k = 1; k < Cards; ++k)
        if (at < a.send[k]) {
          T w;
          get(w, a.in[k] + at);
          store(a.put[k] + to, w);
        }
    }
  }
  __syncthreads();
  if (tid == 0) {
    fence();  // once a block, after its barrier
#if BREAK != 3
#pragma unroll
    for (int k = 1; k < Cards; ++k) raise(a.flag[k] + block * int{sizeof(Word)}, turn);
#endif
  }
}
// The peers' pieces `piece` leave this card's box for where they belong, or are added.
template <Kind K, int Unit>
__device__ __forceinline__ void take(const Args& a, int piece, uint32_t turn, int block, int tid) {
  using T = typename Part<Unit>::T;
  for (int s = 0; s < Piece / (Threads * Unit); ++s) {
    const int64_t at = place(piece, s, tid, Unit);
    const int from = slot(turn, block, s, tid, Unit);
    if constexpr (K == Kind::Sum) {
      if (at < a.take[0] - (BREAK == 5 ? Unit : 0)) {
        Word w[Cards];
        get(w[0], a.in[0] + at);
#pragma unroll
        for (int k = 1; k < Cards; ++k) fresh(w[k], a.box->data[k - 1][0][0] + from);
        const int p = piece_of(a.first + static_cast<uint32_t>(at / 2), a.numbers, a.channel, a.last);
        const uint64_t o = p < 16 ? a.order[0] : p < 32 ? a.order[1] : a.order[2];
        store(a.out[0] + at, sum(w[0], w[1], w[2], w[3], static_cast<int>(o >> (4 * (p & 15))) & 15));
      }
    } else {
      if (K == Kind::Parts && at < a.take[0] && a.out[0] != a.in[0]) {
        T w;
        get(w, a.in[0] + at);
        store(a.out[0] + at, w);
      }
#pragma unroll
      for (int k = 1; k < Cards; ++k)
        if (at < a.take[k] - (BREAK == 5 ? Unit : 0)) {
          T w;
          fresh(w, a.box->data[(BREAK == 6 ? 1 : k) - 1][0][0] + from);
          store(a.out[k] + at, w);
        }
    }
  }
}

template <Kind K, int Unit>
__global__ void trade(const Args a) {
  const int tid = threadIdx.x, block = blockIdx.x;
  const int64_t until = clock64() + a.limit;
  __shared__ uint32_t before;
  __shared__ int late;
  if (tid == 0) before = BREAK == 8 ? 0 : *const_cast<const volatile uint32_t*>(a.box->turn + block);
  __syncthreads();
  uint32_t turn = before;
  send<K, Unit>(a, block, turn + 1, block, tid);
  for (int piece = block; piece < a.pieces; piece += a.blocks) {
    ++turn;
    if (piece + a.blocks < a.pieces) send<K, Unit>(a, piece + a.blocks, turn + 1, block, tid);
    if (tid == 0) {
      late = !wait(a.box->came + block, turn, a.self, until);
      if (late) raise(reinterpret_cast<char*>(a.status), turn);
    }
    __syncthreads();
    if (late) return;
    take<K, Unit>(a, piece, turn, block, tid);
    __syncthreads();  // everyone has read `late` and these places before thread 0 goes on
  }
  if (tid == 0) a.box->turn[block] = turn;
}

struct Board {
  Box* box[Cards];  // by card number
  int self;
  struct Last { cudaEvent_t event; cudaStream_t stream; unsigned long long graph; bool used; } last[2];  // outside graphs, and in the one being captured
};
struct Limit { int64_t cycles; uint32_t* status; };

#define TRY(x) do { if (const cudaError_t code_ = (x)) return code_; } while (0)
bool aligned(const void* p, int64_t n) { return (reinterpret_cast<uintptr_t>(p) | static_cast<uintptr_t>(n)) % 16 == 0; }
bool words(const void* p, int64_t n) { return (reinterpret_cast<uintptr_t>(p) | static_cast<uintptr_t>(n)) % 4 == 0; }

// in, out, send, take are by card number here; `most` is the most bytes that go from any card to any card, the same on all four.
int fill(Args& a, const Board* b, const void* const* in, const int64_t* send, void* const* out, const int64_t* take, int64_t most, Limit l) {
  if (!b || l.cycles <= 0 || !l.status || most <= 0 || most > int64_t{1} << 31) return cudaErrorInvalidValue;
  for (int k = 0; k < Cards; ++k) {
    const int card = (b->self + k) % Cards;
    if (send[card] < 0 || take[card] < 0 || send[card] > most || take[card] > most || (send[card] && !in[card])) return cudaErrorInvalidValue;
    a.in[k] = static_cast<const char*>(in[card]), a.send[k] = send[card];
    a.out[k] = static_cast<char*>(out[card]), a.take[k] = take[card];
    if (k) a.put[k] = b->box[card]->data[Cards - k - 1][0][0];
    a.flag[k] = reinterpret_cast<char*>(b->box[card]->came) + 4 * b->self;
  }
  a.box = b->box[b->self], a.self = b->self, a.limit = l.cycles, a.status = l.status;
  a.pieces = static_cast<int>((most + Piece - 1) / Piece);
  a.blocks = a.pieces < Blocks ? a.pieces : Blocks;
  return cudaSuccess;
}
// Two streams' calls would meet in the box: what was called before on the other stream ends first, also between two streams of one graph.
// A replay is not seen here: whoever replays a graph and calls from another stream orders the two, as with NCCL.
template <Kind K>
int launch(Board* b, const Args& a, cudaStream_t stream) {
  cudaStreamCaptureStatus capture;
  unsigned long long graph = 0;
  TRY(cudaStreamGetCaptureInfo(stream, &capture, &graph));
  const bool captures = capture != cudaStreamCaptureStatusNone;
  Board::Last& last = b->last[captures];
  if (!captures) graph = 0;
  if (last.used && last.graph == graph && last.stream != stream) {
    TRY(cudaEventRecord(last.event, last.stream));
    TRY(cudaStreamWaitEvent(stream, last.event, 0));
  }
  last.used = true, last.graph = graph, last.stream = stream;
  bool w16 = true, w4 = true;
  for (int k = 0; k < Cards; ++k) {
    w16 = w16 && aligned(a.in[k], a.send[k]) && aligned(a.out[k], a.take[k]);
    w4 = w4 && words(a.in[k], a.send[k]) && words(a.out[k], a.take[k]);
  }
  if constexpr (K == Kind::Sum) {
    if (!w16) return cudaErrorInvalidValue;
    trade<K, 16><<<a.blocks, Threads, 0, stream>>>(a);
  } else if (w16) {
    trade<K, 16><<<a.blocks, Threads, 0, stream>>>(a);
  } else if (w4) {
    trade<K, 4><<<a.blocks, Threads, 0, stream>>>(a);
  } else {
    trade<K, 1><<<a.blocks, Threads, 0, stream>>>(a);
  }
  return cudaGetLastError();
}
}  // namespace

extern "C" int64_t v41board_box_bytes() { return sizeof(Box); }
extern "C" void v41board_shape(int* shape) { shape[0] = Piece, shape[1] = Blocks, shape[2] = Banks; }  // for the tests

// boxes: the four cards' shared memory by card number, all zeros.
extern "C" int v41board_new(void* const* boxes, int self, void** made) {
  if (!boxes || self < 0 || self >= Cards || !made) return cudaErrorInvalidValue;
  auto* b = new (std::nothrow) Board{};
  if (!b) return cudaErrorMemoryAllocation;
  for (int c = 0; c < Cards; ++c) {
    b->box[c] = static_cast<Box*>(boxes[c]);
    if (!b->box[c] || reinterpret_cast<uintptr_t>(b->box[c]) % 256) return cudaErrorInvalidValue;
  }
  b->self = self;
  for (auto& last : b->last) TRY(cudaEventCreateWithFlags(&last.event, cudaEventDisableTiming));
  *made = b;
  return cudaSuccess;
}

// limit: cycles after which a waiting block gives up and writes its number to *status (pinned host memory, 0 while all is well).
// `bytes` from every card, one card behind the other in out. in may be this card's own place in out.
extern "C" int v41board_gather(void* board, const void* in, void* out, int64_t bytes, int64_t limit, uint32_t* status, cudaStream_t stream) {
  auto* b = static_cast<Board*>(board);
  if (!in || !out) return cudaErrorInvalidValue;
  const void* from[Cards];
  void* to[Cards];
  int64_t n[Cards];
  for (int c = 0; c < Cards; ++c) from[c] = in, to[c] = static_cast<char*>(out) + c * bytes, n[c] = bytes;
  Args a{};
  TRY(static_cast<cudaError_t>(fill(a, b, from, n, to, n, bytes, {limit, status})));
  return launch<Kind::Same>(b, a, stream);
}

// By card number: send[c] bytes at in[c] go to card c, take[c] bytes come from card c to out[c]; [self]: this card's own part, copied.
extern "C" int v41board_trade(void* board, const void* const* in, const int64_t* send, void* const* out, const int64_t* take, int64_t most,
                              int64_t limit, uint32_t* status, cudaStream_t stream) {
  auto* b = static_cast<Board*>(board);
  Args a{};
  TRY(static_cast<cudaError_t>(fill(a, b, in, send, out, take, most, {limit, status})));
  if (a.send[0] != a.take[0]) return cudaErrorInvalidValue;
  return launch<Kind::Parts>(b, a, stream);
}

// `all` of `bytes`, cut in parts of `part` (the last card's may be short): each card has its own at `own`, which may be its place in all.
extern "C" int v41board_collect(void* board, const void* own, void* all, int64_t bytes, int64_t part, int64_t limit, uint32_t* status, cudaStream_t stream) {
  auto* b = static_cast<Board*>(board);
  if (!b || !own || !all || part <= 0 || bytes <= 3 * part || bytes > 4 * part) return cudaErrorInvalidValue;
  const void* from[Cards];
  void* to[Cards];
  int64_t send[Cards], take[Cards];
  for (int c = 0; c < Cards; ++c) {
    from[c] = own, to[c] = static_cast<char*>(all) + c * part;
    take[c] = c == Cards - 1 ? bytes - 3 * part : part;
  }
  for (int c = 0; c < Cards; ++c) send[c] = take[b->self];
  Args a{};
  TRY(static_cast<cudaError_t>(fill(a, b, from, send, to, take, part, {limit, status})));
  return launch<Kind::Same>(b, a, stream);
}

// x: `size` FP16 in whole units of 16 bytes, this card's partial sums, cut in parts of `part` numbers (a multiple of 8; the last card's may be
// short). Afterwards `own` (which may be x's own part) holds the finished sum of this card's part. The first `numbers` are added as NCCL adds
// that many: `channels` channels of `channel` numbers, the last with what is left; order: for each of the 48 pieces the third card and
// 4 * the fourth card, as plain card numbers.
extern "C" int v41board_scatter(void* board, const void* x, void* own, int64_t size, int64_t part, int64_t numbers, int64_t channel, int channels,
                                const uint8_t* order, int64_t limit, uint32_t* status, cudaStream_t stream) {
  auto* b = static_cast<Board*>(board);
  if (!b || !x || !own || size <= 3 * part || size > 4 * part || part % 8 || size % 8 || size >= int64_t{1} << 30) return cudaErrorInvalidValue;
  if (numbers <= 0 || numbers > size || channel <= 0 || channel % 8 || channel >= int64_t{1} << 30 || channels < 1 || channels > Channels) return cudaErrorInvalidValue;
  const void* from[Cards];
  void* to[Cards];
  int64_t send[Cards], take[Cards];
  for (int c = 0; c < Cards; ++c) {
    from[c] = static_cast<const char*>(x) + 2 * c * part, to[c] = own;
    send[c] = 2 * (c == Cards - 1 ? size - 3 * part : part);
  }
  for (int c = 0; c < Cards; ++c) take[c] = send[b->self];
  Args a{};
  TRY(static_cast<cudaError_t>(fill(a, b, from, send, to, take, 2 * part, {limit, status})));
  for (int i = 0; i < Pieces; ++i) {
    const int third = order[i] & 3, fourth = order[i] >> 2;
    if (fourth > 3 || third == fourth) return cudaErrorInvalidValue;
    a.order[i / 16] |= static_cast<uint64_t>(((third - b->self) & 3) | ((fourth - b->self) & 3) << 2) << (4 * (i % 16));
  }
  a.numbers = static_cast<uint32_t>(numbers), a.first = static_cast<uint32_t>(b->self * part);
  a.channel = static_cast<uint32_t>(channel), a.last = channels - 1;
  return launch<Kind::Sum>(b, a, stream);
}

#ifdef ADDRESSES
#include "addresses.h"
#endif
