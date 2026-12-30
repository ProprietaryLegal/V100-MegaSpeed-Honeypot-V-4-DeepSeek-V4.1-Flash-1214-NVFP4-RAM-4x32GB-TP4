// SPDX-License-Identifier: Apache-2.0
// card.h for a CPU run.
// Runs a kernel's own text on the CPU, for its logic and its waits, not for speed and not for the card's memory order.
// A card has `slots` workers; a worker is an OS thread and runs one block at a time to its end, so a block that waits
// keeps its slot. A block's threads are fibers with real barriers and warp operations; a barrier that not all threads
// reach, or a warp operation that lanes reach at different lines, ends the run with a message. __shared__ is one per
// worker. Atomics and the mail between cards are the host's.
#pragma once
#include "../../v41_wait.h"
#include <ucontext.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __noinline__ __attribute__((noinline))
#define __launch_bounds__(...)
#define __grid_constant__
#define __shared__ static thread_local
#define __align__(n) __attribute__((aligned(n)))
#define __restrict__

struct int2 { int x, y; };
struct alignas(8) uint2 { unsigned x, y; };
struct float2 { float x, y; };
inline int2 make_int2(int x, int y) { return {x, y}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
struct half { _Float16 v; };
using __half = half;
struct half2 { half x, y; };
inline uint16_t __half_as_ushort(half h) { uint16_t u; std::memcpy(&u, &h, 2); return u; }
inline half __ushort_as_half(uint16_t u) { half h; std::memcpy(&h, &u, 2); return h; }
inline half2 __halves2half2(half a, half b) { return {a, b}; }
inline float __half2float(half h) { return h.v; }
inline half __float2half_rn(float f) { return {static_cast<_Float16>(f)}; }
inline float2 __half22float2(half2 h) { return {float(h.x.v), float(h.y.v)}; }
inline half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
using std::max;
using std::min;
inline int __popc(unsigned v) { return __builtin_popcount(v); }

namespace cpu {
struct Index { unsigned x; };
[[noreturn]] inline void die(const char* what, int line) {
  std::printf("RESULT FAIL %s, line %d\n", what, line), std::fflush(stdout), std::_Exit(1);
}
constexpr size_t Stack = 96 << 10;
struct Warp { uint64_t value[2][32]; int came = 0, turn = 0, line = 0; };
struct Block {
  ucontext_t home;
  std::vector<ucontext_t> fiber;
  std::vector<char> stack, done;
  std::vector<Warp> warp;
  std::function<void()> body;
  int threads = 0, came = 0, turn = 0, line = 0, live = 0, now = 0;
  long long moved = 0;
};
inline thread_local Block block;
}  // namespace cpu
inline thread_local cpu::Index threadIdx, blockIdx, gridDim;

namespace cpu {
inline void yield() {
  Block& b = block;
  const int me = b.now;
  swapcontext(&b.fiber[me], &b.home);
  threadIdx.x = me;
}
inline void barrier(int line) {
  Block& b = block;
  if (b.came && b.line != line) die("threads of a block meet at two different barriers", line);
  b.line = line;
  ++b.moved;
  if (++b.came == b.threads) { b.came = 0, ++b.turn; return; }
  for (const int turn = b.turn; b.turn == turn;) yield();
}
inline const uint64_t* meet(uint64_t v, int line) {
  Block& b = block;
  Warp& w = b.warp[threadIdx.x / 32];
  if (w.came && w.line != line) die("lanes of a warp meet at two different operations", line);
  w.line = line;
  ++b.moved;
  const int turn = w.turn;
  w.value[turn & 1][threadIdx.x % 32] = v;
  if (++w.came == 32) { w.came = 0, ++w.turn; return w.value[turn & 1]; }
  while (w.turn == turn) yield();
  return w.value[turn & 1];
}
inline void enter() {
  Block& b = block;
  b.body();
  b.done[b.now] = 1, --b.live, ++b.moved;
}
inline void run(int index, int threads, const std::function<void()>& body) {
  Block& b = block;
  b.body = body, b.threads = b.live = threads, b.came = 0;
  b.fiber.resize(threads), b.stack.resize(threads * Stack), b.done.assign(threads, 0), b.warp.assign(threads / 32, {});
  blockIdx.x = index;
  for (int t = 0; t < threads; ++t) {
    getcontext(&b.fiber[t]);
    b.fiber[t].uc_stack.ss_sp = b.stack.data() + t * Stack, b.fiber[t].uc_stack.ss_size = Stack, b.fiber[t].uc_link = &b.home;
    makecontext(&b.fiber[t], enter, 0);
  }
  while (b.live) {
    const long long before = b.moved;
    for (int t = 0; t < threads; ++t)
      if (!b.done[t]) b.now = threadIdx.x = t, swapcontext(&b.home, &b.fiber[t]);
    if (b.live && b.moved == before) die("a block's threads wait for ones that have left or are elsewhere", b.line);
  }
}
struct Card { int slots, skew; };
inline thread_local Card card{8, 0};  // of the OS thread that launches
inline void launch(int blocks, int threads, const std::function<void()>& body) {
  std::atomic<int> next{0};
  std::vector<std::thread> workers;
  static std::atomic<unsigned> seed{1223};
  const int skew = card.skew;
  for (int w = 0; w < card.slots; ++w)
    workers.emplace_back([&, w] {
      std::minstd_rand rng(seed++);
      for (int i; (i = next++) < blocks;) {
        if (skew) std::this_thread::sleep_for(std::chrono::microseconds(rng() % skew));
        gridDim.x = blocks, run(i, threads, body);
      }
    });
  for (auto& w : workers) w.join();
}
}  // namespace cpu
#define __syncthreads() cpu::barrier(__LINE__)
#define __syncwarp() (void)cpu::meet(0, __LINE__)
template <typename T> inline uint64_t cpu_bits(T v) { static_assert(sizeof v == 4); uint32_t u; std::memcpy(&u, &v, 4); return u; }
template <typename T> inline T cpu_from(uint64_t b) { const uint32_t u = uint32_t(b); T v; std::memcpy(&v, &u, 4); return v; }
#define __shfl_xor_sync(mask, v, k) cpu_from<decltype(v)>(cpu::meet(cpu_bits(v), __LINE__)[(threadIdx.x & 31) ^ (k)])
template <typename T> inline T atomicAdd(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }

using cudaStream_t = void*;
using cudaError_t = int;
inline int cudaMemset(void* p, int v, size_t n) { return std::memset(p, v, n), 0; }
inline int cudaGetLastError() { return 0; }
inline int cudaDeviceSynchronize() { return 0; }

struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
template <typename T> inline T __ldg(const T* p) { return *p; }
template <typename T> inline T __ldcg(const T* p) { return *p; }
inline float __uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
inline float __int_as_float(int u) { float f; std::memcpy(&f, &u, 4); return f; }
inline unsigned __float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
inline int __float_as_int(float f) { int u; std::memcpy(&u, &f, 4); return u; }
inline int __float2int_rn(float f) { return int(std::nearbyintf(f)); }
inline void __threadfence() { std::atomic_thread_fence(std::memory_order_seq_cst); }
constexpr int cudaSuccess = 0, cudaErrorInvalidValue = 1;
// A look at another card or block: let the others run; two minutes without an answer end the test.
inline long long now() { return 0; }
inline void look(long long) {
  static thread_local long long looks = 0;
  static thread_local std::chrono::steady_clock::time_point since;
  if (!looks++) since = std::chrono::steady_clock::now();
  if (looks % 64 == 0) {
    std::this_thread::yield();
    if (std::chrono::steady_clock::now() - since > std::chrono::minutes(2)) cpu::die("a card waits for ever", 0);
  }
  if (looks > 4096) looks = 0;
}
inline std::atomic_ref<unsigned> cpu_word(const unsigned& w) { return std::atomic_ref<unsigned>(const_cast<unsigned&>(w)); }
inline void put_packet(uint4* to, uint4 v) { cpu_word(to->w).store(v.w), cpu_word(to->z).store(v.z), cpu_word(to->y).store(v.y), cpu_word(to->x).store(v.x); }
inline uint4 get_packet(const uint4* from) { return {cpu_word(from->x).load(), cpu_word(from->y).load(), cpu_word(from->z).load(), cpu_word(from->w).load()}; }
inline int dot4(uint32_t nibbles, int e, int sum) {
  for (int i = 0; i < 4; ++i) sum += int(int8_t(nibbles >> 8 * i)) * int(int8_t(uint32_t(e) >> 8 * i));
  return sum;
}
// From gather(): the same wait.
inline void look(long long since, uint4*, uint4) { look(since); }
