// SPDX-License-Identifier: Apache-2.0
// Runs a CUDA kernel's own source on the CPU: every thread of a block a fiber, one block at a time. What it is for: every address the kernel forms
// is really used, on heap buffers of the exact size under AddressSanitizer and UBSan (bounds, alignment), and the numbers can be compared.
// Lanes and warps run in a drawn order between two meetings, so what depends on an order that the kernel does not enforce shows as another number.
// Not modelled: time, the caches, the sub-cores, and the rounding inside one tensor-core step (here: exact sum of the four products and the old value, rounded once).
#pragma once
#define SIM 1
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <vector>

#define __global__ static
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))

struct alignas(16) uint4 { unsigned x, y, z, w; };
struct alignas(16) int4 { int x, y, z, w; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8) uint2 { unsigned x, y; };
struct alignas(8) int2 { int x, y; };
struct alignas(8) float2 { float x, y; };
struct half { unsigned short bits; };
struct alignas(4) half2 { half x, y; };
struct dim3 { int x, y, z; };
inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
inline uint2 make_uint2(unsigned x, unsigned y) { return {x, y}; }
inline int2 make_int2(int x, int y) { return {x, y}; }
inline float2 make_float2(float x, float y) { return {x, y}; }

inline float f16(half h) { return _cvtsh_ss(h.bits); }
inline half __float2half_rn(float f) { return {static_cast<unsigned short>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT))}; }
inline half __float2half_rz(float f) { return {static_cast<unsigned short>(_cvtss_sh(f, _MM_FROUND_TO_ZERO))}; }
inline float __half2float(half h) { return f16(h); }
inline half __ushort_as_half(unsigned short u) { return {u}; }
inline unsigned short __half_as_ushort(half h) { return h.bits; }
inline half2 __halves2half2(half a, half b) { return {a, b}; }
inline half2 __half2half2(half a) { return {a, a}; }
inline half __low2half(half2 h) { return h.x; }
inline half __high2half(half2 h) { return h.y; }
inline half2 __hmul2(half2 a, half2 b) { return {__float2half_rn(f16(a.x) * f16(b.x)), __float2half_rn(f16(a.y) * f16(b.y))}; }
inline half2 __hadd2(half2 a, half2 b) { return {__float2half_rn(f16(a.x) + f16(b.x)), __float2half_rn(f16(a.y) + f16(b.y))}; }
inline float2 __half22float2(half2 h) { return {f16(h.x), f16(h.y)}; }
inline half2 __floats2half2_rn(float a, float b) { return {__float2half_rn(a), __float2half_rn(b)}; }
inline float __fmaf_rn(float a, float b, float c) { return fmaf(a, b, c); }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fsub_rn(float a, float b) { return a - b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline int __float_as_int(float f) { int i; memcpy(&i, &f, 4); return i; }
inline float __int_as_float(int i) { float f; memcpy(&f, &i, 4); return f; }
template <class T> inline T __ldg(const T* p) { return *p; }
inline int64_t clock64() { return 0; }

namespace sim {
constexpr int MaxThreads = 640, StackBytes = 192 << 10;
enum State { Ready, AtWarp, AtBlock, Done };
// A change of fiber without swapcontext's system call, which took most of a test's time (x86-64, System V: the callee keeps rbx, rbp, r12 to r15).
extern "C" void sim_switch(void** from, void* to);
asm(".text\n.type sim_switch,@function\nsim_switch:\n push %rbp\n push %rbx\n push %r12\n push %r13\n push %r14\n push %r15\n mov %rsp,(%rdi)\n mov %rsi,%rsp\n"
    " pop %r15\n pop %r14\n pop %r13\n pop %r12\n pop %rbx\n pop %rbp\n ret\n.size sim_switch,.-sim_switch\n");
struct Thread { void* at; State state; int ops; };
inline Thread threads[MaxThreads];
inline void* home;
inline int self, count;
inline unsigned char slot[2][MaxThreads][16];
inline std::mt19937 draw(1);
inline std::function<void()> body;
struct Index { int x, y, z; };
struct Tid { struct X { operator int() const { return self; } } x; };
[[noreturn]] inline void fail(const char* why) { fprintf(stderr, "SIM: %s (thread %d)\n", why, self); abort(); }
inline void leave(State s) { const int me = self; threads[me].state = s; sim_switch(&threads[me].at, home); }
inline void entry() { body(); threads[self].state = Done; sim_switch(&threads[self].at, home); }
template <class T> inline void show(T v) {  // hands v to the warp; afterwards `from` reads any lane's
  static_assert(sizeof(T) <= 16);
  memcpy(slot[threads[self].ops & 1][self], &v, sizeof(T));
  leave(AtWarp);
  threads[self].ops++;
}
template <class T> inline T from(int lane) {
  T v;
  memcpy(&v, slot[(threads[self].ops - 1) & 1][(self & ~31) + lane], sizeof(T));
  return v;
}
inline void block(int n) {
  static std::vector<char*> stacks;
  while (static_cast<int>(stacks.size()) < n) stacks.push_back(static_cast<char*>(malloc(StackBytes)));
  count = n;
  for (int i = 0; i < n; i++) {
    void** top = reinterpret_cast<void**>((reinterpret_cast<uintptr_t>(stacks[i]) + StackBytes) & ~uintptr_t{15});
    top[-1] = nullptr, top[-2] = reinterpret_cast<void*>(entry);  // `ret` goes to entry, with the stack as after a call
    for (int r = 3; r <= 8; r++) top[-r] = nullptr;
    threads[i].at = top - 8;
    threads[i].state = Ready;
    threads[i].ops = 0;
  }
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  while (true) {
    std::shuffle(order.begin(), order.end(), draw);
    bool ran = false;
    for (int i : order)
      while (threads[i].state == Ready) { self = i; ran = true; sim_switch(&home, threads[i].at); }
    for (int w = 0; w < n; w += 32) {
      int at = 0, done = 0;
      for (int i = w; i < w + 32; i++) at += threads[i].state == AtWarp, done += threads[i].state == Done;
      if (at && at + done < 32 && !ran) fail("some lanes wait for a warp that waits at the block's barrier");
      if (at && done) fail("a lane has left while its warp still works together");
      if (at == 32) { ran = true; for (int i = w; i < w + 32; i++) threads[i].state = Ready; }
    }
    int at = 0, done = 0;
    for (int i = 0; i < n; i++) at += threads[i].state == AtBlock, done += threads[i].state == Done;
    if (done == n) return;
    if (at && at + done == n) { for (int i = 0; i < n; i++) if (threads[i].state == AtBlock) threads[i].state = Ready; ran = true; }
    if (!ran) fail("nobody can go on");
  }
}
}  // namespace sim
inline sim::Tid threadIdx;
inline sim::Index blockIdx, gridDim;
inline void __syncthreads() { sim::leave(sim::AtBlock); }
inline void __threadfence_system() {}
inline void __syncwarp() { sim::show(0); }
inline bool __any_sync(unsigned, bool v) { sim::show(v); bool r = false; for (int i = 0; i < 32; i++) r |= sim::from<bool>(i); return r; }
#ifndef __constant__
#define __constant__ static constexpr
#endif
template <class T> inline T __shfl_xor_sync(unsigned, T v, int by) { sim::show(v); return sim::from<T>((sim::self & 31) ^ by); }
template <class T> inline T __shfl_sync(unsigned, T v, int lane) { sim::show(v); return sim::from<T>(lane); }
template <class T> inline T __shfl_up_sync(unsigned, T v, int by) { const int l = sim::self & 31; sim::show(v); return sim::from<T>(l >= by ? l - by : l); }
template <class T> inline T __shfl_down_sync(unsigned, T v, int by) { const int l = sim::self & 31; sim::show(v); return sim::from<T>(l + by < 32 ? l + by : l); }
inline unsigned __ballot_sync(unsigned, bool v) { sim::show(v); unsigned r = 0; for (int i = 0; i < 32; i++) r |= unsigned(sim::from<bool>(i)) << i; return r; }
inline bool __all_sync(unsigned m, bool v) { return __ballot_sync(m, v) == 0xffffffffu; }
inline unsigned __match_any_sync(unsigned, int v) { sim::show(v); unsigned r = 0; for (int i = 0; i < 32; i++) r |= unsigned(sim::from<int>(i) == v) << i; return r; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }
inline int __ffs(unsigned v) { return __builtin_ffs(int(v)); }
template <class T> inline T atomicAdd(T* p, T v) { const T old = *p; *p = old + v; return old; }  // threads change places only where they meet
template <class T> inline T atomicMax(T* p, T v) { const T old = *p; *p = old > v ? old : v; return old; }
inline void __threadfence_block() {}
using std::min;
using std::max;

struct Operands { unsigned a, b, c, d; };
// PTX ISA 9.7.15.4.1, m8n8k4: group g of lanes 4 g + 0..3, 16 + 4 g + 0..3.
template <bool ColumnB> inline void sim_mma(float (&v)[8], unsigned a0, unsigned a1, unsigned b0, unsigned b1) {
  sim::show(Operands{a0, a1, b0, b1});
  const int l = sim::self & 31, g = l & 12;
  auto four = [](unsigned x, unsigned y, int i) { return f16({static_cast<unsigned short>((i < 2 ? x : y) >> (16 * (i & 1)))}); };
  for (int i = 0; i < 8; i++) {
    const int row = (l & 1) + (i & 2) + ((l >> 4) << 2), col = (i & 4) + (l & 2) + (i & 1);
    const Operands ra = sim::from<Operands>(g + (row & 3) + ((row >> 2) << 4));
    double sum = v[i];
    for (int k = 0; k < 4; k++) {
      float b;
      if (ColumnB) { const Operands o = sim::from<Operands>(g + (col & 3) + ((col >> 2) << 4)); b = four(o.c, o.d, k); }
      else { const Operands o = sim::from<Operands>(g + k + ((col >> 2) << 4)); b = four(o.c, o.d, col & 3); }
      sum += double(four(ra.a, ra.b, k)) * double(b);
    }
    v[i] = static_cast<float>(sum);
  }
}
inline unsigned sim_prmt(unsigned a, unsigned b, unsigned s) {
  const uint64_t all = (uint64_t{b} << 32) | a;
  unsigned r = 0;
  for (int i = 0; i < 4; i++) {
    const unsigned pick = (s >> (4 * i)) & 15, byte = (all >> (8 * (pick & 7))) & 255;
    r |= (pick & 8 ? (byte & 128 ? 255u : 0u) : byte) << (8 * i);
  }
  return r;
}
inline unsigned __byte_perm(unsigned a, unsigned b, unsigned s) { return sim_prmt(a, b, s & 0x7777u); }
// SAMPLE=n: only the first and last blocks of each direction and n drawn ones, for the largest shapes.
template <class F> std::vector<sim::Index> sim_launch(dim3 grid, int threads, F f) {
  gridDim = {grid.x, grid.y, grid.z};
  sim::body = f;
  std::vector<sim::Index> run;
  if (const char* some = getenv("SAMPLE")) {
    for (int y : {0, grid.y - 1}) for (int x : {0, 1 % grid.x, grid.x - 1}) run.push_back({x, y, 0});
    for (int i = 0; i < atoi(some); i++) run.push_back({int(sim::draw() % grid.x), int(sim::draw() % grid.y), 0});
  } else
    for (int z = 0; z < grid.z; z++) for (int y = 0; y < grid.y; y++) for (int x = 0; x < grid.x; x++) run.push_back({x, y, z});
  for (const auto& b : run) { blockIdx = b; sim::block(threads); }
  return run;
}
