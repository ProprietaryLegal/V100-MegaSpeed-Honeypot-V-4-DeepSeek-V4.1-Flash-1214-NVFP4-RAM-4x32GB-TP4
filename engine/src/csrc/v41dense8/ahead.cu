// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Weights that the launch after the next one will read, brought into the card's second cache while a launch runs that waits for its own work and not
// for the memory. Nothing is computed and nothing is written: the launch may run at any time or not at all, and no word of the round changes.
//
// A cache line has four sectors of 32 bytes. Either a thread asks for one word of a sector (ld.global.cg: into the second cache, not the first; the words
// are used, or the compiler leaves the loads out), or it only asks that the sector be brought (prefetch.L2, for which nothing comes back).
#include <cuda_runtime.h>

#include <cstdint>

namespace {
constexpr int Sector = 32, Deep = 8;  // a thread's loads on their way

template <bool Load>
__global__ void ahead(const char* from, int sectors, uint32_t* sink) {
  const int threads = blockDim.x * gridDim.x, own = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t all = 0;
#pragma unroll 1
  for (int at = own; at < sectors;) {
    uint32_t got[Deep] = {};
#pragma unroll
    for (int i = 0; i < Deep; ++i, at += threads)
      if (at < sectors) {
        const char* const p = from + int64_t(at) * Sector;
        if constexpr (Load) got[i] = __ldcg(reinterpret_cast<const uint32_t*>(p));
        else asm volatile("prefetch.global.L2 [%0];" : : "l"(p));
      }
#pragma unroll
    for (int i = 0; Load && i < Deep; ++i) all ^= got[i];
  }
  if (Load && sink) sink[threadIdx.x] = all;  // nobody gives a sink; the compiler does not know it
}
}  // namespace

// The first `bytes` of `from` by `blocks` blocks of `warps` warps. Returns the runtime's error.
extern "C" int ahead_launch(const void* from, long long bytes, int blocks, int warps, int load, cudaStream_t stream) {
  if (!from || reinterpret_cast<uintptr_t>(from) % 32 || bytes <= 0 || bytes > 64ll << 20 || blocks < 1 || blocks > 1024 || warps < 1 || warps > 16) return cudaErrorInvalidValue;
  const char* const p = static_cast<const char*>(from);
  if (load) ahead<true><<<blocks, 32 * warps, 0, stream>>>(p, int(bytes / Sector), nullptr);
  else ahead<false><<<blocks, 32 * warps, 0, stream>>>(p, int(bytes / Sector), nullptr);
  return cudaGetLastError();
}
