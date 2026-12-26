// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_RAM_READ_AHEAD: blocks that read the next launch's weights while the launch they belong to leaves the card's memory alone.
//
// A round waits for sums: the attention reads 1.4 MB in 18 us, the split 2.6 in 12. The launch behind it then reads 6 to 8 MB. What these blocks have
// read lies in the second cache (6 MB for the whole card) and the next launch finds it there. They stand on units that the launch has no block for, give
// nothing to anybody and nobody waits for them but the launch's end. A read whose value is not used is not there: ptxas takes it out (the trial of
// 2026-12-23 had an empty kernel). So the values are added up, and a store that never happens hangs on the sum.
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

namespace ahead {
constexpr int Sector = 32, Most = 6;  // what the memory fills at once; the pieces of a matrix, or of two
struct Plan {
  const char* from[Most];
  int sectors[Most];
  int count, blocks;  // 0 blocks: nothing is read
  int64_t after;      // clocks that a block waits before it reads: until the launch has its own words from memory
  unsigned* nowhere;  // where the store that never happens would go
};
// Block `block` of plan.blocks, every thread of it.
__device__ __forceinline__ void read(const Plan& a, int block) {
  const int all = a.blocks * blockDim.x;
  int i = block * blockDim.x + threadIdx.x;
  unsigned seen = 0;
  if (a.after)
    for (const int64_t began = clock64(); clock64() - began < a.after;) {
    }
#pragma unroll 1
  for (int s = 0; s < a.count; ++s) {
    const char* p = a.from[s];
    const int n = a.sectors[s];
#pragma unroll 4
    for (; i < n; i += all) seen += *reinterpret_cast<const unsigned*>(p + int64_t{i} * Sector);
    i -= n;
  }
  if (seen == 0x9e3779b9u && a.count < 0) *a.nowhere = seen;
}
}  // namespace ahead
