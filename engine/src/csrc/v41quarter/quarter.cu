// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_RAM_QUARTERS: one layer's whole planes of wq_a and wkv, put together from the four cards' quarters over NVLink (quarter.h).
// Whoever multiplies by the whole matrices - a prompt, a step of fewer than six rows - launches this right before, on the same stream.
#include <cuda_runtime.h>

#include "quarter.h"

namespace {
struct Args {
  const uint4* box[quarter::Cards];  // the layer's quarter on each card
  uint4* plane[2][2];                // wq_a, wkv: codes, scales
};

__global__ void __launch_bounds__(quarter::Wide) fetch(const __grid_constant__ Args a, int tile0) {
  const int tile = tile0 + blockIdx.x / quarter::Blocks, block = blockIdx.x % quarter::Blocks;
  uint4 word[quarter::Deep];
#pragma unroll
  for (int r = 0; r < quarter::Rows; ++r) {
    const quarter::Way w = quarter::way(tile, block, threadIdx.x, r);
    word[r] = __ldcs(a.box[w.card] + w.from);
  }
#pragma unroll
  for (int r = 0; r < quarter::Rows; ++r) {
    const quarter::Way w = quarter::way(tile, block, threadIdx.x, r);
    a.plane[w.matrix][w.scale][w.to] = word[r];
  }
}
}  // namespace

extern "C" long long quarter_bytes() { return quarter::OwnWords * sizeof(uint4); }
// box: the layer's quarter on each of the four cards. plane: codes and scales of wq_a, codes and scales of wkv. which: 1 wq_a, 2 wkv, 3 both.
extern "C" int quarter_fetch(void* const* box, void* const* plane, int which, cudaStream_t stream) {
  if (which < 1 || which > 3) return cudaErrorInvalidValue;
  Args a{};
  for (int i = 0; i < quarter::Cards; ++i) a.box[i] = static_cast<const uint4*>(box[i]);
  for (int i = 0; i < 4; ++i) a.plane[i / 2][i % 2] = static_cast<uint4*>(plane[i]);
  const int first = which == 2 ? quarter::Query : 0, end = which == 1 ? quarter::Query : quarter::Tiles;
  fetch<<<(end - first) * quarter::Blocks, quarter::Wide, 0, stream>>>(a, first);
  return cudaGetLastError();
}
