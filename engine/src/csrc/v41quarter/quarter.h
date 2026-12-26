// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_RAM_QUARTERS: where the planes of wq_a and wkv (Q8, 5,120 inputs, tiles of 32 columns) lie when every card holds only the quarter
// that a round's six rows read there: 14 of the 56 tiles, wq_a's forty first, then wkv's sixteen (the division of v41split.so and v41wide6.so).
// One rule for the kernel, the check on the processor and the bytes a quarter has.
#pragma once
#include <cstddef>
#ifdef __CUDACC__
#define QUARTER_HD __host__ __device__ __forceinline__
#else
#define QUARTER_HD inline
#endif
#ifndef QUARTER_BREAK  // the test builds: 1 the next card's tiles, 2 the scales a tile off, 3 a block's last words left out, 4 wkv forty tiles behind its place
#define QUARTER_BREAK 0
#endif

namespace quarter {
constexpr int Cards = 4, Tiles = 56, Own = Tiles / Cards, Query = 40, Groups = 5120 / 128;
constexpr int CodeWords = Groups * 256, ScaleWords = Groups * 32;     // of a tile, in words of 16 bytes
constexpr int Wide = 256, Deep = 5, Part = Wide * Deep;                // a block's threads, the words of each, and together
constexpr int CodeBlocks = CodeWords / Part, Blocks = CodeBlocks + ScaleWords / Part;  // of a tile
constexpr size_t OwnWords = size_t(Own) * (CodeWords + ScaleWords);   // of a layer on one card: its codes, then its scales
static_assert(CodeWords % Part == 0 && ScaleWords % Part == 0 && Blocks == 9);

struct Way {
  int card;     // whose quarter
  size_t from;  // in it
  int matrix;   // 0 wq_a, 1 wkv
  bool scale;
  size_t to;  // in that plane
};
QUARTER_HD Way way(int tile, int block, int thread, int row) {
  const bool scale = block >= CodeBlocks;
  const int words = scale ? ScaleWords : CodeWords, at = (scale ? block - CodeBlocks : block) * Part + row * Wide + thread;
  const int matrix = tile >= Query, local = tile % Own;
  const int card = (tile / Own + (QUARTER_BREAK == 1)) % Cards;
  const size_t from = (scale ? size_t(Own) * CodeWords : 0) + size_t(QUARTER_BREAK == 2 && scale ? (local + 1) % Own : local) * words + at;
  return {card, from, matrix, scale, size_t(matrix && QUARTER_BREAK != 4 ? tile - Query : tile) * words + at};
}
constexpr int Rows = QUARTER_BREAK == 3 ? Deep - 1 : Deep;
}  // namespace quarter
