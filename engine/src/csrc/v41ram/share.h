// SPDX-License-Identifier: Apache-2.0
// How the experts that a round's layer misses are divided between the cards and the program. A record has kParts blocks of 32 inner columns. Of each
// missing expert the cards compute the first so many, every card those of its own quarter, which it reads from the store over PCIe; the program
// computes the others. How many: a Table says it by the kind of turn, in quarters of a block for every missing expert. The program learns it
// (learned.h) and sends it with every answer, so that all four cards have the same one for the next ask. The cards divide by it and write into the
// ask what they take; the program leaves out what the ask says and never divides itself.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define V41_SHARE __host__ __device__ __forceinline__ constexpr
#else
#define V41_SHARE constexpr
#endif

namespace v41ram {

constexpr int kParts = 18;    // blocks of 32 inner columns in a record
constexpr int kLearned = 19;  // in place of a fixed number of blocks: as the table says

// Turns are of a kind by the number of experts that are divided, and by whether one of them has more than one row: then the program computes longer
// for the same bytes.
constexpr int kSizes = 6, kKinds = 2 * kSizes;
V41_SHARE int kind_of(int experts, int routes) { return (experts < 5 ? experts - 1 : experts < 7 ? 4 : 5) + (routes > experts ? kSizes : 0); }

struct Table {
  uint8_t quarters[kKinds];  // 0 to 4 * kParts
};

// The blocks of all `experts` together. What is over a whole block counts from three quarters on: a block more costs the cards more than it spares the program.
V41_SHARE int blocks_of_all(int quarters, int experts) { return (quarters * experts + 1) / 4; }
// Of them the expert's that comes after `before` others: whole experts first, then what is left of one. The order: those with the most rows first,
// for a block of theirs spares the program most, and among equals the one that a route names first.
V41_SHARE int blocks_of(int all, int before) {
  const int left = all - before * kParts;
  return left < 0 ? 0 : left > kParts ? kParts : left;
}

}  // namespace v41ram
