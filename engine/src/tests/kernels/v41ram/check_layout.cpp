// SPDX-License-Identifier: Apache-2.0
// Which memory node takes which page of the store: every expert and every thread's part of it has the same share in its own node, no node
// gets more than it has room for, and too little memory is refused.
// g++ -std=c++20 -O2 -march=x86-64-v3 -Wall -Wextra -pthread -Icsrc/v41ram tests/kernels/v41ram/check_layout.cpp csrc/v41ram/store.cpp -o t && ./t
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <exception>

#include "store.h"

using namespace v41ram;

namespace {

void want(bool right, const char* what) {
  if (!right) std::printf("WRONG: %s\n", what), std::exit(1);
}

constexpr size_t kGB = 1'000'000'000;
constexpr int kTile = 20;  // pages of codes of 32 inner columns, the least that a thread takes of gate or up

// One layer in the middle of the store: pages in node 7 (the first half's) by half, and the least and the most of a tile's pages at home.
struct Counted {
  size_t first_half_in_7 = 0, second_half_in_7 = 0;
  int least[2] = {kTile, kTile}, most[2] = {0, 0};
};
Counted counted(const Halves& h) {
  Counted s;
  const size_t from = record_at(17, 0, 0) / kPage;
  for (const bool second : {false, true})
    for (size_t at = 0; at < kHalfPages; at += kTile) {
      const size_t pages = std::min<size_t>(kTile, kHalfPages - at);  // the last ones of a half are no whole tile
      int home = 0;
      for (size_t i = 0; i < pages; ++i) {
        const int node = h.of(from + second * kHalfPages + at + i);
        want(node == 7 || node == 9, "a node nobody named");
        home += node == (second ? 9 : 7);
        (second ? s.second_half_in_7 : s.first_half_in_7) += node == 7;
      }
      if (pages == kTile) s.least[second] = std::min(s.least[second], home), s.most[second] = std::max(s.most[second], home);
    }
  return s;
}

}  // namespace

int main() {
  static_assert(kHalfPages * kPage == kRecord * kExperts * 2 && kHalfPages == 850'944);
  want(record_at(17, 2, 0) / kPage == record_at(17, 0, 0) / kPage + kHalfPages, "card 2 is not the second half's first");

  const Halves both = halves_for({7, 9}, {400 * kGB, 400 * kGB}, kLayers);
  const Counted all = counted(both);
  want(all.first_half_in_7 == kHalfPages && all.second_half_in_7 == 0, "with room for all a page lies in the other half's node");

  // 100 GB for 40 layers are 610,351 whole pages a layer: 14.3 of 20 of the 850,944 of a layer's half, a record being 1,108 pages.
  const size_t pages = 100 * kGB / 4096 / 40;
  want(pages == 610'351, "arithmetic");
  for (const int full : {0, 1}) {
    const Halves h = halves_for({7, 9}, {full ? 400 * kGB : 100 * kGB, full ? 100 * kGB : 400 * kGB}, kLayers);
    const Counted s = counted(h);
    const size_t in_7 = s.first_half_in_7 + s.second_half_in_7;
    want(full ? s.first_half_in_7 == kHalfPages && s.second_half_in_7 == kHalfPages - pages : s.first_half_in_7 == pages && s.second_half_in_7 == 0, "the short node has not what it has room for");
    want((full ? 2 * kHalfPages - in_7 : in_7) * kPage * kLayers <= 100 * kGB, "more than the short node can give");
    const double share = 20.0 * double(pages) / double(kHalfPages);
    want(s.least[full] >= int(share) && s.most[full] <= int(share) + 1, "a thread's part has another share than the next one's");
    want(s.least[!full] == kTile, "the half with room for all does not have it");
    std::printf("%.1f of 20 pages of a tile at home for the short half: %d to %d\n", share, s.least[full], s.most[full]);
  }

  bool refused = false;
  try {
    halves_for({7, 9}, {100 * kGB, 100 * kGB}, kLayers);
  } catch (const std::exception& e) {
    refused = true, std::printf("%s\n", e.what());
  }
  want(refused, "200 GB were enough for the store");
  want(halves_for({7, 9}, {20 * kGB, 0}, 1).own == std::array<size_t, 2>{kHalfPages, 0}, "one layer, one empty node");

  const InTurn turns{{3, 5, 5}};
  want(turns.of(0) == 3 && turns.of(511) == 3 && turns.of(512) == 5 && turns.of(1024) == 5 && turns.of(1536) == 3, "nodes in turn");
  std::printf("PASS\n");
}
