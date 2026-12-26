// SPDX-License-Identifier: Apache-2.0
// The launch of quarter.cu played on the processor: every block, thread and word of it, on buffers of exactly the size they have on a card, so that
// -fsanitize=address sees an address outside. Four cards' quarters are cut from whole planes tile by tile; what comes together must be those planes.
// Exit 0: every byte, each written once. g++ -std=c++17 -O1 -fsanitize=address,undefined [-DQUARTER_BREAK=n] check.cpp
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>

#include "quarter.h"

struct Word {
  uint64_t a, b;
};
using Buffer = std::unique_ptr<Word[]>;

int main() {
  using namespace quarter;
  const int tiles[2] = {Query, Tiles - Query}, words[2] = {CodeWords, ScaleWords};
  std::mt19937_64 draw(1226);
  Buffer whole[2][2], back[2][2], box[Cards];
  std::unique_ptr<int[]> times[2][2];
  for (int m = 0; m < 2; ++m)
    for (int s = 0; s < 2; ++s) {
      const size_t n = size_t(tiles[m]) * words[s];
      whole[m][s] = Buffer(new Word[n]), back[m][s] = Buffer(new Word[n]()), times[m][s] = std::unique_ptr<int[]>(new int[n]());
      for (size_t i = 0; i < n; ++i) whole[m][s][i] = {draw(), draw()};
    }
  // The writer's side: card c keeps the tiles 14 c to 14 c + 13 of wq_a's forty and wkv's sixteen in line, first their codes, then their scales.
  for (int c = 0; c < Cards; ++c) {
    box[c] = Buffer(new Word[14 * (10240 + 1280)]);
    Word* to = box[c].get();
    for (int s = 0; s < 2; ++s)
      for (int t = 14 * c; t < 14 * c + 14; ++t, to += words[s]) std::memcpy(to, whole[t >= 40][s].get() + size_t(t >= 40 ? t - 40 : t) * words[s], words[s] * 16);
  }
  for (int which : {1, 2, 3})
    for (int b = (which == 2 ? Query : 0) * Blocks; b < (which == 1 ? Query : Tiles) * Blocks; ++b)
      for (int t = 0; t < Wide; ++t)
        for (int r = 0; r < Rows; ++r) {
          const Way w = way(b / Blocks, b % Blocks, t, r);
          back[w.matrix][w.scale][w.to] = box[w.card][w.from], ++times[w.matrix][w.scale][w.to];
        }
  size_t wrong = 0;
  for (int m = 0; m < 2; ++m)
    for (int s = 0; s < 2; ++s)
      for (size_t i = 0; i < size_t(tiles[m]) * words[s]; ++i)
        wrong += std::memcmp(&back[m][s][i], &whole[m][s][i], 16) != 0 || times[m][s][i] != 2;  // alone and together
  std::printf("%zu of %zu words wrong\n", wrong, size_t(Tiles) * (CodeWords + ScaleWords));
  return wrong != 0;
}
