// SPDX-License-Identifier: Apache-2.0
// Every address that the launches of csrc/v41ram/card.cu form, walked through on the processor: each must lie inside its buffer, and what a
// launch writes must be written once and leave no gap. The loops are the kernels' own, the arithmetic is pool.h's, which both use.
//   g++ -std=c++17 -O2 -I csrc/v41ram check_addresses.cpp && ./a.out      exit 0: PASS
// -DWRONG=1: a pool with 32-bit offsets; -DWRONG=2: a card that takes the quarter of its neighbour in the last row. Both must FAIL.
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "pool.h"

#ifndef WRONG
#define WRONG 0
#endif

using namespace v41ram;

static long long checked = 0;
static void inside(int64_t at, int64_t bytes, int64_t from, int64_t to, const char* what) {
  ++checked;
  if (at < from || at + bytes > to) {
    std::printf("FAIL %s: %lld .. %lld outside %lld .. %lld\n", what, (long long)at, (long long)(at + bytes), (long long)from, (long long)to);
    std::exit(1);
  }
}
struct Once {  // units of a buffer that one launch writes
  std::vector<unsigned char> n;
  const char* what;
  explicit Once(size_t units, const char* what) : n(units), what(what) {}
  void write(int64_t at) {
    inside(at, 1, 0, (int64_t)n.size(), what);
    ++n[at];
  }
  void all() const {
    for (size_t i = 0; i < n.size(); ++i)
      if (n[i] != 1) std::printf("FAIL %s: unit %zu written %d times\n", what, i, n[i]), std::exit(1);
  }
};

static int64_t place_of(int place) {
#if WRONG == 1
  return static_cast<int32_t>(static_cast<uint32_t>(place) * static_cast<uint32_t>(kRecord));
#else
  return place_at(place);
#endif
}
static int own_of(int card, int t) {
#if WRONG == 2
  return own_at(t / kQuarterEight == kRows - 1 ? card + 1 : card, t);
#else
  return own_at(card, t);
#endif
}

static void weights(int place, int places) {
  const int64_t pool = place_at(places), base = place_of(place);
  std::vector<unsigned char> seen(kRecord);
  auto read = [&](size_t part_at, size_t part, int64_t at, int bytes, const char* what) {
    inside(at, bytes, part_at, part_at + part, what);
    inside(base + at, bytes, place_at(place), place_at(place + 1), what);
    inside(base + at, bytes, 0, pool, what);
    for (int i = 0; i < bytes; ++i) seen[at + i] = 1;
  };
  for (int n = 0; n < Up::Tiles; ++n)
    for (int thread = 0; thread < 256; ++thread) {
      constexpr int Steps = Up::Groups / 8 / 2;
      const int l = thread & 31, w = thread >> 5;
      const int cb = code_at<Up>(n, w * 2 * Steps, l);
      read(Up::ScalesAt, Up::Scales, Up::ScalesAt + int64_t{word_at<Up>(n, w, l)} * 8, 8, "gate and up, scales");
      for (int j = 0; j < Steps; ++j)
        for (int i = 0; i < 2; ++i) read(Up::CodesAt, Up::Codes, Up::CodesAt + int64_t{cb + j * 64 + i * 32} * 8, 8, "gate and up, codes");
    }
  for (int block = 0; block < Down::Tiles / 2; ++block)
    for (int thread = 0; thread < 256; ++thread) {
      constexpr int NT = 2, G = Down::Groups;
      const int l = thread & 31, w = thread >> 5, tile = block * NT;
      const int cb = code_at<Down>(tile, 0, l);
      for (int t = 0; t < NT; ++t) read(Down::ScalesAt, Down::Scales, Down::ScalesAt + int64_t{word_at<Down>(tile + t, 0, l)} * 8, 8, "down, scales");
      for (int k = w * 5; k < std::min(w * 5 + 5, G); ++k)
        for (int t = 0; t < NT; ++t) read(Down::CodesAt, Down::Codes, Down::CodesAt + int64_t{cb + (k + t * G) * 32} * 8, 8, "down, codes");
    }
  for (size_t i = 0; i < kRecord; ++i)
    if (!seen[i]) std::printf("FAIL place %d: byte %zu of the record is never read\n", place, i), std::exit(1);
}

// prompt.cu's 32-bit numbers: where a tile's codes and words begin, from the pool's start in units of 8 bytes.
template <class M> static void from_the_start(int place) {
  for (int tile = 0; tile < M::Tiles; ++tile) {
    const int64_t codes = int64_t{codes_from<M>(place, tile)} * 8, words = int64_t{words_from<M>(place, tile)} * 8;
    if (codes != place_at(place) + int64_t(M::CodesAt) + int64_t{code_at<M>(tile, 0, 0)} * 8 || words != place_at(place) + int64_t(M::ScalesAt) + int64_t{word_at<M>(tile, 0, 0)} * 8)
      std::printf("FAIL place %d, tile %d: another place in 32 bits\n", place, tile), std::exit(1);
    inside(codes / 8 + code_at<M>(0, M::Groups - 1, 31), 1, 0, int64_t{1} << 32, "a code's number in 32 bits"), inside(words / 8 + word_at<M>(0, M::Words - 1, 31), 1, 0, int64_t{1} << 32, "a word's number in 32 bits");
  }
}

// What the cards read of a record in the host's memory for a share of its first blocks of 32 inner columns: these blocks, whole, the words of
// down's scales, which serve all blocks, and no more.
static void share_of(int blocks) {
  std::vector<unsigned char> seen(kRecord);
  auto read = [&](int64_t at) {
    inside((kExperts - 1) * int64_t{kRecord} + at, 8, 0, kExperts * int64_t{kRecord}, "a layer's records of one card in the host's memory");
    for (int i = 0; i < 8; ++i) seen[at + i] = 1;
  };
  for (int l = 0; l < 32; ++l) {
    for (int n = 0; n < Up::Tiles; ++n) {
      if (n % (Up::Tiles / 2) >= blocks) continue;
      for (int k = 0; k < Up::Groups; ++k) read(Up::CodesAt + int64_t{code_at<Up>(n, k, l)} * 8);
      for (int w = 0; w < Up::Words; ++w) read(Up::ScalesAt + int64_t{word_at<Up>(n, w, l)} * 8);
    }
    for (int n = 0; n < Down::Tiles && blocks; ++n) {
      for (int k = 0; k < 2 * blocks; ++k) read(Down::CodesAt + int64_t{code_at<Down>(n, k, l)} * 8);
      read(Down::ScalesAt + int64_t{word_at<Down>(n, 0, l)} * 8);
    }
  }
  size_t bytes = 0;
  for (const unsigned char s : seen) bytes += s;
  if (bytes != (kUpCodes + kUpScales + kDownCodes) / 18 * blocks + (blocks ? kDownScales : 0)) std::printf("FAIL a share of %d blocks reads %zu bytes\n", blocks, bytes), std::exit(1);
}

static void rows_of(int rows) {
  const int routes = rows * kTop;
  constexpr int64_t half = 2;
  // begin: a card's quarter of the rows, and where it goes in Ask.x[card].
  Once whole(size_t(rows) * kEight, "the rows' quarters together");
  for (int card = 0; card < kCards; ++card) {
    Once box(size_t(rows) * kQuarterEight, "Ask.x of a card");
    for (int t = 0; t < rows * kQuarterEight; ++t) {
      inside(int64_t{own_of(card, t)} * 16, 16, 0, int64_t{rows} * kHidden * half, "x, a card's quarter");
      const int column = own_of(card, t) % kEight * 8;
      inside(column, 8, card * kQuarter, (card + 1) * kQuarter, "the columns of a card's quarter");
      whole.write(own_of(card, t)), box.write(t);
      inside(offsetof(Box, ask) + offsetof(Ask, x) + card * sizeof(Ask::x[0]) + t * 16, 16, offsetof(Box, ask), offsetof(Box, answer), "Ask");
    }
    box.all();
  }
  whole.all();
  // up: the rows it reads, the 16 pairs it writes for each route and tile.
  Once gates(size_t(routes) * Up::N / 2, "gate and up of the routes"), results(size_t(routes) * kHidden / 2, "the routes' results"), inter(size_t(routes) * kInter / 2, "the activations");
  for (int route = 0; route < routes; ++route) {
    for (int w = 0; w < 8; ++w)
      for (int j = 0; j < 20; ++j)
        for (int i = 0; i < 4; ++i) {
          const int64_t at = row_at(route / kTop, w * 32 * 20) + (4 * j + i) * 8;
          inside(at * half, 16, int64_t{route / kTop} * kHidden * half, int64_t{route / kTop + 1} * kHidden * half, "up, the rows");
        }
    for (int n = 0; n < Up::Tiles; ++n)
      for (int col = 0; col < 16; ++col) gates.write(gate_at(route, n * 32 + col * 2) / 2);
    for (int k = 0; k < Down::Groups; ++k)
      for (int i = 0; i < 2; ++i) inside((inter_at(route, 0) + k * 16 + i * 8) * half, 16, int64_t{route} * kInter * half, int64_t{route + 1} * kInter * half, "down, the activations");
    for (int block = 0; block < Down::Tiles / 2; ++block)
      for (int t = 0; t < 2; ++t)
        for (int col = 0; col < 16; ++col) results.write(row_at(route, (block * 2 + t) * 32 + col * 2) / 2);
  }
  gates.all(), results.all();
  constexpr int Pairs = kInter / 2, ActThreads = 192;
  if (routes * Pairs % ActThreads) std::printf("FAIL swiglu: %d rows leave a rest\n", rows), std::exit(1);
  for (int base = 0; base < routes * Pairs; ++base) {
    const int from = base + base / Pairs * Pairs;
    inside(from, 1, 0, int64_t{routes} * Up::N / 2, "swiglu, gate"), inside(from + Pairs, 1, 0, int64_t{routes} * Up::N / 2, "swiglu, up");
    inter.write(base);
  }
  inter.all();
  // sum: a block is a card's quarter of all rows, a thread eight columns of one: the six results of a row, the answer's quarter, the row.
  Once out(size_t(rows) * kEight, "the sums");
  for (int x = 0; x < kCards; ++x)
    for (int thread = 0; thread < rows * kQuarterEight; ++thread) {
      const int row = thread / kQuarterEight, t = thread % kQuarterEight;
      for (int j = 0; j < kTop; ++j)
        inside((int64_t{row * kTop + j} * kEight + x * kQuarterEight + t) * 16, 16, 0, int64_t{routes} * kHidden * half, "sum, the routes' results");
      inside(offsetof(Box, answer) + offsetof(Answer, y) + (x * kRows + row) * sizeof(Answer::y[0][0]) + t * 16, 16, offsetof(Box, answer) + (x * kRows + row) * sizeof(Answer::y[0][0]),
             offsetof(Box, answer) + (x * kRows + row + 1) * sizeof(Answer::y[0][0]), "Answer.y of a card's row");
      out.write(row * kEight + x * kQuarterEight + t);
    }
  static_assert((offsetof(Box, answer) + offsetof(Answer, turn)) % 16 == 0 && offsetof(Answer, table) - offsetof(Answer, turn) + sizeof(Table) == 16 && sizeof(Own) == 64);
  out.all();
}

// guess: the rows and the next layer's router, four experts a block, five warps with a fifth of the columns each, a lane four pieces; then every
// expert's score, twelve a lane; the line of the box.
static void guess_of(int rows) {
  constexpr int Per = 4, Fifths = 5, Fifth = kEight / Fifths, Pieces = Fifth / 32, Own = kExperts / 32;
  Once scored(size_t(rows) * kExperts, "the next layer's scores"), chosen(size_t(rows) * kExperts, "a row's scores among the lanes");
  for (int block = 0; block < kExperts / Per; ++block) {
    const int first = block * Per;
    for (int e = 0; e < Per; ++e) {
      Once columns(kEight, "the columns of a router's row");
      for (int w = 0; w < Fifths; ++w)
        for (int l = 0; l < 32; ++l)
          for (int p = 0; p < Pieces; ++p) {
            const int64_t gate = int64_t{first * kEight + w * Fifth + l} * 16 + (e * kEight + p * 32) * 16, own = int64_t{first + e} * kHidden * 2;
            inside(gate, 16, own, own + kHidden * 2, "the next layer's router");
            columns.write((gate - own) / 16);
            for (int r = 0; r < rows; ++r) inside(int64_t{w * Fifth + l} * 16 + r * kHidden * 2 + p * 32 * 16, 16, int64_t{r} * kHidden * 2, int64_t{r + 1} * kHidden * 2, "the rows, for the guess");
          }
      columns.all();
    }
    for (int t = 0; t < Per * rows; ++t) scored.write(t / Per * kExperts + block * Per + t % Per);
  }
  for (int r = 0; r < rows; ++r)
    for (int l = 0; l < 32; ++l)
      for (int i = 0; i < Own; ++i) chosen.write(r * kExperts + l * Own + i);
  scored.all(), chosen.all();
}

int main() {
  for (int places : {1, 384, 5300, kMaxPlaces})
    for (int place : {0, 1, 472, 473, 946, 947, 3655, 5299, 7299, kMaxPlaces - 1})
      if (place < places) weights(place, places), from_the_start<Up>(place), from_the_start<Down>(place);
  for (int rows = 1; rows <= kRows; ++rows) rows_of(rows), guess_of(rows);
  for (int blocks = 0; blocks <= kInter / 32; ++blocks) share_of(blocks);
  for (uint32_t round : {1u, 2u, 256u, 257u, 0x7fffffffu, 0xffffffffu})
    for (int layer = 0; layer < kLayers; ++layer)
      inside(offsetof(Box, seen) + (size_t(seen_line(round)) * kLayers + layer) * sizeof(Seen), sizeof(Seen), offsetof(Box, seen), offsetof(Box, ahead), "Seen");
  std::printf("PASS, %lld addresses\n", checked);
}
