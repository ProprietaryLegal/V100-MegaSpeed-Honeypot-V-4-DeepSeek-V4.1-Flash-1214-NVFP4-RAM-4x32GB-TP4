// SPDX-License-Identifier: Apache-2.0
// What lane_check and lane_play share: a small store made by the engine's own functions (mini_pack.py), laid at the whole store's addresses.
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mailbox.h"
#include "scale_word.h"

namespace v41ram {

[[noreturn]] inline void fail(const std::string& what) { throw std::runtime_error(what); }

inline std::vector<char> read_all(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) fail("cannot read " + path);
  std::vector<char> v(static_cast<size_t>(f.tellg()));
  f.seekg(0).read(v.data(), static_cast<std::streamsize>(v.size()));
  if (!f) fail("short read of " + path);
  return v;
}

// The small store's files hold a byte for every scale: gate over up codes [36][320][32][8], scales [36][160][32], down codes [160][36][32][8],
// scales [160][18][32]. Behind the codes the store wants words.
struct Mini {
  static constexpr size_t kFileRecord = kUpCodes + 1152 * 160 + kDownCodes + 5120 * 18;
  std::vector<char> records;
  struct Key {
    int32_t layer, expert;
  };
  std::vector<Key> keys;
  std::vector<float> factors;  // [n][4][2]
  explicit Mini(const std::string& dir) {
    const std::vector<char> index = read_all(dir + "/index.bin"), file = read_all(dir + "/records.bin");
    const size_t n = file.size() / (kCards * kFileRecord);
    if (file.size() != n * kCards * kFileRecord || index.size() != n * (sizeof(Key) + 32)) fail("the small store has another size");
    records.resize(n * kCards * kRecord);
    for (size_t r = 0; r < n * kCards; ++r) {
      const char* from = file.data() + r * kFileRecord;
      char* to = records.data() + r * kRecord;
      std::memcpy(to + kUpCodesAt, from, kUpCodes);
      words(from + kUpCodes, 36, 160, to + kUpScalesAt);
      std::memcpy(to + kDownCodesAt, from + kUpCodes + 1152 * 160, kDownCodes);
      words(from + kUpCodes + 1152 * 160 + kDownCodes, 160, 18, to + kDownScalesAt);
    }
    keys.resize(n), factors.resize(n * 8);
    std::memcpy(keys.data(), index.data(), n * sizeof(Key));
    std::memcpy(factors.data(), index.data() + n * sizeof(Key), n * 32);
  }
  static void words(const char* bytes, int tiles, int scales, char* to) {
    for (int t = 0; t < tiles; ++t, bytes += scales * 32)
      for (int first = 0; first < scales; first += kStretch)
        for (int lane = 0; lane < 32; ++lane, to += 8) {
          const uint64_t word = word_of(reinterpret_cast<const uint8_t*>(bytes) + first * 32 + lane, scales - first < kStretch ? scales - first : kStretch, 32);
          if (!word) fail("scales that make no word");
          std::memcpy(to, &word, 8);
        }
  }
  const char* record(size_t i, int card) const { return records.data() + (i * kCards + card) * kRecord; }
};

inline const bool kTwoNodes = access("/sys/devices/system/node/node1", F_OK) == 0;

// The whole store's addresses; only what is written takes memory. FOLDER empty: private memory.
struct Store {
  uint8_t* at;
  std::unique_ptr<Factors> factors = std::make_unique<Factors>();
  bool halves;
  explicit Store(const std::string& folder, bool by_halves = false) : halves(by_halves) {
    int fd = -1;
    if (!folder.empty()) {
      const std::string name = folder + "/lane_check.store";
      fd = open(name.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
      if (fd < 0 || ftruncate(fd, kStoreBytes)) fail("cannot make " + name);
      unlink(name.c_str());
    }
    void* p = mmap(nullptr, kStoreBytes, PROT_READ | PROT_WRITE, (fd < 0 ? MAP_PRIVATE | MAP_ANONYMOUS : MAP_SHARED) | MAP_NORESERVE, fd, 0);
    if (p == MAP_FAILED) fail("no address space for the store");
    at = static_cast<uint8_t*>(p);
    unsigned long both = 3;
    if (kTwoNodes && syscall(SYS_mbind, p, kStoreBytes, 3 /* interleave */, &both, 64UL, 0UL)) fail("mbind");
  }
  ~Store() { munmap(at, kStoreBytes); }
  void put(const Mini& mini, size_t i, int layer, int expert) {
    for (int c = 0; c < kCards; ++c) {
      if (halves && kTwoNodes) {  // whole pages: a record's first and last page go with whoever is put last
        const uintptr_t from = reinterpret_cast<uintptr_t>(at + record_at(layer, c, expert)) & ~uintptr_t(4095);
        unsigned long node = 1UL << (c / 2);
        if (syscall(SYS_mbind, from, kRecord + 4096, 2 /* bind */, &node, 64UL, 0UL)) fail("mbind to a half");
      }
      std::memcpy(at + record_at(layer, c, expert), mini.record(i, c), kRecord);
      std::memcpy(factors->at[layer][c][expert], &mini.factors[(i * kCards + c) * 2], 8);
    }
  }
};

// What the inner blocks 0 to share - 1 of all four records give for one row, FP64, weight after weight as mailbox.h and lane.h say where they lie:
// the cards' share of an expert, for tests of the rest.
struct Plain {
  std::vector<float> up, down;  // the weights are exact in it: [share * 32 * 4 columns][5120 inputs], twice (gate, up); [share * 32 * 4][5120]
  int inner;
  static float weight(const uint8_t* codes, const uint8_t* words, int blocks, int column, int input) {
    static constexpr float kValue[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    static const std::vector<float> power = [] {  // of an exponent field of FP16
      std::vector<float> p(32);
      for (int f = 0; f < 32; ++f) p[f] = std::ldexp(1.0f, f - 15);
      return p;
    }();
    const int tile = column / 32, c = column % 32, lane = c % 8 < 4 ? c / 8 * 4 + c % 4 : 16 + c / 8 * 4 + c % 4;
    const int k = input % 16, word = (k & 1) + (k & 8 ? 2 : 0), nibble = (k & 6) / 2;
    const uint8_t* at = codes + ((size_t(tile) * blocks * 2 + input / 16) * 32 + lane) * 8 + word * 2 + nibble / 2;
    const int code = *at >> (nibble % 2 * 4) & 15;
    const int stretches = (blocks + kStretch - 1) / kStretch, block = input / 32;
    uint64_t scales;
    std::memcpy(&scales, words + ((size_t(tile) * stretches + block / kStretch) * 32 + lane) * 8, 8);
    return (code & 8 ? -1 : 1) * kValue[code & 7] * power[field_at(scales, block % kStretch)];
  }
  Plain(const uint8_t* store, const Factors& factors, int layer, int expert, int share) : up(size_t(share) * 256 * kHidden), down(size_t(share) * 128 * kHidden), inner(share * 32 * kCards) {
    for (int n = 0; n < inner; ++n) {
      const int card = n / (share * 32), column = n % (share * 32);
      const uint8_t* record = store + record_at(layer, card, expert);
      const float* factor = factors.at[layer][card][expert];
      for (int half = 0; half < 2; ++half)
        for (int k = 0; k < kHidden; ++k) up[(size_t(half) * inner + n) * kHidden + k] = factor[0] * weight(record + kUpCodesAt, record + kUpScalesAt, kHidden / 32, half * kInter + column, k);
      for (int c = 0; c < kHidden; ++c) down[size_t(n) * kHidden + c] = factor[1] * weight(record + kDownCodesAt, record + kDownScalesAt, kInter / 32, c, column);
    }
  }
  // y += weight * the share's part of the expert, for the row x.
  void add(const double* x, double w, double* y) const {
    for (int n = 0; n < inner; ++n) {
      double g = 0, u = 0;
      for (int k = 0; k < kHidden; ++k) g += up[size_t(n) * kHidden + k] * x[k], u += up[size_t(inner + n) * kHidden + k] * x[k];
      g = std::min(g, 10.0), u = std::clamp(u, -10.0, 10.0);
      const double a = w * g / (1 + std::exp(-g)) * u;
      for (int c = 0; c < kHidden; ++c) y[c] += a * down[size_t(n) * kHidden + c];
    }
  }
};

// So many zeros at a page's start, for as long as the program runs.
template <class T>
T* pages(size_t n) {
  void* at = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (at == MAP_FAILED) fail("no memory");
  return static_cast<T*>(at);
}

}  // namespace v41ram
