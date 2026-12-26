// SPDX-License-Identifier: Apache-2.0
// The program v41ram as a server starts it, on a small store of real experts, asked through its box as the four cards ask (v41ram_answers.sh).
//   ask_program store MINI FOLDER ADDRESSES RECORDS   makes FOLDER/store, a file of the whole store's size in which MINI's experts lie at their
//       addresses and the rest takes no room. ADDRESSES and the seal, RECORDS: words (this version) or bytes (version 1: a byte for every scale);
//       with two different ones the file says of itself what it is not
//   ask_program ask MINI FOLDER TURNS                 so many turns of 1 to 6 rows and some of their routes, every row's sum against the official
//       weights in FP64. Exit 0 when none is further off than 1e-3, 1 when one is, 2 when the program does not answer
// MINI: index.bin and records.bin as lane_mini.h reads them, routes.bin as lane_play.cpp does.
#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>

#define Store LaneStore  // lane_mini.h has one of its own
#include "lane_mini.h"
#undef Store
#include "store.h"

using namespace v41ram;
using Clock = std::chrono::steady_clock;

namespace {

void put(int fd, const void* from, size_t bytes, size_t at) {
  if (pwrite(fd, from, bytes, off_t(at)) != ssize_t(bytes)) fail("cannot write the store");
}

void lay(const std::string& mini_dir, const std::string& folder, bool words_at, bool words_in) {
  const Mini mini(mini_dir);
  const std::vector<char> old = words_in ? std::vector<char>{} : read_all(mini_dir + "/records.bin");
  const size_t place = words_at ? kRecord : Mini::kFileRecord, record = words_in ? kRecord : Mini::kFileRecord;
  const char* from = words_in ? mini.records.data() : old.data();
  const size_t factors_at = place * kExperts * kCards * kLayers;
  const int fd = open((folder + "/store").c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0) fail("cannot make " + folder + "/store");
  for (size_t i = 0; i < mini.keys.size(); ++i)
    for (int c = 0; c < kCards; ++c) {
      const size_t number = mini.keys[i].expert + size_t(kExperts) * (c + size_t(kCards) * mini.keys[i].layer);
      put(fd, from + (i * kCards + c) * record, std::min(place, record), number * place);
      put(fd, &mini.factors[(i * kCards + c) * 2], 8, factors_at + number * 8);
    }
  Seal seal{kMagic, words_at ? kStoreVersion : 1, kAllLayers, {}};
  std::memset(seal.pack, 'a', sizeof seal.pack);
  put(fd, &seal, sizeof seal, factors_at + sizeof(Factors));
  close(fd);
  printf("%zu experts laid, %s at the addresses of %s\n", mini.keys.size(), words_in ? "words" : "bytes", words_at ? "words" : "bytes");
}

struct Rows {
  int32_t layer;
  uint16_t ids[kRows][kTop];
  float weights[kRows][kTop];
  uint16_t x[kRows][kHidden];
  float out[kRows][kTop][kHidden];  // each route alone
};

template <class Yes>
void wait(double seconds, const Box& box, const std::string& what, Yes yes) {
  for (const auto until = Clock::now() + std::chrono::duration<double>(seconds); !yes(); _mm_pause()) {
    if (const uint32_t fault = __atomic_load_n(&box.head.fault, __ATOMIC_ACQUIRE)) fail("the program gave up with fault " + std::to_string(fault));
    if (Clock::now() > until) fail("waited " + std::to_string(seconds) + " s for " + what);
  }
}

int ask(const std::string& mini_dir, const std::string& folder, uint32_t turns) {
  const std::vector<char> raw = read_all(mini_dir + "/routes.bin");
  std::vector<Rows> layers(raw.size() / sizeof(Rows));
  if (layers.empty() || layers.size() * sizeof(Rows) != raw.size()) fail("routes.bin has another size");
  std::memcpy(static_cast<void*>(layers.data()), raw.data(), raw.size());
  const int fd = open((folder + "/box").c_str(), O_RDWR);
  struct stat found;
  if (fd < 0 || fstat(fd, &found) || size_t(found.st_size) != sizeof(Box)) fail(folder + "/box is none of this version");
  void* at = mmap(nullptr, sizeof(Box), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (at == MAP_FAILED) fail("no address for the box");
  Box& box = *static_cast<Box*>(at);
  wait(60, box, "the program to be ready", [&] { return __atomic_load_n(&box.head.ready, __ATOMIC_ACQUIRE) == 1; });
  if (box.head.magic != kMagic || box.head.version != kVersion) fail("the box says another version");

  std::mt19937 dice(11);
  double worst = 0;
  long asked = 0;
  for (uint32_t turn = 1; turn <= turns; ++turn) {
    const Rows& from = layers[dice() % layers.size()];
    const int rows = 1 + dice() % kRows;
    uint64_t routes = 0;
    while (!routes) routes = ((uint64_t(dice()) << 32 | dice()) & (uint64_t(dice()) << 32 | dice())) & ((uint64_t(1) << rows * kTop) - 1);  // a quarter of them
    int row[kRows];
    for (int& r : row) r = dice() % kRows;
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < kCards; ++c) std::memcpy(box.ask.x[c][r], from.x[row[r]] + c * kQuarter, sizeof box.ask.x[c][r]);
      std::memcpy(box.ask.expert + r * kTop, from.ids[row[r]], sizeof from.ids[0]);
      std::memcpy(box.ask.weight + r * kTop, from.weights[row[r]], sizeof from.weights[0]);
    }
    box.ask.layer = from.layer, box.ask.rows = rows, box.ask.routes = routes;
    std::memset(box.ask.blocks, 0, sizeof box.ask.blocks), box.ask.kind = kKinds, box.ask.divided = 0;  // the cards compute nothing themselves
    for (Bell& bell : box.bell) __atomic_store_n(&bell.turn, turn, __ATOMIC_RELEASE);
    for (Own& own : box.own[turn & 1]) __atomic_store_n(reinterpret_cast<uint64_t*>(&own), uint64_t(1000) << 32 | turn, __ATOMIC_RELEASE);  // before a card waits it says how long its part took
    wait(60, box, "an answer", [&] { return __atomic_load_n(&box.answer.turn, __ATOMIC_ACQUIRE) == turn; });
    for (int r = 0; r < rows; ++r) {
      double off = 0, all = 0;
      for (int k = 0; k < kHidden; ++k) {
        double want = 0;
        for (int j = 0; j < kTop; ++j)
          if (routes >> (r * kTop + j) & 1) want += double(from.weights[row[r]][j]) * from.out[row[r]][j][k];
        const double y = _cvtsh_ss(box.answer.y[k / kQuarter][r][k % kQuarter]);
        off += (y - want) * (y - want), all += want * want;
      }
      const double far = all > 0 ? std::sqrt(off / all) : off > 0 ? 1.0 : 0.0;
      if (!(far <= worst) && worst == worst) worst = far;  // no number counts as the furthest and stays
    }
    asked += std::popcount(routes);
    if (!(worst <= 1e-3)) return printf("WRONG: turn %u, layer %d: a row lies %.2e off\n", turn, from.layer, worst), 1;
  }
  printf("RIGHT: %u turns, %ld routes, the furthest row %.2e off\n", turns, asked, worst);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string what = argc > 1 ? argv[1] : "";
  try {
    if (what == "store" && argc == 6) return lay(argv[2], argv[3], !strcmp(argv[4], "words"), !strcmp(argv[5], "words")), 0;
    if (what == "ask" && argc == 5) return ask(argv[2], argv[3], uint32_t(atoi(argv[4])));
    fail("ask_program store MINI FOLDER words|bytes words|bytes, or ask MINI FOLDER TURNS");
  } catch (const std::exception& e) {
    fprintf(stderr, "ask_program: %s\n", e.what());
    return 2;
  }
}
