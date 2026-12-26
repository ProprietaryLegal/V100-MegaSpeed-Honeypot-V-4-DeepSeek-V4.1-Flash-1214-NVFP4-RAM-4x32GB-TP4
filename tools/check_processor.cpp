// SPDX-License-Identifier: Apache-2.0
// check_processor EXPERTS_DIR BOX CPU: does the running program v41ram compute experts rightly on this processor, and how fast? No card is used.
//
// This program plays the four cards: it writes rows and routes into BOX (engine/src/csrc/v41ram/mailbox.h) and takes the answers. What the answers
// must be it works out itself in FP64 from the converted weights in EXPERTS_DIR, not from the experts in memory: so the store, the program and
// the processor are checked at once. The rows are random: most of a row's 5,120 values small, a few large, as the model's are. Then it asks for
// one expert at a time, each from memory and not from a cache, and says the middle time. CPU: the processor core this program stays on.
// Compiled by scripts/build.sh; run by scripts/ram.sh check.
#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../engine/src/csrc/v41ram/store.h"  // the words between cards and program; read_pack

using namespace v41ram;
using Clock = std::chrono::steady_clock;

namespace {

constexpr double kLine = 1e-3;  // of a row's length; the cards' own arithmetic is off by about 5e-4
constexpr double kValue[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6};  // FP4 E2M1

float fp32(uint16_t bits) { return static_cast<float>(std::bit_cast<_Float16>(bits)); }
uint16_t fp16(double value) { return std::bit_cast<uint16_t>(static_cast<_Float16>(value)); }

// One card's quarter of an expert as the converter wrote it: gate codes [576][2560], scales [576][160], up the same, down codes [5120][288], scales [5120][18].
using Quarter = std::vector<uint8_t>;
constexpr size_t kGate = 0, kUp = size_t(kInter) * (kHidden / 2 + kHidden / 32), kDown = 2 * kUp;
static_assert(kDown + size_t(kHidden) * (kInter / 2 + kInter / 32) == 4'700'160);

void values(const uint8_t* codes, const uint8_t* scales, int count, double* out) {  // two codes a byte, the low one first; one power of two for 32
  for (int i = 0; i < count; ++i) out[i] = std::ldexp(kValue[codes[i / 2] >> (i % 2 * 4) & 15], scales[i / 32] - 127);
}
double times(const double* a, const double* b, int count) {
  double sum = 0;
  for (int i = 0; i < count; ++i) sum += a[i] * b[i];
  return sum;
}

class Weights {
 public:
  explicit Weights(const std::filesystem::path& folder) : pack_(read_pack(folder)) {
    for (const PackFile& f : pack_.files)
      for (size_t i = 0; i < f.experts.size(); ++i) at_[{f.layer, f.card, f.experts[i]}] = {&f, i};
  }
  // down(silu(min(gate x, 10)) * clamp(up x, -10, 10)), in FP64
  std::vector<double> apply(int layer, int expert, const std::vector<double>& x) const {
    std::vector<double> y(kHidden), w(kHidden), inner(kInter);
    for (int card = 0; card < kCards; ++card) {
      const Quarter q = read(layer, card, expert);
      const auto row = [&](size_t part, int i) {
        values(q.data() + part + size_t(i) * (kHidden / 2), q.data() + part + size_t(kInter) * (kHidden / 2) + size_t(i) * (kHidden / 32), kHidden, w.data());
        return times(w.data(), x.data(), kHidden);
      };
      for (int i = 0; i < kInter; ++i) {
        const double gate = std::min(row(kGate, i), 10.0), up = std::clamp(row(kUp, i), -10.0, 10.0);
        inner[i] = gate / (1 + std::exp(-gate)) * up;
      }
      const uint8_t *codes = q.data() + kDown, *scales = codes + size_t(kHidden) * (kInter / 2);
      for (int o = 0; o < kHidden; ++o) {
        values(codes + size_t(o) * (kInter / 2), scales + size_t(o) * (kInter / 32), kInter, w.data());
        y[o] += times(w.data(), inner.data(), kInter);
      }
    }
    return y;
  }

 private:
  Quarter read(int layer, int card, int expert) const {
    constexpr size_t kBytes = 4'700'160;
    const auto& [file, i] = at_.at({layer, card, expert});
    const std::string name = (pack_.root / file->name).string();
    const int fd = open(name.c_str(), O_RDONLY | O_CLOEXEC);
    Quarter q(kBytes);
    const ssize_t got = fd < 0 ? -1 : pread(fd, q.data(), kBytes, off_t(i * kBytes));
    if (fd >= 0) close(fd);
    if (got != ssize_t(kBytes)) throw std::runtime_error("cannot read " + name);
    return q;
  }
  Pack pack_;
  std::map<std::tuple<int, int, int>, std::pair<const PackFile*, size_t>> at_;
};

class Cards {  // the four of them
 public:
  explicit Cards(const char* file) {
    const int fd = open(file, O_RDWR | O_CLOEXEC);
    if (fd < 0) throw std::runtime_error(std::string("cannot open ") + file);
    void* at = mmap(nullptr, sizeof(Box), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (at == MAP_FAILED) throw std::runtime_error("cannot map the mailbox");
    box = static_cast<Box*>(at);
    if (box->head.magic != kMagic || box->head.version != kVersion || !box->head.ready) throw std::runtime_error("the program is another version, or not ready");
  }
  double ask() {  // everything but the turn's number is in box->ask; milliseconds until the answer
    const auto from = Clock::now();
    ++turn_;
    for (Bell& bell : box->bell) std::atomic_ref(bell.turn).store(turn_, std::memory_order_release);
    for (Own& own : box->own[turn_ % 2]) std::atomic_ref(*reinterpret_cast<uint64_t*>(&own)).store(std::bit_cast<uint64_t>(std::array{turn_, 100'000u}), std::memory_order_release);  // a card says how long its own part took, here 0.1 ms
    for (uint32_t looks = 0; std::atomic_ref(box->answer.turn).load(std::memory_order_acquire) != turn_; ++looks)
      if (looks % 65536 == 65535 && Clock::now() - from > std::chrono::seconds(10)) throw std::runtime_error("no answer from the program within ten seconds, fault " + std::to_string(box->head.fault));
    return std::chrono::duration<double, std::milli>(Clock::now() - from).count();
  }
  Box* box;

 private:
  uint32_t turn_ = 0;
};

void write_row(Box& box, int r, const std::vector<double>& x) {
  for (int k = 0; k < kHidden; ++k) box.ask.x[k / kQuarter][r][k % kQuarter] = fp16(x[k]);
}

}  // namespace

int main(int argc, char** argv) try {
  if (argc != 4) return std::fprintf(stderr, "check_processor EXPERTS_DIR BOX CPU\n"), 2;
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(std::atoi(argv[3]), &one);
  if (sched_setaffinity(0, sizeof one, &one)) throw std::runtime_error("no such processor core: " + std::string(argv[3]));
  const Weights weights(argv[1]);
  Cards cards(argv[2]);
  Ask& ask = cards.box->ask;
  std::mt19937_64 dice(1214);
  std::normal_distribution<double> normal;
  std::uniform_real_distribution<double> part(0.02, 1.0);
  const auto pick = [&](int n) { return int(dice() % uint64_t(n)); };
  const auto any_row = [&] {
    std::vector<double> x(kHidden);
    for (double& v : x) v = fp32(fp16(0.5 * normal(dice) * (pick(500) ? 1 : 20)));
    return x;
  };

  // Every layer once, 1 to 6 rows; from one route asked to all 36.
  double worst = 0;
  int routes = 0;
  for (int layer = 0; layer < kLayers; ++layer) {
    const int rows = layer % kRows + 1, of = rows * kTop, wanted = layer % 8 ? std::min(of, 1 + pick(6)) : of;
    uint64_t asked = 0;
    while (std::popcount(asked) < wanted) asked |= uint64_t(1) << pick(of);
    std::vector<std::vector<double>> x(rows), y(rows, std::vector<double>(kHidden));
    std::array<int, kExperts> order;
    for (int e = 0; e < kExperts; ++e) order[e] = e;
    for (int r = 0; r < rows; ++r) {
      write_row(*cards.box, r, x[r] = any_row());
      std::shuffle(order.begin(), order.begin() + 24, dice);  // few enough that rows share experts
      for (int j = 0; j < kTop; ++j) ask.expert[r * kTop + j] = uint16_t(order[j] * 16 + layer % 16), ask.weight[r * kTop + j] = float(part(dice));
    }
    ask.layer = uint32_t(layer), ask.rows = uint32_t(rows), ask.routes = asked, ask.kind = kKinds;  // nothing is divided: the program computes every block
    for (int i = 0; i < of; ++i)
      if (asked >> i & 1) {
        const std::vector<double> alone = weights.apply(layer, ask.expert[i], x[i / kTop]);
        for (int k = 0; k < kHidden; ++k) y[i / kTop][k] += double(ask.weight[i]) * alone[k];
        ++routes;
      }
    cards.ask();
    for (int r = 0; r < rows; ++r) {
      double off = 0, all = 0;
      for (int k = 0; k < kHidden; ++k) {
        const double is = fp32(cards.box->answer.y[k / kQuarter][r][k % kQuarter]);
        off += (is - y[r][k]) * (is - y[r][k]), all += y[r][k] * y[r][k];
      }
      const bool nothing = !(asked >> (r * kTop) & 63);
      const double error = nothing ? std::sqrt(off) : std::sqrt(off / all);
      if (!(error <= (nothing ? 0 : kLine))) return std::printf("WRONG: layer %d, row %d of %d: the answer is off by %.1e of its length, allowed is %.0e\n", layer, r + 1, rows, error, kLine), 1;
      worst = std::max(worst, error);
    }
  }
  std::printf("%d experts of all %d layers computed rightly: at most %.1e off, allowed is %.0e\n", routes, kLayers, worst, kLine);

  write_row(*cards.box, 0, any_row());
  ask.rows = 1, ask.routes = 1, ask.weight[0] = 1;
  std::vector<double> times;
  for (int i = 0; i < 3000; ++i) {
    ask.layer = uint32_t(pick(kLayers)), ask.expert[0] = uint16_t(pick(kExperts));
    times.push_back(cards.ask());
  }
  std::ranges::sort(times);
  std::printf("one expert that is not on the cards: %.2f ms (middle of %zu; nine in ten under %.2f)\n", times[times.size() / 2], times.size(), times[times.size() * 9 / 10]);
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "check_processor: %s\n", e.what());
  return 2;
}
