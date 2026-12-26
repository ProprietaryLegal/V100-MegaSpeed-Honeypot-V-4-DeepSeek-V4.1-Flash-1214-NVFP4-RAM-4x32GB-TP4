// SPDX-License-Identifier: Apache-2.0
// See turn.h. A list is read once, checked, and becomes a Plan of the lane; the rows and the sums stay where the cards' streams put and
// fetch them.
#include "turn.h"

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "counts.h"
#include "store.h"
#include "turnbox.h"

namespace v41ram {
namespace {

[[noreturn]] void cannot_be(const char* what) { throw std::runtime_error(std::string("a prompt's list that cannot be: ") + what); }

constexpr std::array<uint32_t, 256> kCrc = [] {
  std::array<uint32_t, 256> table{};
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t c = i;
    for (int k = 0; k < 8; ++k) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1;
    table[i] = c;
  }
  return table;
}();
uint32_t crc32(uint32_t before, const void* data, size_t bytes) {
  uint32_t c = ~before;
  for (const auto* p = static_cast<const uint8_t*>(data); bytes; --bytes) c = kCrc[(c ^ *p++) & 255] ^ (c >> 8);
  return ~c;
}

template <class T>
T look_at(const T& word) {
  return __atomic_load_n(&word, __ATOMIC_ACQUIRE);
}

class TurnDesk final : public Asker {
 public:
  TurnDesk(const Duty& duty, double patience)
      : head_(duty.box.head), stop_(duty.stop), patience_(patience), file_(new_shared(duty.dir / "turnbox", sizeof(TurnBox))), box_(*reinterpret_cast<TurnBox*>(file_.data())), counts_(duty.dir) {}

  bool asks() const override { return static_cast<uint32_t>(look_at(box_.listed[0].at) >> 32) != done_; }
  bool serve(Lane& lane) override {
    const uint64_t listed = look_at(box_.listed[0].at);
    const uint32_t turn = static_cast<uint32_t>(listed >> 32), digest = static_cast<uint32_t>(listed);
    if (turn == done_) return false;
    const auto begin = std::chrono::steady_clock::now();
    list_.layer = 0;
    try {
      if (turn != done_ + 1) cannot_be("its number");
      take_in(digest);
      // The rows are still on their way: until they are here the threads read the first experts.
      Guess first{plan_.layer, 0, {}};
      for (const Part& part : plan_.parts)
        if (first.experts < kGuesses && (first.experts == 0 || first.expert[first.experts - 1] != part.expert)) first.expert[first.experts++] = part.expert;
      lane.guess(first);
      const auto listed_at = Clock::now();
      for (const TurnWord& here : box_.here)
        if (!wait(lane, "a card's rows", [&] { return static_cast<int32_t>(look_at(here.at) - list_.copy) >= 0; })) return false;
      const auto rows_at = Clock::now();
      lane.compute(plan_, {box_.x[0][0], size_t(kTurnRows), at_.data(), box_.y[0][0], size_t(kTurnRows), nullptr, 0});
      const auto sums_at = Clock::now();
      for (const TurnListed& other : box_.listed) {
        if (!wait(lane, "a worker's digest", [&] { return look_at(other.at) >> 32 == turn; })) return false;
        if (look_at(other.at) != listed) {
          uint32_t none = 0;
          std::atomic_ref(head_.fault).compare_exchange_strong(none, kTurnFault);
          throw std::runtime_error("the four workers list different experts, rows or weights");
        }
      }
      const auto us = [](Clock::time_point from, Clock::time_point to) { return static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::microseconds>(to - from).count()); };
      box_.took = {us(listed_at, rows_at), us(rows_at, sums_at), us(sums_at, Clock::now())};
    } catch (const std::exception&) {
      head_.fault_turn = turn, head_.fault_layer = list_.layer;
      throw;
    }
    done_ = turn;
    __atomic_store_n(&box_.done.at, turn, __ATOMIC_RELEASE);
    add(counts_->prompts, list_.experts, list_.routes, std::chrono::steady_clock::now() - begin);
    return true;
  }

 private:
  using Clock = std::chrono::steady_clock;
  // False: the program is to end.
  template <class Yes>
  bool wait(Lane& lane, const char* what, Yes yes) {
    const Clock::time_point begin = Clock::now();
    for (uint32_t looks = 1; !yes(); ++looks) {
      if (!lane.read_ahead()) _mm_pause();
      if (looks % 1024) continue;
      if (stop_.stop_requested()) return false;
      if (std::chrono::duration<double>(Clock::now() - begin).count() > patience_) throw std::runtime_error("a prompt's turn waited " + std::to_string(patience_) + " s for " + what);
    }
    return true;
  }

  void take_in(uint32_t digest) {
    const TurnList& shared = box_.list;
    std::memcpy(&list_, &shared, kTurnHead);
    const uint32_t experts = list_.experts, routes = list_.routes;
    if (list_.layer >= kLayers) cannot_be("layer");
    if (experts < 1 || experts > kExperts || routes < experts || routes > kTurnRoutes) cannot_be("experts or routes");
    std::memcpy(list_.row, shared.row, routes * sizeof shared.row[0]);
    std::memcpy(list_.weight, shared.weight, routes * sizeof shared.weight[0]);
    if (crc32(crc32(crc32(0, &list_, kTurnHead), list_.row, routes * sizeof list_.row[0]), list_.weight, routes * sizeof list_.weight[0]) != digest) cannot_be("its digest is another's");

    place_.fill(-1);
    for (uint32_t n = 0; n < routes; ++n) {
      if (list_.row[n] >= kTurnRows) cannot_be("row");
      place_[list_.row[n]] = 0;
    }
    at_.clear();
    for (int row = 0; row < kTurnRows; ++row)
      if (place_[row] == 0) place_[row] = static_cast<int>(at_.size()), at_.push_back(row);
    if (at_.size() != list_.rows) cannot_be("number of rows");

    plan_.layer = static_cast<int>(list_.layer), plan_.rows = static_cast<int>(at_.size()), plan_.guessed = 0;
    plan_.parts.clear(), plan_.row.clear(), plan_.weight.assign(list_.weight, list_.weight + routes);
    for (uint32_t n = 0; n < routes; ++n) plan_.row.push_back(place_[list_.row[n]]);
    std::array<bool, kExperts> seen{};
    if (list_.first[0] != 0 || list_.first[experts] != routes) cannot_be("where the routes begin or end");
    for (uint32_t e = 0; e < experts; ++e) {
      const int expert = list_.expert[e], begin = list_.first[e], end = list_.first[e + 1];
      if (expert >= kExperts || seen[expert]) cannot_be("expert");
      seen[expert] = true;
      if (begin >= end || end > static_cast<int>(routes)) cannot_be("an expert without routes");
      for (int n = begin; n < end; n += kPartRoutes) plan_.parts.push_back({expert, n, std::min(kPartRoutes, end - n)});
    }
  }

  Head& head_;
  const std::stop_token stop_;
  const double patience_;
  const Mapped file_;
  TurnBox& box_;
  const Counting counts_;
  uint32_t done_ = 0;  // the last turn that is answered
  TurnList list_;      // the program's own copy: what was checked is what is used
  std::array<int, kTurnRows> place_;  // of a row of the step among the asked ones
  std::vector<int> at_;               // the asked rows, in order
  Plan plan_;
};

}  // namespace

std::unique_ptr<Asker> turn_desk(const Duty& duty, LaneOptions& options, double patience) {
  options.most_rows = kTurnRows, options.most_routes = kTurnRoutes;
  return std::make_unique<TurnDesk>(duty, patience);
}

}  // namespace v41ram
