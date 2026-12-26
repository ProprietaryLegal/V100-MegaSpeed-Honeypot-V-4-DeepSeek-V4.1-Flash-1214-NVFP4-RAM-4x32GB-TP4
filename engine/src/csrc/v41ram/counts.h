// SPDX-License-Identifier: Apache-2.0
// The file `counts` beside `store` and `box`: sums of what the program has done since it began, for whoever wants to know how much of a chat's
// work the cards did not hold (`v41ram counts --dir DIR`). A reader takes the difference of two looks. No expert is named in it, no row, no text.
#pragma once
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <bitset>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <system_error>

#include "store.h"

namespace v41ram {

struct Counts {
  struct alignas(64) Work {
    uint64_t turns;        // layers that asked, or lists of a prompt's step
    uint64_t experts;      // computed, each once a turn however many rows wanted it
    uint64_t routes;       // rows times experts
    uint64_t nanoseconds;  // from the ask to the last sum
  };
  Work rounds, prompts;  // written by the lane's first thread
  struct alignas(64) {
    uint64_t layers;   // of rounds, forty each
    uint64_t experts;  // they asked for, each once a layer
    uint64_t missed;   // of them were not on the cards
    uint64_t brought;  // to the cards meanwhile
    uint64_t places;   // on every card, now
  } cards;             // written by the keeper, as far as it knows: not while the places are lent to a prompt
  struct alignas(64) Divided {
    uint64_t turns;          // of rounds, in which the cards told how long their own part took
    uint64_t blocks;         // of 32 inner columns that the cards computed of experts they do not hold
    uint64_t cards, program;  // ns from the bells until the last card began to wait; until the program's answer
    uint64_t waited;         // ns that this last card waited for the program
    uint64_t program_first;  // turns in which no card waited, for the program was through before
    uint8_t quarters[kKinds];  // the table now (share.h)
  } divided;                 // written by the lane's first thread
};
static_assert(sizeof(Counts::Divided) == 64);

class Counting {  // the file, for a part that adds to it: main() makes it new at every start, a part that runs alone makes it itself
 public:
  explicit Counting(const std::filesystem::path& dir) : map_(open_it(dir / "counts")) {}
  Counts* operator->() const { return reinterpret_cast<Counts*>(map_.data()); }

 private:
  static Mapped open_it(const std::filesystem::path& file) {
    const int fd = open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(Counts))) throw std::system_error(errno, std::generic_category(), file.string());
    Mapped map(fd, sizeof(Counts), true);
    close(fd);
    return map;
  }
  Mapped map_;
};

// Each word has one writer and is whole for every reader.
inline void now_is(uint64_t& word, uint64_t value) { std::atomic_ref(word).store(value, std::memory_order_relaxed); }
inline void more(uint64_t& word, uint64_t by) { now_is(word, word + by); }
inline void add(Counts::Work& work, uint64_t experts, uint64_t routes, std::chrono::steady_clock::duration time) {
  more(work.experts, experts), more(work.routes, routes), more(work.nanoseconds, uint64_t(std::chrono::nanoseconds(time).count())), more(work.turns, 1);
}

struct Asked {
  uint64_t experts, routes;
};
inline Asked asked_of(const Ask& ask) {  // before the answer: behind it the cards may write the next ask
  std::bitset<kExperts> different;
  uint64_t routes = 0;
  for (uint64_t left = ask.routes; left; left &= left - 1, ++routes)
    if (const int at = std::countr_zero(left); at < kRoutes && ask.expert[at] < kExperts) different.set(ask.expert[at]);
  return {different.count(), routes};
}

}  // namespace v41ram
