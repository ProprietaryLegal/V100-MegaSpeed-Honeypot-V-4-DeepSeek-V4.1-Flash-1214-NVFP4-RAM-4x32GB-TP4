// SPDX-License-Identifier: Apache-2.0
// What v41ram's main() gives each part it runs, and what it expects of it.
#pragma once
#include <atomic>
#include <filesystem>
#include <stop_token>
#include <string>

#include "mailbox.h"

namespace v41ram {

class Waiting {  // every part counts down once, when its threads wait for work; the last one makes the program ready
 public:
  Waiting(Box& box, int parts) : box_(box), left_(parts) {}
  void count_down() {
    if (left_.fetch_sub(1) == 1) std::atomic_ref(box_.head.ready).store(1, std::memory_order_release);
  }

 private:
  Box& box_;
  std::atomic<int> left_;
};

struct Duty {
  std::filesystem::path dir;  // of `store` and `box`; a part makes further shared files of its own there with new_shared (store.h)
  Box& box;                   // all zero when the parts start; main() writes Head but for what a part finds wrong in a turn
  const uint8_t* store;       // read only, kStoreBytes: records at record_at(layer, card, expert)
  const Factors& factors;
  std::string words;  // the part's own options, the text behind --lane or --keeper
  Waiting& waiting;
  std::stop_token stop;  // when it is asked for, return within a second
};

// Each runs in a thread of its own and starts and joins what further threads it needs. It returns when stop is asked for and
// throws when it cannot go on: main() then stops the other part and ends with 1, and writes Head.fault (101 lane, 102 keeper)
// unless there is one already.
void run_lane(const Duty& duty);    // lane.cpp, declared in lane.h
void run_keeper(const Duty& duty);  // keeper.cpp, declared in keeper.h

}  // namespace v41ram
