// SPDX-License-Identifier: Apache-2.0
// The file `chats` beside `box` and `moves`: which chat a round is of, so that the keeper knows the uses of every chat apart (rule.h). The keeper makes it
// at every start of v41ram, only hosts read and write it. While nobody says anything it holds zeros, and all rounds are those of one chat, number 0.
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "mailbox.h"

namespace v41ram {

struct Chats {
  struct alignas(64) Step { std::atomic<uint64_t> word; };
  Step now[kCards];  // each worker, first thing in each of its steps: how many it has begun << 32 | the chat that this one is for
  alignas(64) std::atomic<uint64_t> round[kSeenRounds];  // card 0's worker before it launches a round: its number (Seen.round) << 32 | its chat; in seen_line(number)

  // Of the step that began last. A worker that asks for the pool has said its step before and says no other until it is answered, and none can be further on:
  // so behind Keeper::hear_loan this is the chat that borrows, whichever card asked first.
  uint32_t newest() const {
    uint64_t word = 0;
    for (const Step& s : now) word = std::max(word, s.word.load(std::memory_order_acquire));
    return uint32_t(word);
  }
  uint32_t of(uint32_t number) const {  // 0: nobody has said
    const uint64_t word = round[seen_line(number)].load(std::memory_order_acquire);
    return uint32_t(word >> 32) == number ? uint32_t(word) : 0;
  }
  void clear() {
    for (Step& s : now) s.word.store(0, std::memory_order_relaxed);
    for (auto& r : round) r.store(0, std::memory_order_release);
  }
};
static_assert(std::atomic<uint64_t>::is_always_lock_free && sizeof(Chats) == 64 * kCards + 8 * kSeenRounds);
// Card 0's worker learns from the box how many rounds have run before it names the first (v41ram/chats.py).
static_assert(offsetof(Box, seen) == 139'264 && sizeof(Seen) == 128 && offsetof(Seen, round) == 76);

}  // namespace v41ram
