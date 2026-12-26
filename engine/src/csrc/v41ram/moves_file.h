// SPDX-License-Identifier: Apache-2.0
// The file `moves` beside `store` and `box`: the protocol's words (moves.h) in shared memory, made by the keeper at every start of v41ram.
// Byte c of it is card c's seat. A worker locks its seat for as long as it lives; the system gives the lock to one process at a time and
// takes it back when that process ends, however it ends. So a server that died is seen without any word of its own.
#pragma once
#include <fcntl.h>
#include <sys/types.h>

#include <atomic>
#include <cerrno>
#include <system_error>

#include "mailbox.h"
#include "moves.h"

namespace v41ram {

using MoveSizes = moves::Sizes<kCards, kLayers, kExperts, 10'000, 1 << 16, 64>;
using MovesFile = moves::Shared<MoveSizes, std::atomic>;
static_assert(std::atomic<uint64_t>::is_always_lock_free && std::atomic<uint32_t>::is_always_lock_free && std::atomic<uint16_t>::is_always_lock_free);

inline struct flock seat_of(int card, short kind) {
  struct flock seat {};
  seat.l_type = kind;
  seat.l_whence = SEEK_SET;
  seat.l_start = card;
  seat.l_len = 1;
  return seat;
}
inline bool take_seat(int fd, int card) {  // false: another process sits there. Never close any descriptor of the file while it is held
  struct flock seat = seat_of(card, F_WRLCK);
  if (fcntl(fd, F_SETLK, &seat) == 0) return true;
  if (errno == EACCES || errno == EAGAIN) return false;
  throw std::system_error(errno, std::generic_category(), "a card's seat in the file moves");
}
inline pid_t seat_holder(int fd, int card) {  // 0: nobody
  struct flock seat = seat_of(card, F_WRLCK);
  if (fcntl(fd, F_GETLK, &seat)) throw std::system_error(errno, std::generic_category(), "a card's seat in the file moves");
  return seat.l_type == F_UNLCK ? 0 : seat.l_pid;
}

}  // namespace v41ram
