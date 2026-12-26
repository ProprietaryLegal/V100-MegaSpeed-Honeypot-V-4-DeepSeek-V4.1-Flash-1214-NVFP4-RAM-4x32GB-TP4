// SPDX-License-Identifier: Apache-2.0
// The program learns how much of the missing experts the cards should take (share.h), from who waited for whom: a turn costs as long as the later of
// the two, so both should be through at the same moment.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

#include "share.h"

namespace v41ram {

class Learned {
 public:
  // What a block of an expert costs, us: the cards 261,120 bytes over PCIe at 6.9 GB/s, the program an eighteenth of its 285 for a row (measured,
  // one server's times). They only say how far a step goes; where it ends is who waits.
  static constexpr double kCards = 38, kProgram = 16;
  static constexpr double kAnswer = 2;      // us from the program's last word until the cards see it
  static constexpr double kPace = 1.0 / 16;  // of the way to what the last turn would have wanted
  static constexpr double kFarthest = 8;    // quarters: what one turn, held up by something else, may want at most

  Learned() { quarters_.fill(18); }
  explicit Learned(const Table& start) { std::copy(start.quarters, start.quarters + kKinds, quarters_.begin()); }

  // A turn whose `experts` missing experts were divided so that the cards had `blocks` of all their blocks; us from the bell to the program's answer
  // and to the moment when the last card had done its own part.
  void turn(int kind, int experts, int blocks, double program, double cards) {
    const double wait = program + kAnswer - cards;  // of the cards for the program; below 0: the program was first
    // A block too many costs kCards, one too few kProgram: so the first counts more.
    const double weight = wait < 0 ? kCards / kProgram : 1;
    const double wanted = 4 * wait / (experts * (kCards + kProgram)) + 4.0 * blocks / experts - quarters_[kind];
    quarters_[kind] = std::clamp(quarters_[kind] + kPace * weight * std::clamp(wanted, -kFarthest, kFarthest), 0.0, 4.0 * kParts);
  }
  Table table() const {
    Table t{};
    for (int k = 0; k < kKinds; ++k) t.quarters[k] = static_cast<uint8_t>(std::lround(quarters_[k]));
    return t;
  }

 private:
  std::array<double, kKinds> quarters_;
};

}  // namespace v41ram
