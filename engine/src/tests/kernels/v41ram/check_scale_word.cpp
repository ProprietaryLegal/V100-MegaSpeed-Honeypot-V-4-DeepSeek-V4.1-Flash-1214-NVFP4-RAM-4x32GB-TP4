// SPDX-License-Identifier: Apache-2.0
// g++ -std=c++20 -O2 -Wall -Wextra -Icsrc/v41ram tests/kernels/v41ram/check_scale_word.cpp -o t && ./t
#include <cstdio>
#include <random>

#include "scale_word.h"

using namespace v41ram;

// By hand: 119 119 120 118: the smallest field is 6; steps 1 1 2 0. 6 | 1 << 4 | 1 << 7 | 2 << 10 = 6 + 16 + 128 + 2048.
constexpr uint8_t kFour[] = {119, 119, 120, 118};
static_assert(word_of(kFour, 4, 1) == 2198);
static_assert(byte_at(2198, 0) == 119 && byte_at(2198, 1) == 119 && byte_at(2198, 2) == 120 && byte_at(2198, 3) == 118);
constexpr uint8_t kWide[] = {115, 123};  // eight steps: no word
static_assert(word_of(kWide, 2, 1) == 0);
constexpr uint8_t kLow[] = {112, 113};  // a field of 0 is no power of two in FP16
static_assert(word_of(kLow, 2, 1) == 0);

int main() {
  std::mt19937 random(1225);
  long fit = 0, not_fit = 0;
  for (int n = 0; n < 2'000'000; ++n) {
    uint8_t bytes[kStretch * 3];
    const int count = 1 + random() % kStretch, stride = 1 + random() % 3, least = 108 + random() % 22, width = 1 + random() % 9;
    int low = 255, high = 0;
    for (int j = 0; j < count; ++j) {
      const int b = least + random() % width;
      bytes[j * stride] = uint8_t(b);
      low = b < low ? b : low, high = b > high ? b : high;
    }
    const uint64_t word = word_of(bytes, count, stride);
    const bool may = low >= 113 && low <= 127 && high - low <= 7;
    if ((word != 0) != may) return std::printf("WRONG: %d to %d taken for %s\n", low, high, word ? "a stretch" : "none"), 1;
    (may ? fit : not_fit)++;
    if (may)
      for (int j = 0; j < count; ++j)
        if (byte_at(word, j) != bytes[j * stride]) return std::printf("WRONG: scale %d of %d\n", j, count), 1;
  }
  std::printf("PASS %ld stretches came back byte for byte, %ld were refused\n", fit, not_fit);
  return fit < 100'000 || not_fit < 100'000;
}
