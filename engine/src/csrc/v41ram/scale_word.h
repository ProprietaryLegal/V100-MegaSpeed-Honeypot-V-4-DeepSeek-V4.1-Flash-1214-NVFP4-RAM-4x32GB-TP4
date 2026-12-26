// SPDX-License-Identifier: Apache-2.0
// Up to twenty scales of one column in eight bytes, exactly. One header for g++ and nvcc.
//
// A scale is a power of two for 32 weights, held by the checkpoint as a byte b (2 to the power b - 127). As FP16 its exponent field is b - 112
// and its mantissa 0. In every stretch of 20 scales of a column (gate and up: 160 scales, eight stretches; down: 18, one stretch) of every
// routed expert of DeepSeek-V4.1-Flash-1214 the largest is at most 6 steps above the smallest (measured, all 880,803,840 stretches). So a
// stretch is one word:  bits 0 to 3: the smallest exponent field, 1 to 15;  bits 4 + 3 j to 6 + 3 j: how far scale j lies above it, 0 to 7.
// A byte a scale was 5.9 % of an expert; the words are 2.5 %, an expert is 3.4 % smaller.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define V41_WORD __host__ __device__ __forceinline__ constexpr
#else
#define V41_WORD constexpr
#endif

namespace v41ram {

constexpr int kStretch = 20;

// Scale j's exponent field in FP16.
V41_WORD uint32_t field_at(uint64_t word, int j) { return static_cast<uint32_t>(word & 15) + (static_cast<uint32_t>(word >> (4 + 3 * j)) & 7); }
// The byte it was.
V41_WORD uint8_t byte_at(uint64_t word, int j) { return static_cast<uint8_t>(112 + field_at(word, j)); }

// `count` bytes, `stride` apart, as one word; 0, which is no stretch's word, where they do not fit.
constexpr uint64_t word_of(const uint8_t* bytes, int count, int stride) {
  uint8_t least = 255, most = 0;
  for (int j = 0; j < count; ++j) {
    const uint8_t b = bytes[j * stride];
    if (b < least) least = b;
    if (b > most) most = b;
  }
  if (count < 1 || count > kStretch || least < 113 || least > 127 || most - least > 7) return 0;
  uint64_t word = least - 112;
  for (int j = 0; j < count; ++j) word |= uint64_t(bytes[j * stride] - least) << (4 + 3 * j);
  return word;
}

}  // namespace v41ram
