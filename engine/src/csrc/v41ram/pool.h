// SPDX-License-Identifier: Apache-2.0
// Where the pool's launches read and write. Plain functions: card.cu forms its addresses with them, and the proof on the processor
// (tests/v41ram/check_addresses.cpp) walks through every one of them.
//
// The pool is one block of places, a place one record of the store (mailbox.h): one card's quarter of one expert, any layer's. Which
// expert lies where says a table [layers][385]; a place's number, or the number of places for an expert that is not on the cards.
#pragma once
#include "mailbox.h"
#include "scale_word.h"

#ifdef __CUDACC__
#define V41_POOL __host__ __device__ __forceinline__ constexpr
#else
#define V41_POOL constexpr
#endif

namespace v41ram {

// A multiply's weights: N columns in tiles of 32, K in groups of 16 codes. A lane reads 8 bytes a group, and a word of up to 20 scales, one
// scale for two groups (scale_word.h).
struct Up {  // gate over up
  static constexpr int K = kHidden, N = 2 * kInter, Groups = K / 16, Tiles = N / 32, Words = Groups / 2 / kStretch;
  static constexpr size_t CodesAt = kUpCodesAt, ScalesAt = kUpScalesAt, Codes = kUpCodes, Scales = kUpScales;
};
struct Down {
  static constexpr int K = kInter, N = kHidden, Groups = K / 16, Tiles = N / 32, Words = 1;
  static constexpr size_t CodesAt = kDownCodesAt, ScalesAt = kDownScalesAt, Codes = kDownCodes, Scales = kDownScales;
};
static_assert(size_t(Up::Tiles) * Up::Groups * 32 * 8 == Up::Codes && size_t(Up::Tiles) * Up::Words * 32 * 8 == Up::Scales && Up::Words * 2 * kStretch == Up::Groups);
static_assert(size_t(Down::Tiles) * Down::Groups * 32 * 8 == Down::Codes && size_t(Down::Tiles) * Down::Words * 32 * 8 == Down::Scales && 2 * kStretch >= Down::Groups);
static_assert(kRecord % 128 == 0);

// Bytes from the pool's start: 64 bits, for 947 places are 4 GB.
V41_POOL int64_t place_at(int place) { return static_cast<int64_t>(place) * static_cast<int64_t>(kRecord); }
// Within a place's codes and within its words, in units of 8 bytes.
template <class M> V41_POOL int code_at(int tile, int group, int lane) { return (tile * M::Groups + group) * 32 + lane; }
template <class M> V41_POOL int word_at(int tile, int stretch, int lane) { return (tile * M::Words + stretch) * 32 + lane; }

// The same from the pool's start, where a tile's codes and words begin: 32 bits hold them for up to kMaxPlaces.
constexpr int kMaxPlaces = static_cast<int>((uint64_t{1} << 32) / (kRecord / 8));  // 7,570, 34 GB
static_assert(kRecord % 8 == 0 && kUpScalesAt % 8 == 0 && kDownCodesAt % 8 == 0 && kDownScalesAt % 8 == 0);
template <class M> V41_POOL uint32_t codes_from(int place, int tile) { return static_cast<uint32_t>(place) * static_cast<uint32_t>(kRecord / 8) + static_cast<uint32_t>(M::CodesAt / 8 + tile * M::Groups * 32); }
template <class M> V41_POOL uint32_t words_from(int place, int tile) { return static_cast<uint32_t>(place) * static_cast<uint32_t>(kRecord / 8) + static_cast<uint32_t>(M::ScalesAt / 8 + tile * M::Words * 32); }

// Scale j of a word as FP16 twice: 2 to the power its field - 15, its mantissa 0.
constexpr uint32_t kFieldTwice = 0x04000400u;
V41_POOL uint32_t scale_twice(uint64_t word, int j) { return field_at(word, j) * kFieldTwice; }

// A round's buffers, in FP16 numbers: the rows of a layer (kHidden each), a route's gate and up, its activation, its result.
V41_POOL int row_at(int row, int column) { return row * kHidden + column; }
V41_POOL int gate_at(int route, int column) { return route * Up::N + column; }
V41_POOL int inter_at(int route, int column) { return route * kInter + column; }

// A card's quarter of the rows in units of 16 bytes, for thread t: in the rows, and in Ask.x[card] and Answer.y[card].
constexpr int kEight = kHidden / 8, kQuarterEight = kQuarter / 8;
V41_POOL int own_at(int card, int t) { return t / kQuarterEight * kEight + card * kQuarterEight + t % kQuarterEight; }

}  // namespace v41ram
