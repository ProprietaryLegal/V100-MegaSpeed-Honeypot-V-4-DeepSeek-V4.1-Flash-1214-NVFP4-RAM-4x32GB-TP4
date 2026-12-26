// SPDX-License-Identifier: Apache-2.0
// The arithmetic of one expert on this processor: AVX2, FMA and F16C (Zen 2: one 16-bit multiply-add a cycle, two FP32 ones, no VNNI).
// A record's order is mailbox.h's; what happens to a row is lane.h's.
#pragma once
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "mailbox.h"
#include "scale_word.h"

namespace v41ram::kernel {

constexpr int kBlock = 32;                       // inputs that share a power of two, and columns of a tile
constexpr int kUpBlocks = kHidden / kBlock;      // 160 of gate and up
constexpr int kDownBlocks = kInter / kBlock;     // 18 of down, in one card's record
constexpr int kInnerBlocks = kCards * kDownBlocks;  // 72: all inner columns of an expert, a tile of gate and one of up each
constexpr int kOutTiles = kHidden / kBlock;      // 160
constexpr size_t kTileCodes = kBlock * 16;       // bytes of codes for 32 columns and 32 inputs
constexpr size_t kWords = kBlock * 8;            // bytes of the words of 32 columns, for kStretch blocks of 32 inputs
constexpr int stretches(int blocks) { return (blocks + kStretch - 1) / kStretch; }
constexpr int kWordsAhead = 3;  // blocks, some 200 ns: a stretch begins with all four lines of its words
constexpr size_t kLine = 64;

// ---- 32 values as 16-bit integers -----------------------------------------------------------------------------------
// R rows stand side by side for sums(): block after block, in each the R rows' 32 integers, then the worth of a step of each; of one row eight times.
constexpr size_t block_bytes(int rows) { return 64 * rows + 32; }
constexpr size_t steps_at(int rows) { return 64 * rows; }
inline void put_step(uint8_t* block, int rows, int r, float step) {
  if (rows == 1) _mm256_storeu_ps(reinterpret_cast<float*>(block + steps_at(1)), _mm256_set1_ps(step));
  else std::memcpy(block + steps_at(rows) + 4 * r, &step, 4);
}

// The integers lie as the codes do: of 16 inputs k the pairs 0 1 8 9 | 2 3 10 11 | 4 5 12 13 | 6 7 14 15.
// Returned: the worth of one step divided by 512 (a code is held as twice its value in the high byte of a word).
// A value whose magnitude is within 16 times the block's largest keeps all bits of FP16.
inline float quantize(__m256 a, __m256 b, __m256 c, __m256 d, uint8_t* to) {
  const __m256 plain = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 m = _mm256_max_ps(_mm256_max_ps(_mm256_and_ps(a, plain), _mm256_and_ps(b, plain)),
                                 _mm256_max_ps(_mm256_and_ps(c, plain), _mm256_and_ps(d, plain)));
  __m128 h = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
  h = _mm_max_ps(h, _mm_movehl_ps(h, h));
  h = _mm_max_ss(h, _mm_movehdup_ps(h));
  const uint32_t power = _mm_cvtsi128_si32(_mm_castps_si128(h)) & 0x7F800000u;  // of two, at or under the largest value
  if (power < (32u << 23)) {  // under 2^-95: nothing
    std::memset(to, 0, 64);
    return 0.0f;
  }
  const auto as_float = [](uint32_t bits) { return _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128(static_cast<int>(bits)))); };
  const __m256 up = _mm256_set1_ps(as_float((268u << 23) - power));  // 2^14 / power
  const auto whole = [&](__m256 v) { return _mm256_cvtps_epi32(_mm256_mul_ps(v, up)); };
  _mm256_store_si256(reinterpret_cast<__m256i*>(to), _mm256_shuffle_epi32(_mm256_packs_epi32(whole(a), whole(b)), 0xD8));
  _mm256_store_si256(reinterpret_cast<__m256i*>(to + 32), _mm256_shuffle_epi32(_mm256_packs_epi32(whole(c), whole(d)), 0xD8));
  // An infinity or no number among the values: the step is no number, and so are the row's sums.
  return power == 0x7F800000u ? as_float(0x7FC00000u) : as_float(power - (23u << 23));
}

// ---- 32 columns times R rows ----------------------------------------------------------------------------------------
// codes [][2][32 lanes][8], words [][32 lanes][8]: a tile, of which the blocks from `first` on are computed; x as above, from that block on; to
// [R][32] in the columns' own order, the record's factor not applied. A register holds four lanes (columns) of 16 codes. As 16-bit words its four nibble places are the inputs
// (0 1 8 9), (2 3 10 11), (4 5 12 13), (6 7 14 15): the pairs vpmaddwd wants. A code's value sits in the high byte of its
// word, so one register of sums can take all 32 inputs: 16 products of at most 12 * 256 * 32767 in each of its integers.
// The instructions stand in the order they are written (asm volatile): gcc else makes all products first and spills them.
alignas(32) inline constexpr int8_t kTwice[32] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                           0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
// Scale j of a word (scale_word.h) as FP32, for four lanes, each twice: the two bytes that hold its three bits go into the upper half of both of
// the lane's integers, are shifted until the bits are the exponent's lowest, and are added to the exponent of the word's smallest scale.
struct alignas(32) Field {
  int8_t bytes[32];
  int32_t shift[8];
};
inline constexpr std::array<Field, kStretch> kField = [] {
  std::array<Field, kStretch> field{};
  for (int j = 0; j < kStretch; ++j)
    for (int i = 0; i < 8; ++i) {
      const int bit = 4 + 3 * j, from = i % 4 / 2 * 8 + bit / 8;  // the word's place in its half of the register
      const bool next = bit / 8 < 7;
      field[j].bytes[4 * i] = field[j].bytes[4 * i + 1] = -128;
      field[j].bytes[4 * i + 2] = static_cast<int8_t>(from), field[j].bytes[4 * i + 3] = static_cast<int8_t>(next ? from + 1 : -128);
      field[j].shift[i] = 7 - bit % 8;
    }
  return field;
}();
alignas(32) inline constexpr uint32_t kSeven[8] = {7u << 23, 7u << 23, 7u << 23, 7u << 23, 7u << 23, 7u << 23, 7u << 23, 7u << 23};

// What a thread reads for a turn or a guess, in the order in which it computes.
struct Reading {
  struct Range {
    const uint8_t* at;
    long lines;
  };
  std::vector<Range> range;
  size_t now = 0;
  long done = 0;  // lines taken of range[now]

  void clear() { range.clear(), now = 0, done = 0; }
  void add(const uint8_t* at, size_t bytes) { range.push_back({at, static_cast<long>(bytes / kLine)}); }
  bool finished() const { return now == range.size(); }
  template <class F>
  long take(long lines, F&& each) {
    long taken = 0;
    while (taken < lines && now < range.size()) {
      const long n = std::min(lines - taken, range[now].lines - done);
      const uint8_t* p = range[now].at + done * kLine;
      for (long i = 0; i < n; ++i) each(p + i * kLine);
      done += n, taken += n;
      if (done == range[now].lines) ++now, done = 0;
    }
    return taken;
  }
  // Reads them: nothing is left out when the core has too many questions open.
  long read(long lines) {
    __m128i all = _mm_setzero_si128();
    const long n = take(lines, [&](const uint8_t* p) { all = _mm_or_si128(all, _mm_load_si128(reinterpret_cast<const __m128i*>(p))); });
    asm volatile("" : : "x"(all));
    return n;
  }
};

// What sums() asks of the RAM beside its arithmetic (LaneOptions).
struct Beside {
  int near = 0;         // bytes of codes ahead, and the next stretch's words kWordsAhead blocks before it; 0: the processor's own prefetching alone
  bool passing = true;  // into the first cache only, and out of all when used: what the L3 holds for later stays there
  const uint8_t *codes = nullptr, *words = nullptr;  // where the thread reads on behind this tile, its first block and that block's stretch
};

// 32 inputs times 16 columns for one row. The columns' four registers of codes share the loads of the inputs, the sum's end takes scale and step from
// memory: 44 instructions for 64 bytes of codes where the general form has 53. ymm0 to ymm3: the sums; 4 to 6: masks and table; 12 to 15: inputs.
#define V41_INPUTS(A, B, C, D) "vpbroadcastq " A "(%[x]), %%ymm12\n\tvpbroadcastq " B "(%[x]), %%ymm13\n\tvpbroadcastq " C "(%[x]), %%ymm14\n\tvpbroadcastq " D "(%[x]), %%ymm15\n\t"
#define V41_PRODUCTS(CODES)                                                                                                                          \
  "vpand " CODES "(%[codes]), %%ymm4, %%ymm8\n\tvpandn " CODES "(%[codes]), %%ymm4, %%ymm9\n\tvpsrlw $4, %%ymm9, %%ymm9\n\t"                            \
  "vpshufb %%ymm8, %%ymm5, %%ymm8\n\tvpshufb %%ymm9, %%ymm5, %%ymm9\n\t"                                                                             \
  "vpand %%ymm8, %%ymm6, %%ymm10\n\tvpand %%ymm9, %%ymm6, %%ymm11\n\tvpsllw $8, %%ymm8, %%ymm8\n\tvpsllw $8, %%ymm9, %%ymm9\n\t"                       \
  "vpmaddwd %%ymm12, %%ymm8, %%ymm8\n\tvpmaddwd %%ymm13, %%ymm9, %%ymm9\n\tvpmaddwd %%ymm14, %%ymm10, %%ymm10\n\tvpmaddwd %%ymm15, %%ymm11, %%ymm11\n\t"
#define V41_FIRST(CODES, SUM) V41_PRODUCTS(CODES) "vpaddd %%ymm8, %%ymm9, " SUM "\n\tvpaddd %%ymm10, %%ymm11, %%ymm10\n\tvpaddd %%ymm10, " SUM ", " SUM "\n\t"
#define V41_SECOND(CODES, SUM) \
  V41_PRODUCTS(CODES) "vpaddd %%ymm8, %%ymm9, %%ymm8\n\tvpaddd %%ymm10, %%ymm11, %%ymm10\n\tvpaddd %%ymm8, " SUM ", " SUM "\n\tvpaddd %%ymm10, " SUM ", " SUM "\n\t"
#define V41_END(AT, SUM)                                                                                                                             \
  "vmovdqa " AT "(%[words]), %%ymm8\n\tvpshufb (%[field]), %%ymm8, %%ymm8\n\tvpsllvd 32(%[field]), %%ymm8, %%ymm8\n\tvpand %[seven], %%ymm8, %%ymm8\n\t" \
  "vpaddd " AT "(%[least]), %%ymm8, %%ymm8\n\tvmulps 64(%[x]), %%ymm8, %%ymm8\n\tvcvtdq2ps " SUM ", " SUM "\n\t"                                      \
  "vfmadd213ps " AT "(%[total]), %%ymm8, " SUM "\n\tvmovaps " SUM ", " AT "(%[total])\n\t"
struct Bytes8 { char at[8]; };
struct Bytes32 { char at[32]; };
template <class T>
inline const T& in(const void* p) { return *static_cast<const T*>(p); }

alignas(32) inline constexpr uint8_t kLow[32] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15};
alignas(32) inline constexpr uint16_t kHigh[16] = {0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00, 0xFF00};

inline void one_row(const uint8_t* codes, const uint8_t* words, const uint8_t* x, const Field& field, const __m256i* least, __m256* total) {
  asm volatile(
      "vmovdqa %[low], %%ymm4\n\tvmovdqa %[twice], %%ymm5\n\tvmovdqa %[high], %%ymm6\n\t"  //
      V41_INPUTS("0", "8", "16", "24") V41_FIRST("0", "%%ymm0") V41_FIRST("32", "%%ymm1") V41_FIRST("64", "%%ymm2") V41_FIRST("96", "%%ymm3")
      V41_INPUTS("32", "40", "48", "56") V41_SECOND("256", "%%ymm0") V41_SECOND("288", "%%ymm1") V41_SECOND("320", "%%ymm2") V41_SECOND("352", "%%ymm3")
      V41_END("0", "%%ymm0") V41_END("32", "%%ymm1") V41_END("64", "%%ymm2") V41_END("96", "%%ymm3")
      :
      : [codes] "r"(codes), [x] "r"(x), [words] "r"(words), [field] "r"(&field), [least] "r"(least), [total] "r"(total), [low] "m"(in<Bytes32>(kLow)), [high] "m"(in<Bytes32>(kHigh)),
        [twice] "m"(in<Bytes32>(kTwice)), [seven] "m"(in<Bytes32>(kSeven))
      : "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}

#undef V41_INPUTS
#undef V41_PRODUCTS
#undef V41_FIRST
#undef V41_SECOND
#undef V41_END

template <int R>
inline void sums(const uint8_t* codes, const uint8_t* words, int first, int blocks, const uint8_t* x, float* to, const Beside& beside) {
  alignas(32) __m256 total[8][R];
  for (auto& quad : total)
    for (auto& t : quad) t = _mm256_setzero_ps();
  const __m256i low = _mm256_set1_epi8(0x0F), high = _mm256_set1_epi16(static_cast<int16_t>(0xFF00));
  const __m256i twice = _mm256_load_si256(reinterpret_cast<const __m256i*>(kTwice));
  alignas(32) __m256i least[8];  // the exponents of a stretch's smallest scales
  const auto open = [&] {
    for (int quad = 0; quad < 8; ++quad) {
      const __m256i low4 = _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i*>(words + 32 * quad)), _mm256_set1_epi64x(15));
      least[quad] = _mm256_slli_epi32(_mm256_add_epi32(_mm256_shuffle_epi32(low4, 0xA0), _mm256_set1_epi32(112)), 23);
    }
  };
  int j = first % kStretch;  // the block's scale in its word
  const int ask_words = std::max(j, std::min(first + blocks, kStretch) - kWordsAhead);  // the block of a stretch that asks the RAM for the next one's words
  const int last_own = blocks - beside.near / static_cast<int>(kTileCodes);  // from here on `near` lies in the next tile
  codes += first * kTileCodes, words += first / kStretch * kWords;
  open();
  for (int b = 0; b < blocks; ++b, ++j, codes += kTileCodes, x += block_bytes(R)) {
    if (j == kStretch) j = 0, words += kWords, open();
    if (beside.near) {
      const auto* then = reinterpret_cast<const char*>(b < last_own ? codes + beside.near : beside.codes + (b - last_own) * kTileCodes);
      const auto* then_words = reinterpret_cast<const char*>(b + kStretch - j < blocks ? words + kWords : beside.words);
      if (beside.passing) {
        if (j == ask_words)
          for (size_t at = 0; at < kWords; at += kLine) _mm_prefetch(then_words + at, _MM_HINT_NTA);
#pragma GCC unroll 8
        for (int line = 0; line < 8; ++line) _mm_prefetch(then + kLine * line, _MM_HINT_NTA);
      } else {
        if (j == ask_words)
          for (size_t at = 0; at < kWords; at += kLine) _mm_prefetch(then_words + at, _MM_HINT_T0);
#pragma GCC unroll 8
        for (int line = 0; line < 8; ++line) _mm_prefetch(then + kLine * line, _MM_HINT_T0);
      }
    }
    if constexpr (R == 1) {
      one_row(codes, words, x, kField[j], least, &total[0][0]), one_row(codes + 128, words + 128, x, kField[j], least + 4, &total[4][0]);
      continue;
    }
#pragma GCC unroll 8
    for (int quad = 0; quad < 8; ++quad) {
      __m256i sum[R];
#pragma GCC unroll 2
      for (int half = 0; half < 2; ++half) {
        __m256i w0, w1, w2, w3;  // the four nibble places
        asm volatile(
            "vpand %[codes], %[low], %[a]\n\tvpandn %[codes], %[low], %[b]\n\tvpsrlw $4, %[b], %[b]\n\t"
            "vpshufb %[a], %[twice], %[a]\n\tvpshufb %[b], %[twice], %[b]\n\t"
            "vpand %[a], %[high], %[c]\n\tvpand %[b], %[high], %[d]\n\tvpsllw $8, %[a], %[a]\n\tvpsllw $8, %[b], %[b]"
            : [a] "=&x"(w0), [b] "=&x"(w1), [c] "=&x"(w2), [d] "=&x"(w3)
            : [codes] "m"(in<Bytes32>(codes + 256 * half + 32 * quad)), [low] "x"(low), [high] "x"(high), [twice] "x"(twice));
#pragma GCC unroll 6
        for (int r = 0; r < R; ++r) {
          const uint8_t* at = x + 64 * r + 32 * half;
          __m256i p;
          if (half == 0)
            asm volatile("vpbroadcastq %[m], %[s]\n\tvpmaddwd %[s], %[w], %[s]" : [s] "=&x"(sum[r]) : [m] "m"(in<Bytes8>(at)), [w] "x"(w0));
          else
            asm volatile("vpbroadcastq %[m], %[p]\n\tvpmaddwd %[p], %[w], %[p]\n\tvpaddd %[p], %[s], %[s]"
                         : [p] "=&x"(p), [s] "+x"(sum[r]) : [m] "m"(in<Bytes8>(at)), [w] "x"(w0));
          asm volatile(
              "vpbroadcastq %[m1], %[p]\n\tvpmaddwd %[p], %[w1], %[p]\n\tvpaddd %[p], %[s], %[s]\n\t"
              "vpbroadcastq %[m2], %[p]\n\tvpmaddwd %[p], %[w2], %[p]\n\tvpaddd %[p], %[s], %[s]\n\t"
              "vpbroadcastq %[m3], %[p]\n\tvpmaddwd %[p], %[w3], %[p]\n\tvpaddd %[p], %[s], %[s]"
              : [p] "=&x"(p), [s] "+x"(sum[r])
              : [m1] "m"(in<Bytes8>(at + 8)), [m2] "m"(in<Bytes8>(at + 16)), [m3] "m"(in<Bytes8>(at + 24)), [w1] "x"(w1), [w2] "x"(w2), [w3] "x"(w3));
        }
      }
      __m256 scale;
      asm volatile("vmovdqa %[words], %[s]\n\tvpshufb %[bytes], %[s], %[s]\n\tvpsllvd %[shift], %[s], %[s]\n\tvpand %[seven], %[s], %[s]\n\tvpaddd %[least], %[s], %[s]"
                   : [s] "=&x"(scale)
                   : [words] "m"(in<Bytes32>(words + 32 * quad)), [bytes] "m"(in<Bytes32>(kField[j].bytes)), [shift] "m"(in<Bytes32>(kField[j].shift)), [seven] "m"(in<Bytes32>(kSeven)),
                     [least] "m"(least[quad]));
#pragma GCC unroll 6
      for (int r = 0; r < R; ++r) {
        __m256 worth, y;
        asm volatile("vbroadcastss %[step], %[f]\n\tvcvtdq2ps %[s], %[y]\n\tvmulps %[scale], %[f], %[f]\n\tvfmadd213ps %[t], %[f], %[y]\n\tvmovaps %[y], %[t]"
                     : [f] "=&x"(worth), [y] "=&x"(y), [t] "+m"(total[quad][r])
                     : [step] "m"(in<float>(x + steps_at(R) + 4 * r)), [s] "x"(sum[r]), [scale] "x"(scale));
      }
    }
  }
  // Lanes 4q to 4q + 3 are the columns 8q to 8q + 3, and for q >= 4 the columns 8(q - 4) + 4 to 8(q - 4) + 7.
  for (int r = 0; r < R; ++r)
    for (int q = 0; q < 4; ++q) {
      const __m256d pairs = _mm256_castps_pd(_mm256_hadd_ps(total[q][r], total[q + 4][r]));
      _mm256_storeu_ps(to + kBlock * r + 8 * q, _mm256_castpd_ps(_mm256_permute4x64_pd(pairs, 0xD8)));
    }
}
using Sums = void (*)(const uint8_t*, const uint8_t*, int, int, const uint8_t*, float*, const Beside&);
inline constexpr Sums kSums[kRows + 1] = {nullptr, sums<1>, sums<2>, sums<3>, sums<4>, sums<5>, sums<6>};

// ---- silu(min(g, 10)) * clamp(u, -10, 10) ----------------------------------------------------------------------------
inline __m256 exp8(__m256 x) {  // Cephes' expf: under 2 units in the last place between -87 and 88
  x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
  const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), x);
  x = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), x);
  __m256 p = _mm256_set1_ps(1.9875691500e-4f);
  for (const float c : {1.3981999507e-3f, 8.3334519073e-3f, 4.1665795894e-2f, 1.6666665459e-1f, 5.0000001201e-1f, 1.0f, 1.0f})
    p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(c));
  return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23)));
}
inline __m256 inner(__m256 g, __m256 u) {
  const __m256 ten = _mm256_set1_ps(10.0f);
  g = _mm256_min_ps(ten, g);  // the second operand comes back when one is no number: it stays one, as on the card
  u = _mm256_max_ps(_mm256_set1_ps(-10.0f), _mm256_min_ps(ten, u));
  const __m256 less = _mm256_xor_ps(g, _mm256_set1_ps(-0.0f));
  return _mm256_mul_ps(_mm256_div_ps(g, _mm256_add_ps(_mm256_set1_ps(1.0f), exp8(less))), u);
}

}  // namespace v41ram::kernel
