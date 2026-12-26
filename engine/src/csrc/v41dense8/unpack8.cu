// SPDX-License-Identifier: Apache-2.0
// VLLM_V41_DENSE8: DeepSeek's own 8-bit matrix (E4M3, a power of two for each 32 x 32 block) to row-major FP16 in one pass, or two side by side.
//
// The codes lie as draft_pack.pack_dense8 lays them for the six-row kernel: [tile of 32 outputs][group of 16 inputs][lane], 16 codes a lane.
// A code becomes FP16 by moving its bits, which gives its value times 2^-8, subnormal codes too; one exact multiply by the block's power of two
// (and the 2^8) gives the weight. Nothing is rounded: the binding refuses a scale with which a weight would not be a FP16 number.
//
// The output has a row for each input and a column for each output: x [rows, inputs] times it is the product. A thread makes two neighbouring
// columns, so a warp writes whole lines of 128 bytes.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

struct Bank {
  const uint4* codes;
  const uint8_t* scale;
  int64_t n;  // outputs
};
struct Args {
  half* out;
  int64_t ld;  // FP16 words from one row of out to the next
  Bank bank[2];
  int64_t k;  // inputs
};

namespace {
constexpr int Rows = 64, Blocks = Rows / 32, Groups = Rows / 16;  // what a warp makes of its two tiles
constexpr uint32_t Low = 0x5410, High = 0x7632;                   // the low, the high halves of two words, side by side

__device__ __forceinline__ half2 as_half2(uint32_t v) { return __halves2half2(__ushort_as_half(uint16_t(v)), __ushort_as_half(uint16_t(v >> 16))); }
__device__ __forceinline__ uint32_t word(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

__global__ void unpack8(Args a) {
  const int first = a.bank[0].n / 32, tiles = first + a.bank[1].n / 32, pairs = (tiles + 1) / 2, parts = a.k / Rows;
  const int unit = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (unit >= pairs * parts) return;
  const int part = unit / pairs, column = unit % pairs * 32 + threadIdx.x % 32, tile = column / 16, c = column % 16 * 2;
  if (tile >= tiles) return;
  const bool second = tile >= first;
  const int64_t own = second ? tile - first : tile;
  const int lane = (c & 3) | c >> 3 << 2 | (c & 4) << 2;  // its neighbour's is the next one
  const uint4* from = (second ? a.bank[1].codes : a.bank[0].codes) + (own * (a.k / 16) + part * Groups) * 32 + lane;
  const uint8_t* scale = (second ? a.bank[1].scale : a.bank[0].scale) + own * (a.k / 32) + part * Blocks;
  uint4 left[Groups], right[Groups];
#pragma unroll
  for (int g = 0; g < Groups; ++g) left[g] = __ldcs(from + g * 32), right[g] = __ldcs(from + g * 32 + 1);
  uint32_t power[Blocks];  // 2^(scale - 127 + 8) as FP16
#pragma unroll
  for (int b = 0; b < Blocks; ++b) power[b] = (__ldcs(scale + b) - 104u) << 10;
  half* at = a.out + int64_t(part) * Rows * a.ld + tile * 32 + c;
#pragma unroll
  for (int g = 0; g < Groups; ++g) {
    const half2 unit_of = as_half2(power[g / 2] | power[g / 2] << 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t x = word(left[g], i), y = word(right[g], i), low = __byte_perm(x, y, Low), high = __byte_perm(x, y, High);
      const uint32_t rows[4] = {low, high, low >> 8, high >> 8};  // bytes 0 and 2 are two neighbouring inputs, bytes 1 and 3 the next two
#pragma unroll
      for (int j = 0; j < 4; ++j, at += a.ld)
        *reinterpret_cast<half2*>(at) = __hmul2_rn(as_half2((rows[j] & 0x007f007f) << 7 | (rows[j] & 0x00800080) << 8), unit_of);
    }
  }
}
}  // namespace

// Bank 1 may be empty (n = 0). warps: in a block.
extern "C" int unpack8_launch(const Args* args, int warps, void* stream) {
  const Args& a = *args;
  const int64_t n = a.bank[0].n + a.bank[1].n;
  bool good = a.k > 0 && a.k % Rows == 0 && a.k <= 1 << 16 && a.bank[0].n > 0 && a.bank[1].n >= 0 && n <= 1 << 16 && a.ld >= n && a.ld % 2 == 0 && a.out &&
              reinterpret_cast<uintptr_t>(a.out) % 4 == 0 && warps > 0 && warps <= 16;
  for (const Bank& b : a.bank) {
    good = good && b.n % 32 == 0;
    if (b.n) good = good && b.codes && b.scale && reinterpret_cast<uintptr_t>(b.codes) % 16 == 0;
  }
  if (!good) return cudaErrorInvalidValue;
  const int units = (n / 32 + 1) / 2 * (a.k / Rows), blocks = (units + warps - 1) / warps;
  unpack8<<<blocks, warps * 32, 0, static_cast<cudaStream_t>(stream)>>>(a);
  return cudaGetLastError();
}
