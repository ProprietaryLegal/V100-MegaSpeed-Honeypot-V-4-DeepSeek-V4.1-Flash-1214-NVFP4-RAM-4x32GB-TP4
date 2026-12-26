// On the CPU: every place a launch of v41board.cu can form, for each size class, block, step and thread.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
static long places_checked = 0;
static bool walk(int64_t most, int64_t bytes, int unit, uint32_t before) {  // one part of `bytes` in a trade of `most`
  const int pieces = static_cast<int>((most + Piece - 1) / Piece), blocks = pieces < Blocks ? pieces : Blocks, steps = Piece / (Threads * unit);
  std::vector<unsigned char> met(bytes, 0);
  for (int block = 0; block < blocks; ++block) {
    uint32_t turn = before;
    for (int piece = block; piece < pieces; piece += blocks) {
      ++turn;
      for (int s = 0; s < steps; ++s)
        for (int t = 0; t < Threads; ++t) {
          const int64_t at = place(piece, s, t, unit);
          const int in = slot(turn, block, s, t, unit);
          if (in < 0 || in + unit > Banks * Blocks * Piece || in % Piece != at % Piece || in / Piece != static_cast<int>(turn % Banks) * Blocks + block) { printf("BAD slot %d\n", in); return false; }
          if (at >= bytes) continue;
          if (at < 0 || at + unit > bytes || in % unit || at % unit) { printf("BAD place %ld of %ld, unit %d\n", long(at), long(bytes), unit); return false; }
          for (int i = 0; i < unit; ++i) if (met[at + i]++) { printf("BAD twice %ld\n", long(at)); return false; }
          ++places_checked;
        }
    }
  }
  for (auto m : met) if (m != 1) { printf("BAD: a byte of %ld is not met\n", long(bytes)); return false; }
  return true;
}
static bool order(uint32_t numbers, bool small) {  // against the rule written out (v41_board.py channels()): channels, then four pieces each
  const int64_t bytes = 2 * int64_t{numbers};
  const int channels = !small || bytes / 16384 > 12 ? 12 : bytes < 16384 ? 1 : static_cast<int>(bytes / 16384);
  int64_t traffic = small ? 8 * bytes / channels : 2 * bytes / 12;
  if (small && traffic < 16384) traffic = 16384;
  const uint32_t channel = static_cast<uint32_t>((traffic + 16383) / 16384 * (small ? 1024 : 4096));
  for (uint32_t x = numbers; x < numbers + 136; x += 8) {  // what fills the last unit, and a sum of a few numbers up to 128
    const int p = piece_of(x, numbers, channel, channels - 1);
    if (p < 0 || p > 47) { printf("BAD piece %d behind %u numbers\n", p, numbers); return false; }
  }
  for (int c = 0; c < channels; ++c)
    for (int k = 0; k < 4; ++k) {
      const int64_t begin = int64_t{c} * channel, left = int64_t{numbers} - begin, count = left < channel || c == channels - 1 ? left : channel;
      if (count <= 0) continue;
      const int64_t size = (count + 31) / 32 * 8, a = begin + k * size, b = begin + (k == 3 ? count : (k + 1) * size < count ? (k + 1) * size : count);
      for (int64_t x : {a, a + 8, (a + b) / 16 * 8, (b - 1) / 8 * 8})
        if (a < b && x >= a && x < b) {
          const int p = piece_of(static_cast<uint32_t>(x), numbers, channel, channels - 1);
          if (p != 4 * c + k || p > 47) { printf("BAD piece %d for number %ld of %u\n", p, long(x), numbers); return false; }
          ++places_checked;
        }
    }
  return true;
}
int main() {
  std::mt19937_64 rng(1223);
  for (int64_t n = 1; n <= 9000; ++n)
    for (int unit : {16, 4, 1})
      if (n % unit == 0 && !walk(n, n, unit, static_cast<uint32_t>(rng()))) return 1;
  for (int64_t n : {int64_t{Blocks} * Piece - 16, int64_t{Blocks} * Piece, int64_t{Blocks} * Piece + 16, int64_t{2} * Blocks * Piece + 4096, int64_t{205} * 10240, int64_t{1024} * 10240, int64_t{4096} * 10240, int64_t{64} << 20})
    for (int unit : {16, 4}) if (!walk(n, n, unit, 0xfffffffeu)) return 1;  // the count goes round
  for (int i = 0; i < 300; ++i) {
    const int unit = i % 3 == 0 ? 16 : i % 3 == 1 ? 4 : 1;
    const int64_t most = static_cast<int64_t>(rng() % (unit == 1 ? 600000 : 12000000) + unit) / unit * unit, less = static_cast<int64_t>(rng() % most) / unit * unit;
    if (!walk(most, most, unit, i) || !walk(most, less, unit, i)) return 1;  // the last card's part may be short
  }
  for (int rows = 1; rows <= 4096; ++rows) if (!order(rows * 5120u, false)) return 1;
  for (uint32_t n = 1; n <= 450000; ++n) if (!order(n, true) || (n >= 200000 && !order(n, false))) return 1;
  for (int i = 0; i < 200000; ++i) if (!order(static_cast<uint32_t>(rng() % (40u << 20) + 200000), false)) return 1;
  printf("%ld places, each inside its part and its slot and met once; NCCL's piece of a number as the rule says it\n", places_checked);
  printf("box %zu bytes\n", sizeof(Box));
}
