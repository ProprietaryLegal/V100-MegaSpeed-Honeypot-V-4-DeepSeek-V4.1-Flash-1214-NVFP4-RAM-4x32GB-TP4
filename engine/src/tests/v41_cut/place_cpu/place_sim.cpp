// csrc/v41place/place.cu on the CPU, every buffer at its exact size: place_sim ROWS WIDTH LIVE TILE FIRST COUNT PART SEED [mild]
// Reference: a plain model written from today's description (partials of eight heads in the ilp4 order; a tile's sum as the engine or as NCCL adds it), not from the kernel.
#include "cuda_fp16.h"
#include "cuda_runtime.h"
#include "../../../csrc/v41place/place.cu"
using namespace v41place;
template <class T> T* exact(size_t n) { void* p = nullptr; if (posix_memalign(&p, 256, n * sizeof(T) ? n * sizeof(T) : 1)) abort(); return static_cast<T*>(p); }
constexpr float Value[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
float r16(float x) { return f16(__float2half_rn(x)); }

int main(int argc, char** argv) {
  int a[8];
  for (int i = 0; i < 8; i++) a[i] = atoi(argv[i + 1]);
  const auto [rows, width, live, tile, first, count, part, seed] = a;
  const bool mild_only = argc > 9;
  std::mt19937 g(seed);
  sim::draw.seed(seed);
  std::normal_distribution<float> n01;
  half *q[4], *w[4];
  auto* asked = exact<uint8_t>(size_t(rows) * 4 * AskBytes);
  uint32_t status = 0;
  for (int c = 0; c < 4; c++) {
    q[c] = exact<half>(size_t(rows) * 1024), w[c] = exact<half>(size_t(rows) * 8);
    for (size_t i = 0; i < size_t(rows) * 32; i++) {  // a group of 32 numbers
      const int kind = g() % 16, e = kind == 0 ? -20 + int(g() % 12) : kind == 1 ? -90 : -6 + int(g() % 6);
      const int most = kind == 2 ? 1 + g() % 7 : 7;  // groups whose greatest code is a small one
      for (int d = 0; d < 32; d++) {
        const unsigned r = g();
        const float v = Value[(r & 7) % (most + 1)] * ldexpf(1.f, e);
        q[c][i * 32 + d] = __float2half_rn(kind == 1 ? 0.f : r & 8 ? -v : v);
      }
    }
    for (size_t i = 0; i < size_t(rows) * 8; i++) w[c][i] = __float2half_rn(n01(g) * 0.1f + 0.05f);
    // Four partials whose sum lies half way between two FP16 numbers but for two tiny ones: added in FP32 the order decides. Other data show no order but NCCL's.
    for (int x = 1; x < rows; x += 2) {
      constexpr float Role[4] = {1024.f, 0.5f, 1.f / 16384, 1.f / 16384};
      for (int d = 0; d < 1024; d++) q[c][size_t(x) * 1024 + d] = __float2half_rn(d == 0 ? 1.f : 0.f);
      for (int h = 0; h < 8; h++) w[c][size_t(x) * 8 + h] = __float2half_rn(h == 0 ? Role[(c + x / 2) & 3] : 0.f);
    }
    gridDim = {rows, 1, 1};
    for (int x = 0; x < rows; x++) {
      if (x > 3 && x < first - 1) continue;  // the rows nobody looks at
      blockIdx = {x, 0, 0};
      sim::body = [&] { ask(asked + size_t(c) * rows * AskBytes, q[c], reinterpret_cast<const uint4*>(w[c]), &status); };
      sim::block(256);
      for (int h = 0; h < 8; h++)
        for (int d = 0; d < 128; d++) {
          const uint8_t* r = asked + (size_t(c) * rows + x) * AskBytes + h * KeyBytes;
          const int code = r[d / 2] >> (4 * (d & 1)) & 15;
          const float v = Value[code & 7] * ldexpf(1.f, r[64 + d / 32] - 127), want = f16(q[c][(size_t(x) * 8 + h) * 128 + d]);
          if ((code & 8 ? -v : v) != want) { printf("ask: row %d head %d number %d: %g for %g\n", x, h, d, code & 8 ? -v : v, want); return 1; }
        }
    }
  }
  if (status) { printf("ask refused its own codes\n"); return 1; }
  auto* keys = exact<uint8_t>(size_t(live) * KeyBytes);
  for (int key = 0; key < live; key++) {
    uint8_t* row = keys + size_t(key) * KeyBytes;
    const bool mild = mild_only || key / 64 % 2 == 0;
    const int kind = g() % 8;
    for (int group = 0; group < 4; group++) {
      int e = kind == 0 ? 101 + g() % 14 : kind == 1 ? 1 + g() % 141 : 120 + g() % 9;
      if (mild && e >= 101 && e < 113) e += 12;
      row[64 + group] = e;
      for (int i = 0; i < 16; i++) row[16 * group + i] = e < 101 ? g() & 0x88 : g();
    }
  }
  const int stride = (width + 63) / 64 * 64, all = stride / 64;
  Step s{};
  s.ask = asked, s.keys = keys, s.rows = rows, s.width = width, s.live = live, s.stride = stride, s.first = first, s.count = count, s.part = part, s.tile = tile, s.wired = 4 << 20;
  int perm[48][4];
  for (int i = 0; i < 48; i++) {
    int o[4] = {0, 1, 2, 3};
    std::shuffle(o, o + 4, g);
    if (o[0] > o[1]) std::swap(o[0], o[1]);
    for (int k = 0; k < 4; k++) perm[i][k] = o[k];
    s.wires.code[i] = o[0] | o[1] << 2 | o[2] << 4 | o[3] << 6;
  }
  half* out[4];
  for (int c = 0; c < 4; c++) {
    out[c] = exact<half>(size_t(part) * stride);
    for (size_t i = 0; i < size_t(part) * stride; i++) out[c][i].bits = 0x7D5B;
    s.out[c] = reinterpret_cast<char*>(out[c]);
  }
  // today's order at number `at` of a tile of `numbers`: its cards, and whether NCCL adds
  auto today = [&](int64_t at, int64_t numbers, bool& wire) {
    std::vector<int> o = {0, 1, 2, 3};
    wire = numbers * 2 >= (8 << 20) || numbers % 8;
    if (wire) {
      int64_t unit = 0;
      while (unit * 12 < numbers) unit += 4096;
      const int64_t channel = std::min<int64_t>(at / unit, 11), begin = channel * unit, size = (channel == 11 ? numbers : begin + unit) - begin;
      int64_t quarter = 0;
      while (quarter * 4 < size) quarter += 8;
      const int64_t k = (at - begin) / quarter;
      for (int i = 0; i < 4; i++) o[i] = perm[channel * 4 + k][i];
    } else if (numbers * 2 >= 512 * 1024) {
      const int64_t packs = numbers / 8, p = std::min<int64_t>(at / 8 / (packs / 4), 3);
      for (int i = 0; i < 4; i++) o[i] = (p + i) & 3;
    }
    return o;
  };
  long cells = 0, wrong = 0, cuts = 0;
  for (int self = 0; self < 4; self++) {
    s.line0 = int64_t{all} * self / 4, s.lines = int64_t{all} * (self + 1) / 4 - s.line0;
    if (!s.lines) continue;
    const dim3 grid{(count + 7) / 8, (s.lines + BlockLines - 1) / BlockLines, 1};
    const auto run = sim_launch(grid, 256, [&] { score(s); });
    for (const auto& b : run)
      for (int t = b.x * 8; t < std::min(b.x * 8 + 8, count); t++) {
        const int x = first + t, t0 = x / tile * tile;
        const int64_t numbers = int64_t{std::min(tile, rows - t0)} * width;
        std::vector<int> before;
        for (int col = (s.line0 + b.y * BlockLines) * 64; col < std::min((s.line0 + (b.y + 1) * BlockLines), s.line0 + s.lines) * 64; col++) {
          float part_of[4];
          for (int c = 0; c < 4; c++) {
            float p[8] = {};
            for (int h = 0; h < 8 && col < live; h++) {
              float sum = 0;
              for (int k = 0; k < 128; k += 4) {
                double d = sum;
                for (int i = k; i < k + 4; i++) {
                  const uint8_t* r = keys + size_t(col) * KeyBytes;
                  const int code = r[i / 2] >> (4 * (i & 1)) & 15;
                  const float v = r16(Value[code & 7] * ldexpf(1.f, r[64 + i / 32] - 127));
                  d += double(f16(q[c][(size_t(x) * 8 + h) * 128 + i])) * double(code & 8 ? -v : v);
                }
                sum = static_cast<float>(d);
              }
              p[h] = r16(r16(sum > 0 ? sum : 0.f) * f16(w[c][size_t(x) * 8 + h]));
            }
            float e[4];
            for (int i = 0; i < 4; i++) e[i] = (0.f + p[i]) + p[i + 4];
            part_of[c] = r16(((e[0] + e[1]) + e[2]) + e[3]);
          }
          if (col >= width) {  // the rest of the last line: zeros
            cells++, wrong += out[t / part][size_t(t % part) * stride + col].bits != 0;
            continue;
          }
          bool wire;
          const auto o = today(int64_t{x - t0} * width + col, numbers, wire);
          if (!before.empty() && before != o) cuts++;
          before = o;
          float v = part_of[o[0]];
          for (int i = 1; i < 4; i++) v = wire ? r16(v + part_of[o[i]]) : v + part_of[o[i]];
          const unsigned short want = col < live ? __float2half_rn(v).bits : 0, got = out[t / part][size_t(t % part) * stride + col].bits;
          cells++;
          if (want != got && !((want & 0x7fff) > 0x7c00 && (got & 0x7fff) > 0x7c00)) {
            if (wrong++ < 3) fprintf(stderr, "row %d key %d: %04x for %04x\n", x, col, got, want);
          }
        }
      }
    // what no block of this run owns must still hold the fill
  }
  printf("%d rows %d keys %d live tile %d rows %d+%d of %d seed %d: %ld cells, %ld differ, %ld cuts met\n", rows, width, live, tile, first, count, part, seed, cells, wrong, cuts);
  return wrong != 0;
}
