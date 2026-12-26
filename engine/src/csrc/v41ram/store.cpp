// SPDX-License-Identifier: Apache-2.0
// Pack to store: read (a file a thread), SHA-256, rebase the scales, permute, write past the cache.
// What the card's kernels want is defined by the engine's Python: pack_ahead.permute with QpnFragmentOrder.M8N8K4 and
// skinny_sm70_moe.rebase_e8m0_for_fp16. Here the same as closed forms, and twenty scales in one word (scale_word.h); check_store.py compares the bytes.
#include "store.h"

#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>

#include "scale_word.h"

namespace v41ram {
namespace {

using std::string;
using std::string_view;

[[noreturn]] void fail(const string& what) { throw std::runtime_error(what); }
[[noreturn]] void fail_os(const string& what) { throw std::system_error(errno, std::generic_category(), what); }

struct File {
  int fd;
  File(const string& path, int flags, int mode = 0600) : fd(open(path.c_str(), flags | O_CLOEXEC, mode)) {
    if (fd < 0) fail_os(path);
  }
  File(const File&) = delete;
  ~File() { close(fd); }
};

size_t size_of(int fd, const string& name) {
  struct stat s;
  if (fstat(fd, &s)) fail_os(name);
  return size_t(s.st_size);
}

// ---------------------------------------------------------------------------------------------------------- SHA-256

alignas(64) constexpr uint32_t kSha[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be,
    0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa,
    0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85,
    0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
    0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f,
    0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

using ShaState = std::array<uint32_t, 8>;

__attribute__((target("sha,sse4.1"))) void sha_blocks_ni(ShaState& h, const uint8_t* p, size_t count) {
  const __m128i big = _mm_set_epi64x(0x0c0d0e0f08090a0b, 0x0405060700010203);
  __m128i abef = _mm_set_epi32(int(h[0]), int(h[1]), int(h[4]), int(h[5])), cdgh = _mm_set_epi32(int(h[2]), int(h[3]), int(h[6]), int(h[7]));
  for (; count; --count, p += 64) {
    __m128i a = abef, c = cdgh, w[4];
    for (int i = 0; i < 4; ++i) w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), big);
#pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
      const __m128i k = _mm_add_epi32(w[i & 3], _mm_load_si128(reinterpret_cast<const __m128i*>(kSha + 4 * i)));
      c = _mm_sha256rnds2_epu32(c, a, k);
      a = _mm_sha256rnds2_epu32(a, c, _mm_shuffle_epi32(k, 0x0e));
      if (i < 12) {
        const __m128i seven = _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4);
        w[i & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]), seven), w[(i + 3) & 3]);
      }
    }
    abef = _mm_add_epi32(abef, a);
    cdgh = _mm_add_epi32(cdgh, c);
  }
  alignas(16) uint32_t feba[4], hgdc[4];
  _mm_store_si128(reinterpret_cast<__m128i*>(feba), abef);
  _mm_store_si128(reinterpret_cast<__m128i*>(hgdc), cdgh);
  h = {feba[3], feba[2], hgdc[3], hgdc[2], feba[1], feba[0], hgdc[1], hgdc[0]};
}

void sha_blocks_plain(ShaState& state, const uint8_t* p, size_t count) {
  const auto turn = [](uint32_t x, int n) { return std::rotr(x, n); };
  for (; count; --count, p += 64) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) std::memcpy(w + i, p + 4 * i, 4), w[i] = __builtin_bswap32(w[i]);
    for (int i = 16; i < 64; ++i)
      w[i] = w[i - 16] + (turn(w[i - 15], 7) ^ turn(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] + (turn(w[i - 2], 17) ^ turn(w[i - 2], 19) ^ (w[i - 2] >> 10));
    auto [a, b, c, d, e, f, g, h] = state;
    for (int i = 0; i < 64; ++i) {
      const uint32_t one = h + (turn(e, 6) ^ turn(e, 11) ^ turn(e, 25)) + ((e & f) ^ (~e & g)) + kSha[i] + w[i];
      const uint32_t two = (turn(a, 2) ^ turn(a, 13) ^ turn(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g, g = f, f = e, e = d + one, d = c, c = b, b = a, a = one + two;
    }
    const ShaState after = {a, b, c, d, e, f, g, h};
    for (int i = 0; i < 8; ++i) state[i] += after[i];
  }
}

// The processor's own instructions where it has them: 1.6 GB/s a thread, without them 0.2.
const auto sha_blocks = __builtin_cpu_supports("sha") ? sha_blocks_ni : sha_blocks_plain;

class Sha256 {
 public:
  void blocks(const uint8_t* p, size_t count) {
    bytes_ += count * 64;
    sha_blocks(h_, p, count);
  }

  string end(const uint8_t* tail, size_t count) {  // the last bytes, fewer than 64
    uint8_t last[128] = {};
    std::copy_n(tail, count, last);
    last[count] = 0x80;
    const size_t blocks_left = count < 56 ? 1 : 2;
    const uint64_t bits = __builtin_bswap64((bytes_ + count) * 8);
    std::memcpy(last + 64 * blocks_left - 8, &bits, 8);
    blocks(last, blocks_left);
    char hex[65];
    for (int i = 0; i < 8; ++i) std::snprintf(hex + 8 * i, 9, "%08x", h_[i]);
    return hex;
  }

 private:
  ShaState h_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  uint64_t bytes_ = 0;
};

string sha256(const string& data) {
  Sha256 sha;
  const auto* p = reinterpret_cast<const uint8_t*>(data.data());
  sha.blocks(p, data.size() / 64);
  return sha.end(p + data.size() / 64 * 64, data.size() % 64);
}

// ---------------------------------------------------------------------------------------------------- the manifest (JSON)

struct Json;
using Object = std::map<string, Json, std::less<>>;
struct Json {
  std::variant<std::nullptr_t, bool, int64_t, string, std::vector<Json>, Object> is;
  template <class T>
  const T& as(const char* what) const {
    if (const T* t = std::get_if<T>(&is)) return *t;
    fail(string("manifest.json: not ") + what);
  }
  const Json& operator[](string_view key) const {
    const auto& o = as<Object>("an object");
    if (const auto it = o.find(key); it != o.end()) return it->second;
    fail("manifest.json: no field " + string(key));
  }
  int64_t number() const { return as<int64_t>("an integer"); }
  const string& text() const { return as<string>("a string"); }
};

class Reader {  // what a manifest holds: objects, arrays, plain strings, integers
 public:
  explicit Reader(const string& text) : p_(text.data()), end_(p_ + text.size()) {}
  Json whole() {
    Json v = value();
    if (skip() != 0) bad();
    return v;
  }

 private:
  const char *p_, *end_;
  [[noreturn]] void bad() const { fail("manifest.json: not understood, " + std::to_string(end_ - p_) + " bytes before its end"); }
  char skip() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
    return p_ < end_ ? *p_ : 0;
  }
  void take(char c) {
    if (skip() != c) bad();
    ++p_;
  }
  string word() {
    take('"');
    const char* from = p_;
    while (p_ < end_ && *p_ != '"' && *p_ != '\\') ++p_;
    if (p_ == end_ || *p_ == '\\') bad();
    return string(from, p_++);
  }
  template <class Item>
  void list(char open, char close, Item item) {
    take(open);
    if (skip() == close) return void(++p_);
    for (;;) {
      item();
      if (skip() == close) return void(++p_);
      take(',');
    }
  }
  Json value() {
    const char c = skip();
    if (c == '{') {
      Object o;
      list('{', '}', [&] {
        string key = word();
        take(':');
        if (!o.emplace(std::move(key), value()).second) bad();
      });
      return {std::move(o)};
    }
    if (c == '[') {
      std::vector<Json> a;
      list('[', ']', [&] { a.push_back(value()); });
      return {std::move(a)};
    }
    if (c == '"') return {word()};
    int64_t n;
    const auto [after, error] = std::from_chars(p_, end_, n);
    if (error != std::errc()) bad();
    p_ = after;
    return {n};
  }
};

// ------------------------------------------------------------------------------------------------------------ one record

// In a tile of 32 output columns lane l holds this one.
constexpr int column(int lane) { return ((lane >> 2) & 3) * 8 + (lane & 3) + ((lane & 16) ? 4 : 0); }

// Eight codes k0..k7 in four bytes, low half first, come out as k0 k2 k4 k6 k1 k3 k5 k7: swap the middle halves of every two bytes,
// then the middle bytes of every four.
inline __m256i halves(__m256i codes) {
  const __m256i outer = _mm256_and_si256(codes, _mm256_set1_epi16(int16_t(0xf00f)));
  const __m256i down = _mm256_and_si256(_mm256_srli_epi16(codes, 4), _mm256_set1_epi16(0x00f0));
  const __m256i up = _mm256_and_si256(_mm256_slli_epi16(codes, 4), _mm256_set1_epi16(0x0f00));
  const __m256i bytes = _mm256_setr_epi8(0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15, 0, 2, 1, 3, 4, 6, 5, 7, 8, 10, 9, 11, 12, 14, 13, 15);
  return _mm256_shuffle_epi8(_mm256_or_si256(outer, _mm256_or_si256(down, up)), bytes);
}

// codes [rows][width bytes] -> [rows / 32][width / 8 groups of 16 codes][32 lanes][8 bytes]; `out` on 32 bytes, written past the cache
void permute_codes(const uint8_t* in, int rows, int width, uint8_t* out) {
  for (int tile = 0; tile < rows / 32; ++tile, in += 32 * width, out += 32 * width) {
    for (int group = 0; group < width / 8; group += 4) {
      for (int lane = 0; lane < 32; lane += 4) {
        __m256i r[4];
#pragma GCC unroll 4
        for (int i = 0; i < 4; ++i)
          r[i] = halves(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + column(lane + i) * width + group * 8)));
        const __m256i a = _mm256_unpacklo_epi64(r[0], r[1]), b = _mm256_unpackhi_epi64(r[0], r[1]);
        const __m256i c = _mm256_unpacklo_epi64(r[2], r[3]), d = _mm256_unpackhi_epi64(r[2], r[3]);
        auto* to = reinterpret_cast<__m256i*>(out + group * 256 + lane * 8);
        _mm256_stream_si256(to, _mm256_permute2x128_si256(a, c, 0x20));
        _mm256_stream_si256(to + 8, _mm256_permute2x128_si256(b, d, 0x20));
        _mm256_stream_si256(to + 16, _mm256_permute2x128_si256(a, c, 0x31));
        _mm256_stream_si256(to + 24, _mm256_permute2x128_si256(b, d, 0x31));
      }
    }
  }
}

// scales [rows][width], `shift` added to each -> words [rows / 32][width / 20, the last one shorter][32 lanes]; written past the cache
void scale_words(const uint8_t* in, int rows, int width, int shift, uint8_t* out) {
  auto* to = reinterpret_cast<long long*>(out);
  for (int tile = 0; tile < rows / 32; ++tile, in += 32 * width)
    for (int first = 0; first < width; first += kStretch)
      for (int lane = 0; lane < 32; ++lane) {
        const int count = std::min(kStretch, width - first);
        uint8_t scale[kStretch];
        for (int j = 0; j < count; ++j) scale[j] = uint8_t(in[column(lane) * width + first + j] + shift);
        const uint64_t word = word_of(scale, count, 1);
        if (!word) fail("the scales of an expert do not fit in the store's words");
        _mm_stream_si64(to++, static_cast<long long>(word));
      }
}

struct Span {
  int lo, hi;
};
Span span_of(const uint8_t* scales, size_t count) {
  uint8_t lo = 255, hi = 0;
  for (size_t i = 0; i < count; ++i) lo = std::min(lo, scales[i]), hi = std::max(hi, scales[i]);
  return {lo, hi};
}

// rebase_e8m0_for_fp16: what is added to every scale byte of a matrix (2^(byte - 127)) so that they lie in 113..142, which the kernels
// decode; the matrix' factor is 2 to its negative.
int shift_for(Span s) {
  if (s.hi == 0xff) fail("a scale is NaN");
  if (s.lo - 127 + 14 < -24 || s.hi - 127 + 14 > 15) fail("a scale lies outside what the kernels' FP16 product holds");
  const int shift = std::max(113 - s.lo, 14 - 15);
  if (s.hi + shift > 142) fail("the scales of an expert span more exponents than the kernels decode");
  return shift;
}

constexpr size_t kHalfCodes = kUpCodes / 2, kHalfScales = kInter * kHidden / 32;  // gate alone, up alone
constexpr size_t kScalesOfDown = kHidden * kInter / 32;
constexpr size_t kRawGateScales = kHalfCodes, kRawUp = kRawGateScales + kHalfScales, kRawUpScales = kRawUp + kHalfCodes,
                 kRawDown = kRawUpScales + kHalfScales, kRawDownScales = kRawDown + kDownCodes;
static_assert(kRawDownScales + kScalesOfDown == kRawRecord);

}  // namespace

void record(const uint8_t* raw, uint8_t* out, float factors[2]) {
  const Span gate = span_of(raw + kRawGateScales, kHalfScales), up = span_of(raw + kRawUpScales, kHalfScales);
  const int first = shift_for({std::min(gate.lo, up.lo), std::max(gate.hi, up.hi)});
  const int second = shift_for(span_of(raw + kRawDownScales, kScalesOfDown));
  permute_codes(raw, kInter, kHidden / 2, out + kUpCodesAt);
  permute_codes(raw + kRawUp, kInter, kHidden / 2, out + kUpCodesAt + kHalfCodes);
  scale_words(raw + kRawGateScales, kInter, kHidden / 32, first, out + kUpScalesAt);
  scale_words(raw + kRawUpScales, kInter, kHidden / 32, first, out + kUpScalesAt + kUpScales / 2);
  permute_codes(raw + kRawDown, kHidden, kInter / 2, out + kDownCodesAt);
  scale_words(raw + kRawDownScales, kHidden, kInter / 32, second, out + kDownScalesAt);
  _mm_sfence();
  factors[0] = std::ldexp(1.0f, -first);
  factors[1] = std::ldexp(1.0f, -second);
}

// ---------------------------------------------------------------------------------------------------------------- the pack

Pack read_pack(const std::filesystem::path& root) {
  std::ifstream in(root / "manifest.json", std::ios::binary);
  std::stringstream text;
  if (!in || !(text << in.rdbuf())) fail("cannot read " + (root / "manifest.json").string());
  const string bytes = text.str();
  const Json manifest = Reader(bytes).whole();
  if (manifest["format"].text() != "nvfp4-8r-mxfp4-v3-packed576" || manifest["record_bytes_after"].number() != int64_t(kRawRecord))
    fail(root.string() + " is not a packed576 pack");
  Pack pack{root, sha256(bytes), {}};
  bool seen[kLayers][kCards][kExperts] = {};
  for (const Json& row : manifest["files"].as<std::vector<Json>>("an array")) {
    PackFile f{row["name"].text(), 0, 0, {}, row["sha256_after"].text()};
    int used = 0;
    if (std::sscanf(f.name.c_str(), "L%2d-r%1d-%*[a-z].bin%n", &f.layer, &f.card, &used) != 2 || size_t(used) != f.name.size() ||
        f.layer < 0 || f.layer >= kLayers || f.card < 0 || f.card >= kCards || f.sha256.size() != 64)
      fail("manifest.json: no such file in a pack: " + f.name);
    for (const Json& id : row["expert_ids"].as<std::vector<Json>>("an array")) {
      const int64_t e = id.number();
      if (e < 0 || e >= kExperts || std::exchange(seen[f.layer][f.card][e], true)) fail(f.name + ": an expert twice, or none of 384");
      f.experts.push_back(int(e));
    }
    if (row["bytes_after"].number() != int64_t(f.experts.size() * kRawRecord)) fail(f.name + ": wrong size in manifest.json");
    pack.files.push_back(std::move(f));
  }
  for (const auto& layer : seen)
    for (const auto& card : layer)
      if (!std::ranges::all_of(card, std::identity{})) fail(root.string() + " does not hold every expert of every layer for every card");
  return pack;
}

// ------------------------------------------------------------------------------------------------------------------ memory

namespace {
constexpr size_t kHuge = size_t(2) << 20;
constexpr int kPreferred = 1, kBind = 2, kPopulateWrite = 23;  // MPOL_ and MADV_ of Linux

string node_path(int node) { return "/sys/devices/system/node/node" + std::to_string(node) + "/meminfo"; }

std::vector<int> nodes_online() {
  std::vector<int> nodes;
  for (int n = 0; n < 64; ++n)
    if (std::filesystem::exists(node_path(n))) nodes.push_back(n);
  if (nodes.empty()) fail("no memory node in /sys/devices/system/node");
  return nodes;
}

// What a node can give: its memory that is free or holds only what lies on a drive as well, less something for whatever else runs here.
size_t room_of(int node) {
  constexpr size_t kSpare = 15'000'000'000;
  std::ifstream in(node_path(node));
  size_t kb = 0;
  for (string line; std::getline(in, line);) {
    char name[64];
    size_t n;
    if (std::sscanf(line.c_str(), "Node %*d %63[^:]: %zu kB", name, &n) != 2) continue;
    const string_view what = name;
    if (what == "MemFree" || what == "Active(file)" || what == "Inactive(file)") kb += n;
  }
  if (!kb) fail("cannot read " + node_path(node));
  return std::max(kb * 1024, kSpare) - kSpare;
}

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// `threads` threads take the numbers 0..count - 1 in order; the first exception ends them all and comes out here.
template <class Job>
void in_threads(int threads, size_t count, Job job) {
  std::atomic<size_t> next = 0;
  std::exception_ptr wrong;
  std::mutex guard;
  {
    std::vector<std::jthread> all;
    for (int t = 0; t < threads; ++t)
      all.emplace_back([&, t] {
        try {
          for (size_t i; (i = next.fetch_add(1)) < count;) job(t, i);
        } catch (...) {
          next = count;
          std::scoped_lock lock(guard);
          if (!wrong) wrong = std::current_exception();
        }
      });
  }
  if (wrong) std::rethrow_exception(wrong);
}

// The runs of neighbouring layers that `layers` has, in pages; the last layer's takes what lies behind the records with it.
std::vector<std::pair<size_t, size_t>> stretches(uint64_t layers) {
  std::vector<std::pair<size_t, size_t>> all;
  for (int first = 0, last; first < kLayers; first = last + 1) {
    for (last = first; last < kLayers && (layers >> last & 1);) ++last;
    if (last > first) all.emplace_back(first * 2 * kHalfPages, last == kLayers ? (kStoreFile + kPage - 1) / kPage : last * 2 * kHalfPages);
  }
  return all;
}

// Takes the memory: every page by a thread whose memory is bound to the page's node.
template <class Layout>
void lay_pages(uint8_t* map, const Making& making, const Layout& layout) {
  constexpr size_t kPiece = 4096;  // pages
  for (const auto [first, last] : stretches(making.layers))
    in_threads(making.threads, (last - first + kPiece - 1) / kPiece, [&, first = first, last = last](int, size_t piece) {
      const size_t from = first + piece * kPiece, to = std::min(last, from + kPiece);
      uint64_t nodes = 0;
      for (size_t page = from; page < to; ++page) nodes |= uint64_t(1) << layout.of(page);
      for (; nodes; nodes &= nodes - 1) {
        const uint64_t node = nodes & -nodes;
        if (syscall(SYS_set_mempolicy, kBind, &node, 65)) fail_os("set_mempolicy");
        for (size_t at = from, end; at < to; at = end) {
          const auto here = [&](size_t page) { return uint64_t(1) << layout.of(page) == node; };
          for (end = at + 1; end < to && here(end) == here(at);) ++end;
          if (here(at) && madvise(map + at * kPage, (end - at) * kPage, kPopulateWrite)) fail_os("no memory for the store");
        }
      }
      if (syscall(SYS_set_mempolicy, 0, nullptr, 0)) fail_os("set_mempolicy");
    });
}

string percent(size_t part, size_t whole) { return std::to_string((100 * part + whole / 2) / whole) + " %"; }
string gigabytes(size_t bytes) { return std::to_string(bytes / 1'000'000'000) + " GB"; }

// The layout, once every node has room for its part. A thread bound to a node that is full would call the kernel's killer of processes, and
// the largest process is somebody else's.
template <class Layout>
const Layout& with_room(const Layout& layout, uint64_t layers) {
  std::array<size_t, 64> wanted{};
  for (const auto [first, last] : stretches(layers))
    for (size_t page = first; page < last; ++page) wanted[layout.of(page)] += kPage;
  for (int node = 0; node < 64; ++node)
    if (const size_t there = wanted[node] ? room_of(node) : 0; wanted[node] > there)
      fail("the store needs " + gigabytes(wanted[node]) + " in memory node " + std::to_string(node) + ", which can give " + gigabytes(there));
  return layout;
}

void lay_store(uint8_t* map, const Making& making) {
  const auto lay = [&](const Halves& h) {
    std::fprintf(stderr, "v41ram: memory node %d holds %s of cards 0 and 1, node %d %s of cards 2 and 3; the rest lies in the other one\n", h.node[0],
                 percent(h.own[0], kHalfPages).c_str(), h.node[1], percent(h.own[1], kHalfPages).c_str());
    lay_pages(map, making, h);
  };
  if (const auto* in_turn = std::get_if<InTurn>(&making.place)) return lay_pages(map, making, with_room(*in_turn, making.layers));
  const std::vector<int> online = nodes_online();
  if (online.size() == 2) {
    const std::array<int, 2> node = {online[0], online[1]};
    if (const auto* shares = std::get_if<Shares>(&making.place))
      return lay(with_room(Halves{node, {kHalfPages * shares->percent[0] / 100, kHalfPages * shares->percent[1] / 100}}, making.layers));
    return lay(halves_for(node, {room_of(node[0]), room_of(node[1])}, std::popcount(making.layers)));
  }
  if (std::holds_alternative<Shares>(making.place)) fail("shares of two halves need two memory nodes, here are " + std::to_string(online.size()));
  std::fprintf(stderr, "v41ram: %zu memory node%s\n", online.size(), online.size() == 1 ? "" : "s, 2 MB of the store on each in turn");
  lay_pages(map, making, with_room(InTurn{online}, making.layers));
}
}  // namespace

Halves halves_for(std::array<int, 2> node, std::array<size_t, 2> room, int layers) {
  std::array<size_t, 2> there;  // pages a layer
  for (int h = 0; h < 2; ++h) there[h] = room[h] / kPage / layers;
  if (there[0] + there[1] < 2 * kHalfPages)
    fail("the store needs " + gigabytes(2 * kHalfPages * kPage * layers) + ", the two memory nodes can give " + gigabytes(room[0]) + " and " + gigabytes(room[1]));
  return {node, {std::min(there[0], kHalfPages), std::min(there[1], kHalfPages)}};
}

Mapped::Mapped(int fd, size_t bytes, bool writable) : bytes_(bytes) {
  reserved_ = mmap(nullptr, bytes + kHuge, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (reserved_ == MAP_FAILED) fail_os("mmap");
  at_ = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(reserved_) + kHuge - 1) / kHuge * kHuge);
  if (mmap(at_, bytes, PROT_READ | (writable ? PROT_WRITE : 0), MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED) fail_os("mmap");
}
Mapped::Mapped(Mapped&& o) noexcept : reserved_(std::exchange(o.reserved_, nullptr)), at_(o.at_), bytes_(o.bytes_) {}
Mapped::~Mapped() {
  if (reserved_) munmap(reserved_, bytes_ + kHuge);
}

// --------------------------------------------------------------------------------------------------------------- the store

namespace {
// One file of the pack. What lies in the page cache (a server has just read it, or somebody keeps it there) is used where it lies; the rest
// comes from the drive past the cache.
class Source {
 public:
  Source(const string& path, size_t bytes) : path_(path), cached_(path, O_RDONLY), direct_(path, O_RDONLY | O_DIRECT), bytes_(bytes) {
    if (size_of(cached_.fd, path) != bytes) fail(path + ": wrong size");
    map_ = static_cast<uint8_t*>(mmap(nullptr, bytes, PROT_READ, MAP_SHARED, cached_.fd, 0));
    if (map_ == MAP_FAILED) fail_os(path);
  }
  Source(const Source&) = delete;
  ~Source() { munmap(map_, bytes_); }

  // `at` on a page; `buffer` is used when the drive has to be asked
  const uint8_t* bytes(size_t at, size_t count, uint8_t* buffer) {
    std::vector<unsigned char> here((count + kPage - 1) / kPage);
    if (mincore(map_ + at, count, here.data())) fail_os(path_);
    if (std::ranges::all_of(here, [](unsigned char page) { return page & 1; })) {
      from_cache += count;
      return map_ + at;
    }
    for (size_t got = 0; got < count;) {
      const ssize_t n = pread(direct_.fd, buffer + got, (count - got + kPage - 1) / kPage * kPage, off_t(at + got));
      if (n < 0) fail_os(path_);
      if (n == 0) fail(path_ + ": ended early");
      got += size_t(n);
      if (got < count && got % kPage) fail(path_ + ": a short read");
    }
    return buffer;
  }
  size_t from_cache = 0;

 private:
  string path_;
  File cached_, direct_;
  size_t bytes_;
  uint8_t* map_;
};
}  // namespace

void make_store(const std::filesystem::path& dir, const Pack& pack, const Making& making) {
  std::vector<const PackFile*> files;
  for (const PackFile& f : pack.files)
    if ((making.layers >> f.layer & 1) && !f.experts.empty()) files.push_back(&f);
  // The long files first, so that all threads end at about the same time.
  std::ranges::stable_sort(files, std::greater{}, [](const PackFile* f) { return f->experts.size(); });

  size_t bytes = 0;
  for (const PackFile* f : files) bytes += f->experts.size() * kRecord;
  struct statvfs room;
  if (statvfs(dir.c_str(), &room)) fail_os(dir.string());
  if (const size_t there = size_t(room.f_bavail) * room.f_frsize; bytes + (size_t(1) << 28) > there)
    fail(dir.string() + " has room for " + gigabytes(there) + ", the experts need " + gigabytes(bytes) +
         ". Linux gives /dev/shm half of the memory; more until the next start of the machine: sudo mount -o remount,size=" +
         std::to_string(((size_t(room.f_blocks) - room.f_bavail) * room.f_frsize + bytes) / (size_t(1) << 30) + 2) + "G /dev/shm");

  // A file without a name: when this program ends early, nothing is left behind.
  const File file(dir.string(), O_TMPFILE | O_RDWR);
  if (ftruncate(file.fd, off_t(kStoreFile))) fail_os("ftruncate");
  const double t0 = now();
  double laid = 0;
  std::atomic<double> reading = 0, hashing = 0, writing = 0;
  std::atomic<size_t> cached = 0, done = 0;
  {
    const Mapped map(file.fd, kStoreFile, true);
    lay_store(map.data(), making);
    laid = now() - t0;
    auto& factors = *reinterpret_cast<Factors*>(map.data() + kStoreBytes);
    constexpr size_t kAtOnce = 4;  // records a read; an even number is whole pages, as O_DIRECT wants
    static_assert(kAtOnce * kRawRecord % kPage == 0);
    std::vector<std::unique_ptr<uint8_t, decltype(&std::free)>> buffers;
    for (int t = 0; t < making.threads; ++t) {
      buffers.emplace_back(static_cast<uint8_t*>(std::aligned_alloc(kHuge, (kAtOnce * kRawRecord + kHuge - 1) / kHuge * kHuge)), &std::free);
      if (!buffers.back()) fail_os("aligned_alloc");
    }
    in_threads(making.threads, files.size(), [&](int t, size_t i) {
      const PackFile& f = *files[i];
      const string path = (pack.root / f.name).string();
      Source source(path, f.experts.size() * kRawRecord);
      Sha256 sha;
      double read = 0, hashed = 0, written = 0;
      for (size_t first = 0; first < f.experts.size(); first += kAtOnce) {
        const size_t count = std::min(kAtOnce, f.experts.size() - first);
        const double a = now();
        const uint8_t* raw = source.bytes(first * kRawRecord, count * kRawRecord, buffers[t].get());
        const double b = now();
        sha.blocks(raw, count * kRawRecord / 64);
        const double c = now();
        for (size_t r = 0; r < count; ++r) {
          const int e = f.experts[first + r];
          record(raw + r * kRawRecord, map.data() + record_at(f.layer, f.card, e), factors.at[f.layer][f.card][e]);
        }
        read += b - a, hashed += c - b, written += now() - c;
        const size_t part = bytes / 10 + 1, before = done.fetch_add(count * kRecord);
        if ((before + count * kRecord) / part != before / part)
          std::fprintf(stderr, "v41ram: %zu of %zu GB of experts are in memory\n", (before + count * kRecord) / 1000000000, bytes / 1000000000);
      }
      if (sha.end(nullptr, 0) != f.sha256) fail(path + ": its SHA-256 is not the manifest's");
      reading += read, hashing += hashed, writing += written, cached += source.from_cache;
    });
    Seal seal{kMagic, kStoreVersion, making.layers, {}};
    std::copy_n(pack.sha256.data(), sizeof seal.pack, seal.pack);
    std::memcpy(map.data() + kSealAt, &seal, sizeof seal);
  }
  const string unnamed = "/proc/self/fd/" + std::to_string(file.fd), name = (dir / "store").string();
  if (linkat(AT_FDCWD, unnamed.c_str(), AT_FDCWD, name.c_str(), AT_SYMLINK_FOLLOW)) fail_os(name);
  const double seconds = now() - t0;
  std::printf("%s: %.1f GB in %.1f s; %.1f of the pack's %.1f GB from the page cache; pages laid in %.1f s; a thread of %d: %.1f s reading, "
              "%.1f s SHA-256, %.1f s permuting\n",
              name.c_str(), double(bytes) / 1e9, seconds, double(cached) / 1e9, double(bytes / kRecord * kRawRecord) / 1e9, laid, making.threads,
              reading / making.threads, hashing / making.threads, writing / making.threads);
  std::fflush(stdout);
}

std::vector<string> digests(const Store& store, int threads) {
  std::vector<string> lines(kLayers * kCards);
  in_threads(threads, lines.size(), [&](int, size_t i) {
    const int layer = int(i) / kCards, card = int(i) % kCards;
    if (!(store.seal().layers >> layer & 1)) return;
    Sha256 sha;
    sha.blocks(store.records() + record_at(layer, card, 0), kRecord * kExperts / 64);
    lines[i] = std::to_string(layer) + " " + std::to_string(card) + " " + sha.end(nullptr, 0);
  });
  std::erase(lines, "");
  Sha256 sha;
  static_assert(sizeof(Factors) % 64 == 0);
  sha.blocks(reinterpret_cast<const uint8_t*>(&store.factors()), sizeof(Factors) / 64);
  lines.push_back("factors - " + sha.end(nullptr, 0));
  return lines;
}

Mapped new_shared(const std::filesystem::path& path, size_t bytes, int node) {
  std::filesystem::remove(path);
  const File file(path.string(), O_RDWR | O_CREAT | O_EXCL);
  if (ftruncate(file.fd, off_t(bytes))) fail_os(path.string());
  Mapped map(file.fd, bytes, true);
  const uint64_t mask = uint64_t(1) << node;
  if (syscall(SYS_mbind, map.data(), bytes, kPreferred, &mask, 65, 0)) fail_os("mbind");
  std::memset(map.data(), 0, bytes);
  return map;
}

Store open_store(const std::filesystem::path& path) {
  const File file(path.string(), O_RDONLY);
  const size_t bytes = size_of(file.fd, path.string());
  Seal seal{};  // the end of the file in every version
  if (bytes >= sizeof seal && pread(file.fd, &seal, sizeof seal, off_t(bytes - sizeof seal)) != ssize_t(sizeof seal)) fail_os(path.string());
  if (seal.magic == kMagic && seal.version != kStoreVersion)
    fail(path.string() + " is a store of version " + std::to_string(seal.version) + ", this program makes and reads version " + std::to_string(kStoreVersion) + ": remove it, and it is made anew from --packs");
  if (seal.magic != kMagic || bytes != kStoreFile) fail(path.string() + " with its " + std::to_string(bytes) + " bytes is not a whole store");
  return Store{Mapped(file.fd, kStoreFile, false)};
}

}  // namespace v41ram
