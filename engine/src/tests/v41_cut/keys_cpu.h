// csrc/v41keys/keys.cu on a CPU: tail6_cpu.h, and a watch over every address of card memory it forms but the rows'
// positions and slots. A read or write outside the named buffers, or out of alignment, is counted and not done.
#pragma once
#include "tail6_cpu.h"
namespace watch {
struct Span { uintptr_t at; int64_t bytes; bool writes; };
inline Span span[24];
inline int spans = 0;
inline std::atomic<int64_t> outside{0}, written{0};
template <class T>
bool in(const T* p, bool writes) {
  const uintptr_t at = reinterpret_cast<uintptr_t>(p);
  for (int i = 0; i < spans; ++i)
    if (span[i].writes == writes && at >= span[i].at && at + sizeof(T) <= span[i].at + span[i].bytes) return at % sizeof(T) == 0;
  return false;
}
template <class T>
T read(const T* p) {
  if (in(p, false)) return *p;
  ++outside;
  return {};
}
template <class T>
void write(T* p, T v) {
  if (!in(p, true)) { ++outside; return; }
  written += sizeof(T);
  *p = v;
}
}  // namespace watch
#define READ(p) watch::read(p)
#define WRITE(p, v) watch::write(p, v)
// kinds: 1 the kernels write there, 0 they read.
extern "C" inline __attribute__((used, visibility("default"))) void watch_begin(void* const* at, const int64_t* bytes, const int* kinds, int n) {
  watch::spans = n, watch::outside = 0, watch::written = 0;
  for (int i = 0; i < n; ++i) watch::span[i] = {reinterpret_cast<uintptr_t>(at[i]), bytes[i], kinds[i] != 0};
}
extern "C" inline __attribute__((used, visibility("default"))) int64_t watch_end(int64_t* written) {
  *written = watch::written;
  return watch::outside;
}
