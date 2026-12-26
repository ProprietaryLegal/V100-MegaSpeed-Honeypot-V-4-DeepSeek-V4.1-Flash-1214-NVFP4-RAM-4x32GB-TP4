// SPDX-License-Identifier: Apache-2.0
// A thread that plays the processor's program v41ram for the card tests. The test says beforehand which askings a round will bring, word for word,
// and what to answer. The thread waits for the bells, compares every word of the ask, waits as long as the test wants, answers.
//   g++ -std=c++20 -O2 -fPIC -shared -pthread -I csrc/v41ram fake.cpp -o fake.so
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "mailbox.h"

using namespace v41ram;
using Clock = std::chrono::steady_clock;

struct Turn {  // arrays of a round's rows, whole: x [rows][5120], ids and weights [rows][6], answer [rows][5120], FP16
  const uint16_t* x;
  const int32_t* ids;
  const float* weights;
  const uint16_t* answer;
  uint64_t routes;
  uint32_t layer, rows, hold_ns, kind, divided;
  uint8_t blocks[kRoutes];  // of every route's expert, the cards' own work
  Table table;              // what goes with the answer
};

struct Fake {
  Box* box;
  unsigned cards;  // bit c: card c rings
  std::vector<Turn> turns;
  std::atomic<uint32_t> given{0}, done{0};  // rounds
  std::atomic<bool> stop{false}, failed{false};
  std::string said;
  uint32_t turn = 0;
  double waited = 0;     // seconds from an answer to the next bells, all turns but a round's first
  uint64_t between = 0;  // how many
  std::thread thread;

  void fail(const char* what, long long a = 0, long long b = 0) {
    char line[256];
    std::snprintf(line, sizeof line, "turn %u: %s (%lld, %lld)", turn, what, a, b);
    said = line, failed = true;
  }
  bool rung() const {
    for (int c = 0; c < kCards; ++c)
      if (cards >> c & 1 && __atomic_load_n(&box->bell[c].turn, __ATOMIC_ACQUIRE) != turn) return false;
    return true;
  }
  bool right(const Turn& t) {
    const Ask& a = box->ask;
    // At once what a card writes last: words that come behind the bell must still be missing when they are looked at.
    for (int c = kCards - 1; c >= 0; --c)
      if (cards >> c & 1)
        for (uint32_t r = t.rows; r--;)  // a row that asks for nothing need not come
          if (t.routes >> r * kTop & 63 && std::memcmp(a.x[c][r], t.x + r * kHidden + c * kQuarter, kQuarter * 2)) return fail("columns of card, row", c, r), false;
    if (cards & 1) {
      if (a.layer != t.layer) return fail("layer", a.layer, t.layer), false;
      if (a.rows != t.rows) return fail("rows", a.rows, t.rows), false;
      if (a.routes != t.routes) return fail("routes", a.routes, t.routes), false;
      if (a.kind != t.kind || a.divided != t.divided) return fail("the kind of the turn, the experts divided", a.kind, a.divided), false;
      for (uint32_t r = 0; r < t.rows * kTop; ++r) {
        if (a.expert[r] != t.ids[r]) return fail("expert of a route", r, a.expert[r]), false;
        if (std::memcmp(&a.weight[r], &t.weights[r], 4)) return fail("weight of a route", r), false;
        if (a.blocks[r] != t.blocks[r]) return fail("the cards' blocks of a route's expert", r, a.blocks[r]), false;
      }
    }
    for (int c = 0; c < kCards; ++c)
      if (const Own own = box->own[(turn - 1) & 1][c]; cards >> c & 1 && turn > 1 && (own.turn != turn - 1 || !own.nanoseconds || own.nanoseconds > 1000000000)) return fail("how long the card's own part of the turn before took", c, own.nanoseconds), false;
    return true;
  }
  void answer(const Turn& t) {
    for (int c = 0; c < kCards; ++c)
      for (uint32_t r = 0; r < t.rows; ++r) std::memcpy(box->answer.y[c][r], t.answer + r * kHidden + c * kQuarter, kQuarter * 2);
    box->answer.table = t.table;
    __atomic_store_n(&box->answer.turn, turn, __ATOMIC_RELEASE);
  }
  void run() {
    for (uint32_t round = 0; !stop; ) {
      if (given.load(std::memory_order_acquire) == round) continue;
      Clock::time_point last;
      for (size_t i = 0; i < turns.size() && !failed; ++i) {
        ++turn;
        const auto began = Clock::now();
        while (!rung())
          if (Clock::now() - began > std::chrono::seconds(20)) { fail("the bells did not ring", box->bell[0].turn, box->bell[3].turn); break; }
        const auto now = Clock::now();
        if (i) waited += std::chrono::duration<double>(now - last).count(), ++between;
        if (failed || !right(turns[i])) break;
        while (Clock::now() - now < std::chrono::nanoseconds(turns[i].hold_ns)) {}
        answer(turns[i]);
        last = Clock::now();
      }
      done.store(++round, std::memory_order_release);
    }
  }
};

extern "C" {
size_t fake_box_bytes() { return sizeof(Box); }
size_t fake_turn_bytes() { return sizeof(Turn); }
Fake* fake_new(void* box, unsigned cards) {
  auto* f = new Fake{static_cast<Box*>(box), cards};
  f->box->head.magic = kMagic, f->box->head.version = kVersion, f->box->head.most_share = 18, f->box->head.ready = 1;
  f->thread = std::thread([f] { f->run(); });
  return f;
}
// The askings of the next round. The arrays must live until fake_wait has returned.
void fake_round(Fake* f, const Turn* turns, int n) {
  f->turns.assign(turns, turns + n);
  f->given.fetch_add(1, std::memory_order_release);
}
// Until the thread is through with the round. Null: all as said; else the first thing that was not.
const char* fake_wait(Fake* f) {
  while (f->done.load(std::memory_order_acquire) != f->given.load(std::memory_order_relaxed)) {}
  return f->failed ? f->said.c_str() : nullptr;
}
double fake_between_us(Fake* f) { return f->between ? f->waited / f->between * 1e6 : 0; }
void fake_free(Fake* f) {
  f->stop = true;
  f->thread.join();
  delete f;
}
// Where the test finds what the cards tell in passing.
size_t fake_seen_at(uint32_t round) { return offsetof(Box, seen) + seen_line(round) * sizeof(Box::seen[0]); }
size_t fake_ahead_at() { return offsetof(Box, ahead); }
size_t fake_bell_at(int card) { return offsetof(Box, bell) + card * sizeof(Bell); }
size_t fake_answer_at() { return offsetof(Box, answer) + offsetof(Answer, turn); }
}
