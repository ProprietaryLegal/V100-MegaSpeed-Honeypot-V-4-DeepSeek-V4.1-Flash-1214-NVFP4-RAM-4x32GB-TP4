// SPDX-License-Identifier: Apache-2.0
// The mover's copies in pieces (mover.cpp, Card), one step at a time: the card is played, the clock stands still, nothing is left to chance.
//   g++ -std=c++20 -O1 -g -fsanitize=address,undefined -pthread mover_check.cpp && ./a.out      exit 0: PASS
// mover_broken.sh turns one line of mover.cpp wrong at a time; this must catch each.
#ifndef MOVER_CPP
#define MOVER_CPP "../mover.cpp"
#endif
#include <chrono>
struct Played {  // stands still until the test moves it
  using duration = std::chrono::nanoseconds;
  using rep = duration::rep;
  using period = duration::period;
  using time_point = std::chrono::time_point<Played>;
  static constexpr bool is_steady = true;
  static inline time_point at{};
  static time_point now() { return at; }
};
#define MOVER_CLOCK Played
#include MOVER_CPP

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>

namespace v41ram {
namespace {

[[noreturn]] void wrong(const std::string& what) { std::printf("FAIL %s\n", what.c_str()), std::exit(1); }
void must(bool good, const char* what) { if (!good) wrong(what); }

// A stream's operations wait here until the test lets the card do them.
struct Op { uint8_t* to; const uint8_t* from; size_t bytes; int* event; };
struct Stream { std::deque<Op> ops; std::vector<int*> waits; };
size_t copies_begun, bytes_begun;
bool do_one(Stream& s) {
  if (s.ops.empty()) return false;
  const Op op = s.ops.front();
  s.ops.pop_front();
  if (op.event) *op.event = 0; else std::memcpy(op.to, op.from, op.bytes);
  return true;
}
int fake_copy(void* to, const void* from, size_t bytes, int, void* stream) {
  static_cast<Stream*>(stream)->ops.push_back({static_cast<uint8_t*>(to), static_cast<const uint8_t*>(from), bytes, nullptr});
  ++copies_begun, bytes_begun += bytes;
  return 0;
}
int fake_create(void** event, unsigned) { *event = new int(0); return 0; }
int fake_record(void* event, void* stream) { *static_cast<int*>(event) = 600; static_cast<Stream*>(stream)->ops.push_back({nullptr, nullptr, 0, static_cast<int*>(event)}); return 0; }
int fake_query(void* event) { return *static_cast<int*>(event); }
int fake_destroy(void* event) { delete static_cast<int*>(event); return 0; }
int fake_wait(void* stream, void* event, unsigned) { static_cast<Stream*>(stream)->waits.push_back(static_cast<int*>(event)); return 0; }
int fake_device(int) { return 0; }

constexpr int kCard = 2, kPlaces = 4, kStoreLayers = 2;
struct Test {
  const MoverCuda cuda{fake_copy, fake_create, fake_record, fake_query, fake_destroy, fake_wait, fake_device};
  std::unique_ptr<uint8_t[]> pool{new uint8_t[kPlaces * kRecord]()};   // of its exact size, so that the sanitizer sees a byte behind it
  std::vector<uint8_t> store;                                         // the experts 0 to 3 of layer 0 of this card
  std::unique_ptr<Box> box{new Box()};
  std::atomic<uint64_t> hurry{0};
  Stream copies, compute;
  MoverPlace place{};
  std::unique_ptr<Card> card;

  explicit Test(size_t piece, int pieces = 2, double grace = 0) : store(4 * kRecord) {
    std::mt19937 dice(7);
    for (size_t i = 0; i + 4 <= store.size(); i += 4) { const uint32_t v = dice(); std::memcpy(&store[i], &v, 4); }
    place.card = kCard, place.places = kPlaces, place.pool = pool.get(), place.store = store.data() - record_at(0, kCard, 0), place.copies = &copies, place.box = box.get(), place.piece = piece, place.pieces = pieces, place.grace = grace;
    card = std::make_unique<Card>(cuda, place, hurry);
    card->compute = &compute;
    copies_begun = bytes_begun = 0;
  }
  void bring(int expert, int to, moves::Position at) { card->copy({0, uint16_t(expert)}, moves::Place(to), at); }
  void ask(uint32_t turn) { box->bell[kCard].turn = turn; }
  void answer(uint32_t turn) { box->answer.turn = turn; }
  bool there(int expert, int to) const { return !std::memcmp(pool.get() + to * kRecord, store.data() + expert * kRecord, kRecord); }
  int feed() { int n = 0; while (card->feed()) ++n; return n; }
  moves::Position run_dry() {  // the card is through with everything it was given
    while (do_one(copies)) {}
    return card->landed();
  }
};

void whole() {
  Test t(0);
  t.ask(1);
  t.bring(1, 3, 5);
  must(copies_begun == 1 && bytes_begun == kRecord, "without pieces a record goes at once and whole, whoever asks");
  must(t.card->landed() == 0 && t.run_dry() == 5 && t.there(1, 3), "a whole record lands");
}

void pieces(size_t piece) {
  Test t(piece);
  const size_t of_a_record = (kRecord + piece - 1) / piece;
  // Nothing under an open ask, also not when only the neighbours' bells are silent.
  t.ask(1);
  t.bring(0, 2, 4), t.bring(3, 0, 9);
  must(t.feed() == 0 && copies_begun == 0, "no piece begins while an ask is open");
  t.answer(1);
  must(t.feed() == int(std::min(size_t(t.place.pieces), 2 * of_a_record)), "behind the answer so many pieces as may be under way, and no more");
  must(t.feed() == 0, "no more pieces than that");
  // One done, one more; an ask in the middle of a record stops it, and it goes on where it stopped.
  size_t given = copies_begun;
  for (uint32_t turn = 2; given < 2 * of_a_record; ++turn) {
    t.ask(turn);
    must(do_one(t.copies) && do_one(t.copies), "a piece and its event");
    t.card->landed();
    must(t.feed() == 0, "an ask stops the next piece");
    t.answer(turn);
    must(t.feed() == 1, "one done, one more");
    ++given;
    const moves::Position landed = t.card->landed();
    must(landed == 0 || landed == 4, "the second record is not whole yet");
    must(landed != 4 || t.there(0, 2), "a record is told of before its last piece has landed");
  }
  must(copies_begun == 2 * of_a_record && bytes_begun == 2 * kRecord, "all bytes, each once");
  must(!t.card->waits(), "nothing is left");
  must(t.run_dry() == 9 && t.there(0, 2) && t.there(3, 0), "both records, whole, in their places");
  must(!t.card->under_way(), "nothing is under way");
  // The pool is lent in the middle of a record: what has begun is waited for, the rest is not done, and what comes later is right.
  t.bring(1, 1, 12), t.bring(2, 3, 13);
  const int begun = t.feed();
  must(begun == int(std::min(size_t(t.place.pieces), 2 * of_a_record)), "pieces of the next records");
  t.card->lend();
  must(t.compute.waits.size() == 1 && *t.compute.waits[0] == 600, "the borrower waits for the last piece that has begun");
  while (do_one(t.copies)) {}
  must(*t.compute.waits[0] == 0, "and for nothing else");
  const moves::Position told = t.card->landed();
  const moves::Position whole = of_a_record == 1 ? 13 : of_a_record == 2 ? 12 : 9;  // two pieces had begun: both records, the first one, or none
  must(told == whole, "what was whole at the loan is told of, and a record that was given up is not");
  must(told < 12 || t.there(1, 1), "the first record is in its place");
  must(told < 13 || t.there(2, 3), "the second record is in its place");
  must(t.feed() == 0 && !t.card->waits(), "the rest is given up");
  t.bring(0, 3, 20);
  while (t.feed()) {
    while (do_one(t.copies)) {}
    t.card->landed();
  }
  must(t.run_dry() == 20 && t.there(0, 3), "a record behind a loan");
}

// A record that the keeper has marked goes on under an open ask, whole; the one behind it, which is not marked, stands still until the answer.
void hurried(size_t piece) {
  Test t(piece);
  const size_t of_a_record = (kRecord + piece - 1) / piece;
  t.ask(1);
  t.bring(0, 2, 4), t.bring(3, 0, 9);
  t.hurry = 4;
  must(t.feed() == int(std::min(size_t(t.place.pieces), of_a_record)), "the marked record begins under the ask, no more pieces at once than otherwise");
  moves::Position landed = 0;
  for (bool more = true; more;) {
    while (do_one(t.copies)) {}
    landed = t.card->landed();
    more = t.feed() > 0;
  }
  must(copies_begun == of_a_record && landed == 4 && t.there(0, 2), "the marked record is whole and told of, and nothing behind it has begun");
  must(t.card->waits() && !t.there(3, 0), "what is not marked stands still");
  t.answer(1);
  while (t.feed()) t.run_dry();
  must(t.run_dry() == 9 && t.there(3, 0) && copies_begun == 2 * of_a_record, "behind the answer it comes");
}

// Three under way; and an ask that is younger than the grace holds nothing back, an older one does, and so does one that rang while nobody looked.
void graced() {
  const auto clock = [](int us) { Played::at = Played::time_point(std::chrono::microseconds(us)); };
  clock(0);
  Test t(size_t(64) << 10, 3, 100);
  t.bring(0, 2, 4);
  must(t.feed() == 3, "three pieces under way");
  t.run_dry(), t.ask(1), clock(30);
  must(t.feed() == 3, "a piece begins in the first microseconds of an ask");
  t.run_dry(), clock(99);
  must(t.feed() == 3, "and another");
  t.run_dry(), clock(100);
  must(t.feed() == 0, "and none behind them");
  t.answer(1);
  must(t.feed() == 3, "behind the answer they go on");
  t.run_dry(), t.ask(2), clock(250);
  must(t.feed() == 0, "an ask that may be older than the grace is taken for old");
}

}  // namespace
}  // namespace v41ram

int main() {
  v41ram::whole();
  for (const size_t piece : {size_t(256) << 10, size_t(512) << 10, size_t(1) << 20, size_t(4096) * 700, v41ram::kRecord / 4096 * 4096}) v41ram::pieces(piece), v41ram::hurried(piece);
  v41ram::graced();
  std::puts("PASS: whole records at once; pieces of 256 KiB to a record: none under an open ask, no more at a time than may be, each byte once, told of when whole, given up with a loan; a marked record does not stand still, nor one in the first microseconds of an ask");
}
