// SPDX-License-Identifier: Apache-2.0
// The mover: a worker's end of the protocol of the moves (moves.h). Built as a library that experts/v41ram/mover.py loads into each of the
// four workers of a server; it calls the CUDA runtime that the worker's torch has loaded, by the addresses it is given, so it is plain C++.
//
// The worker's main thread calls begin() at the start of every step: it settles the step's number of entries and, when something changed,
// puts the whole table on the card in the order of the stream that computes, with an event behind it. A thread of its own copies records from
// the registered store into free places on a stream of its own and says what has landed and what has ended. Nobody's round waits for it.
//
// With `piece` a record goes in pieces, and no piece begins while a layer's ask is open: from this card's bell to the program's answer (mailbox.h) the link
// belongs to what the card reads for that layer itself, and the RAM to the program. A piece that has begun is not stopped: at most `pieces` stand in the way.
// Records that the keeper has marked (moves.h, Shared::hurry) go on beside the asks, and so do those in front of them. With `grace` a piece may also begin in the first
// microseconds of an ask. The thread keeps account of where its time goes (Spent): what the link could have carried and did not is seen there.
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "moves_file.h"

namespace v41ram {
namespace {

#ifndef MOVER_CLOCK  // the check plays one of its own
#define MOVER_CLOCK std::chrono::steady_clock
#endif
using Clock = MOVER_CLOCK;
using moves::Broken;
using moves::kNowhere;
using Table = moves::Table<MoveSizes>;

extern "C" struct MoverCuda {  // the calls of the runtime, in this order
  int (*memcpy_async)(void* to, const void* from, size_t bytes, int kind, void* stream);
  int (*event_create)(void** event, unsigned flags);
  int (*event_record)(void* event, void* stream);
  int (*event_query)(void* event);
  int (*event_destroy)(void* event);
  int (*stream_wait_event)(void* stream, void* event, unsigned flags);
  int (*set_device)(int device);
};
extern "C" struct MoverPlace {  // where things are; all of it outlives the mover
  const char* moves;        // the file
  int card, device;
  int places;               // of the arena at the join; every loan given back says its own number
  int absent;               // the table's word for an expert that is not on the cards; at least as large as any number of places
  uint64_t token;           // the same for the four workers of a server, another one for every server
  uint8_t* pool;            // on the card: place p at p * kRecord
  const uint8_t* store;     // registered: record (layer, expert) of this card at record_at(layer, card, expert)
  int32_t* table;           // on the card: [kLayers][kExperts + 1], `absent` where an expert is not there
  int32_t* images;          // page-locked, kImages times as large
  void* copies;             // the mover's own stream
  double patience;          // seconds that a wait for another process may take
  const Box* box;           // whose asks the copies stand still for
  size_t piece;             // bytes of a copy; 0: whole records, at any time
  int pieces;               // of them under way at once: one that runs, and those behind it that keep the link busy until the thread looks again
  double grace;             // microseconds of an ask in which a piece may still begin
};

constexpr int kImages = 8;
constexpr size_t kTableWords = size_t(kLayers) * (kExperts + 1);

void check(int status, const char* what) {
  if (status) throw std::runtime_error(std::string("the mover: ") + what + " failed with CUDA " + std::to_string(status));
}

class Events {  // recorded and seen to end in the same order
 public:
  Events(const MoverCuda& cuda, int n) : cuda_(cuda), ring_(size_t(n)) {
    for (Slot& s : ring_) check(cuda_.event_create(&s.event, 2 /* no times */), "making an event");
  }
  ~Events() { for (Slot& s : ring_) cuda_.event_destroy(s.event); }
  Events(const Events&) = delete;
  bool full() const { return left() == ring_.size(); }
  bool under_way() const { return left() != 0; }
  size_t left() const { return recorded_ - ended_; }
  size_t next() const { return recorded_ % ring_.size(); }
  void record(void* stream, moves::Position at) {
    if (full()) throw Broken("the mover: more under way than it has events for");
    Slot& s = ring_[next()];
    check(cuda_.event_record(s.event, stream), "recording an event");
    s.at = at;
    ++recorded_;
  }
  moves::Position ended() {
    while (under_way()) {
      const Slot& s = ring_[ended_ % ring_.size()];
      const int status = cuda_.event_query(s.event);
      if (status == 600 /* not ready */) break;
      check(status, "an event's question");
      at_ = s.at;
      ++ended_;
    }
    return at_;
  }
  void hold(void* stream) { if (under_way()) check(cuda_.stream_wait_event(stream, ring_[(recorded_ - 1) % ring_.size()].event, 0), "waiting for the last copy"); }

 private:
  struct Slot { void* event = nullptr; moves::Position at = 0; };
  const MoverCuda& cuda_;
  std::vector<Slot> ring_;
  size_t recorded_ = 0, ended_ = 0;
  moves::Position at_ = 0;
};

class Card {  // moves.h, Device
 public:
  Card(const MoverCuda& cuda, const MoverPlace& place, const std::atomic<uint64_t>& hurry) : cuda_(cuda), place_(place), hurry_(hurry), tables_(cuda, kImages), copies_(cuda, 64) {}
  void* compute = nullptr;  // the stream that computes: the main thread's current one

  void write_table(const Table& table, moves::Position at) {
    const Clock::time_point began = Clock::now();
    while (tables_.ended(), tables_.full())  // as many steps ahead of the card as there are images
      if (Clock::now() - began > std::chrono::seconds(20)) throw Broken("the mover: the card has not taken a table for 20 s");
    int32_t* const image = place_.images + tables_.next() * kTableWords;
    for (int layer = 0; layer < kLayers; ++layer) {
      int32_t* const row = image + size_t(layer) * (kExperts + 1);
      for (int e = 0; e < kExperts; ++e) {
        const moves::Place p = table[size_t(layer) * kExperts + e];
        row[e] = p == kNowhere ? place_.absent : p;
      }
      row[kExperts] = place_.absent;
    }
    check(cuda_.memcpy_async(place_.table, image, kTableWords * sizeof(int32_t), 1 /* host to card */, compute), "the table's copy");
    tables_.record(compute, at);
  }
  void copy(moves::Expert e, moves::Place p, moves::Position at) {
    waiting_.push_back({place_.pool + size_t(p) * kRecord, place_.store + record_at(e.layer, place_.card, e.expert), kRecord, at});
    if (!place_.piece) send(kRecord);
  }
  // The mover's thread, again and again: the next piece, if there is one and it may go now.
  bool feed() {
    if (!place_.piece) return false;
    listen();
    if (waiting_.empty() || copies_.left() >= size_t(place_.pieces) || stands_still()) return false;
    send(place_.piece);
    return true;
  }
  moves::Position ended() { return tables_.ended(); }
  moves::Position landed() { return copies_.ended(); }
  void lend() {  // and the borrower's own stream waits for the one that computes
    waiting_.clear();  // the keeper forgets what has not landed: nobody will be shown there
    copies_.hold(compute);
  }
  void take_back() {}                     // the borrower's copies are all behind it: it has computed with them, or waited
  bool under_way() const { return tables_.under_way() || copies_.under_way(); }
  bool waits() const { return !waiting_.empty(); }
  bool stands_still() {  // the next piece, for a layer's ask
    if (rang_ == __atomic_load_n(&place_.box->answer.turn, __ATOMIC_ACQUIRE) || waiting_.front().at <= hurry_.load(moves::kRelaxed)) return false;
    return std::chrono::duration<double, std::micro>(looked_ - heard_).count() >= place_.grace;
  }
  bool copying() const { return copies_.under_way(); }
  uint64_t brought = 0;

 private:
  void listen() {  // an ask is as old as the last look at which it was not there: rather too old than too young
    const Clock::time_point now = Clock::now();
    const uint32_t turn = __atomic_load_n(&place_.box->bell[place_.card].turn, __ATOMIC_ACQUIRE);
    if (turn != rang_) rang_ = turn, heard_ = looked_;
    looked_ = now;
  }
  struct Rest { uint8_t* to; const uint8_t* from; size_t bytes; moves::Position at; };  // of a record

  void send(size_t most) {
    Rest& r = waiting_.front();
    const size_t bytes = std::min(most, r.bytes);
    check(cuda_.memcpy_async(r.to, r.from, bytes, 1, place_.copies), "a record's copy");
    r.to += bytes, r.from += bytes, r.bytes -= bytes;
    if (!r.bytes) whole_ = r.at;
    copies_.record(place_.copies, whole_);  // a piece tells of the records before it, the last one of its own
    if (r.bytes) return;
    waiting_.pop_front();
    ++brought;
  }

  std::deque<Rest> waiting_;
  moves::Position whole_ = 0;  // the last record whose last piece is on its way
  uint32_t rang_ = 0;          // the ask that was heard last, and when
  Clock::time_point heard_{}, looked_{};
  const MoverCuda& cuda_;
  const MoverPlace& place_;
  const std::atomic<uint64_t>& hurry_;
  Events tables_, copies_;
};

class Words {  // the file `moves`, and this card's seat in it
 public:
  Words(const char* path) : fd_(open(path, O_RDWR | O_CLOEXEC)) {
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), path);
    struct stat found {};
    if (fstat(fd_, &found) || size_t(found.st_size) != sizeof(MovesFile)) throw std::runtime_error(std::string(path) + " is not the keeper's file of this version");
    at_ = mmap(nullptr, sizeof(MovesFile), PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
    if (at_ == MAP_FAILED) throw std::system_error(errno, std::generic_category(), path);
    if (file().magic.at.load(moves::kAcquire) != moves::kMagic) throw std::runtime_error(std::string(path) + ": no keeper has made it ready");
  }
  Words(const Words&) = delete;
  ~Words() { munmap(at_, sizeof(MovesFile)); close(fd_); }  // the seat is free with the descriptor
  MovesFile& file() const { return *static_cast<MovesFile*>(at_); }
  int fd() const { return fd_; }

 private:
  int fd_;
  void* at_;
};

void nap(long nanoseconds) {
  const timespec t{0, nanoseconds};
  nanosleep(&t, nullptr);
}

class Mover {
 public:
  Mover(const MoverPlace& place, const MoverCuda& cuda) : cuda_(cuda), place_(place), words_(place.moves), card_(cuda_, place_, words_.file().hurry.at), worker_(words_.file(), place.card, card_) {
    if (place.card < 0 || place.card >= kCards || place.places < 1 || place.places > MoveSizes::kMaxPlaces || place.absent < place.places || place.token == 0) throw std::runtime_error("the mover: a card, places or a token that cannot be");
    if (place.piece && (!place.box || place.piece % 4096 || place.piece > kRecord || place.pieces < 1 || place.pieces > 16 || !(place.grace >= 0 && place.grace <= 1000))) throw std::runtime_error("the mover: pieces of whole pages, no larger than a record, 1 to 16 under way, 0 to 1,000 us of grace, and the box whose asks they stand still for");
    MovesFile& file = words_.file();
    wait("the last server's worker leaves card " + std::to_string(place.card), [&] { return take_seat(words_.fd(), place.card); });
    auto& own = file.card[place.card];
    own.token.at.store(place.token, moves::kRelaxed);
    own.places.at.store(uint64_t(place.places), moves::kRelaxed);
    own.pid.at.store(uint64_t(getpid()), moves::kRelease);
    wait("the keeper and the three other workers", [&] { return file.open.at.load(moves::kAcquire) == place.token; });
    thread_ = std::thread([this] { run(); });
  }
  ~Mover() {
    stop_.store(true, std::memory_order_relaxed);
    if (thread_.joinable()) thread_.join();
    // The images and the events are the card's until it has passed them. A card that does not in this time has gone wrong; the process ends anyway.
    for (const auto began = Clock::now(); card_.landed(), card_.ended(), card_.under_way();) {
      if (std::chrono::duration<double>(Clock::now() - began).count() > place_.patience) break;
      nap(100'000);
    }
  }

  void begin(void* compute) {
    worker_.look();
    worker_.settle();
    const std::lock_guard lock(own_);
    sound();
    card_.compute = compute;
    worker_.take();
  }
  void ask(void* compute, int32_t* place, double* worth) {
    {
      const std::lock_guard lock(own_);
      sound();
      card_.compute = compute;
      worker_.ask();
    }
    wait("the keeper's answer", [&] { return worker_.answered(); });
    for (int i = 0; i < MoveSizes::kAll; ++i) {
      const moves::Place p = worker_.table()[i];
      place[i] = p == kNowhere ? place_.absent : p;
      worth[i] = worker_.worth(i);
    }
  }
  void give_back(void* compute, const int32_t* place, int places, const double* worth) {
    if (places < 1 || places > place_.absent) throw Broken("the pool is given back with " + std::to_string(places) + " places");
    Table table;
    for (int i = 0; i < MoveSizes::kAll; ++i) {
      if (place[i] != place_.absent && (place[i] < 0 || place[i] >= places)) throw Broken("the pool of " + std::to_string(places) + " places is given back with an expert in place " + std::to_string(place[i]));
      table[i] = place[i] == place_.absent ? kNowhere : moves::Place(place[i]);
    }
    const std::lock_guard lock(own_);
    sound();
    card_.compute = compute;
    worker_.give_back(table, places, worth);
  }
  void tell(uint64_t out[4]) {
    const std::lock_guard lock(own_);
    out[0] = worker_.step(), out[1] = worker_.taken(), out[2] = card_.brought;
    out[3] = 0;
    for (const moves::Place p : worker_.table()) out[3] += p != kNowhere;
  }

 private:
  template <class Ready> void wait(const std::string& what, Ready ready) {
    const Clock::time_point began = Clock::now();
    for (int tries = 0; !ready(); ++tries) {
      if (std::chrono::duration<double>(Clock::now() - began).count() > place_.patience) throw std::runtime_error("the mover: waited " + std::to_string(place_.patience) + " s in vain for: " + what);
      nap(tries < 100 ? 20'000 : 1'000'000);
    }
  }
  void sound() const { if (!wrong_.empty()) throw std::runtime_error(wrong_); }  // what stopped the thread stops the server
  void run() {
    prctl(PR_SET_NAME, "v41ram-mover");
    prctl(PR_SET_TIMERSLACK, 1000);
    try {
      check(cuda_.set_device(place_.device), "choosing the card");
      auto& spent = words_.file().card[place_.card].spent;  // moves.h, Spent
      const auto more = [&](int what, Clock::duration t) { spent[what].store(spent[what].load(moves::kRelaxed) + uint64_t(std::chrono::nanoseconds(t).count()), moves::kRelaxed); };
      int as = moves::kNothing;  // what the time since `last` was
      for (Clock::time_point busy = Clock::now(), last = busy; !stop_.load(std::memory_order_relaxed);) {
        bool did, under_way, waits;
        const Clock::time_point began = Clock::now();
        {
          const std::lock_guard lock(own_);
          did = worker_.pump();
          did |= card_.feed();
          under_way = card_.under_way();
          waits = card_.waits();
          const Clock::time_point now = Clock::now();
          more(as, now - last), last = now;
          as = card_.copying() ? moves::kCopying : !waits ? moves::kNothing : place_.piece && card_.stands_still() ? moves::kStill : moves::kLost;
          if (now - began > std::chrono::microseconds(50)) more(moves::kCalls, now - began);
        }
        if (did) busy = last;
        else nap(waits ? 5'000 : under_way || last - busy < std::chrono::milliseconds(200) ? 100'000 : 1'000'000);  // between an answer and the next ask lie some 125 us
      }
    } catch (const std::exception& e) {
      const std::lock_guard lock(own_);
      wrong_ = e.what();
    }
  }

  const MoverCuda cuda_;
  const MoverPlace place_;
  Words words_;
  Card card_;
  moves::Worker<MoveSizes, MovesFile, Card> worker_;
  std::mutex own_;  // the worker's state, between the main thread and the mover's
  std::string wrong_;
  std::atomic<bool> stop_ = false;
  std::thread thread_;
};

thread_local std::string last_wrong;
template <class Call> int guarded(Call call) {  // C++ ends here: 0, or 1 and the words of v41ram_mover_wrong()
  try {
    call();
    return 0;
  } catch (const std::exception& e) {
    last_wrong = e.what();
    return 1;
  }
}

}  // namespace
}  // namespace v41ram

using v41ram::Mover;
extern "C" {
const char* v41ram_mover_wrong() { return v41ram::last_wrong.c_str(); }
size_t v41ram_mover_image_bytes() { return v41ram::kImages * v41ram::kTableWords * sizeof(int32_t); }
int v41ram_mover_open(const v41ram::MoverPlace* place, const v41ram::MoverCuda* cuda, void** out) { return v41ram::guarded([&] { *out = new Mover(*place, *cuda); }); }
int v41ram_mover_begin(void* mover, void* compute) { return v41ram::guarded([&] { static_cast<Mover*>(mover)->begin(compute); }); }
int v41ram_mover_ask(void* mover, void* compute, int32_t* place, double* worth) { return v41ram::guarded([&] { static_cast<Mover*>(mover)->ask(compute, place, worth); }); }
int v41ram_mover_give_back(void* mover, void* compute, const int32_t* place, int places, const double* worth) { return v41ram::guarded([&] { static_cast<Mover*>(mover)->give_back(compute, place, places, worth); }); }
int v41ram_mover_tell(void* mover, uint64_t* out) { return v41ram::guarded([&] { static_cast<Mover*>(mover)->tell(out); }); }
int v41ram_mover_close(void* mover) { return v41ram::guarded([&] { delete static_cast<Mover*>(mover); }); }
}
