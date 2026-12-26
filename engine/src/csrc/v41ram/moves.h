// SPDX-License-Identifier: Apache-2.0
// Which expert lies in which place on the four cards, and how that changes while rounds run: the protocol alone. No rule (who is worth
// a place), no CUDA, no clock, no thread in here: keeper.cpp and mover.cpp are its hands, checks/moves_check.cpp runs every order of its events.
//
// One log of entries, written by the keeper alone (a thread of v41ram) and read by the four workers of a server:
//   Bring(expert, place)  every card copies its quarter of the record into the place. No table names the place, no launch reads it.
//   Show(expert, place)   from the next step on the table names the place. All four cards have the record.
//   Hide(expert)          from the next step on the table does not name the expert.
//   Mark                  changes nothing: the step that takes it in tells when all launches before that step have ended.
// A step is one forward pass, the same on all four cards. The first worker to start step n settles how many entries the table of step n
// holds; the other three take that number. So the four cards look up every route of a step in the same table.
//
// A place, as the keeper sees it:
//   Free --Bring--> Filling --(landed on all four cards) Show--> Live --Hide--> Leaving --(on all four cards every launch from before the
//   Hide has ended)--> Free
// The pool of places, as the keeper sees it (k counts the loans of one server's life):
//   Closed    --four living workers have joined with the same new token-->           Keeping 0, every place Free
//   Keeping k --a worker asks for loan k+1-->                                         Asked k+1
//   Asked k   --the keeper has written down what every expert is worth-->             Lent k
//   Lent k    --all four have given back loan k, with the same table and number of places--> Keeping k: what the table names is Live, the rest Leaving
//   Keeping, Asked, Lent --a worker is gone, or another server's worker sits on its card-->  Closed
// A worker:
//   Joined --the keeper has opened for its token--> Own 0 --ask--> Asking 1 --the keeper has answered--> Lent 1 --give back--> Own 1 --ask--> ...
// While the pool is lent (worker "read", during a prompt) the borrower may write every place that the table of that step does not name.
// It may also give the pool back with another number of places: the last ones go to a chat's pages and come back from there (stock.py).
// Asking is the only wait of a worker for the keeper; no round ever waits.
// An entry carries the number of loans at its writing; a worker that has borrowed since passes it over. So what the keeper wrote before it
// heard of a loan does nothing, and what it writes afterwards rests on the table that was given back.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

namespace v41ram::moves {

using Position = uint64_t;  // of an entry in the log, from 1. As a number of entries: 0 = none yet

// ---- the words ------------------------------------------------------------------------------------------------------------------------

struct Expert {  // one routed expert of the whole model
  uint16_t layer, expert;
  bool operator==(const Expert&) const = default;
};
using Place = uint16_t;
constexpr Place kNowhere = 0xffff;

struct Bring { Expert expert; Place place; };
struct Show { Expert expert; Place place; };
struct Hide { Expert expert; };
struct Mark {};
using Verb = std::variant<Bring, Show, Hide, Mark>;
struct Entry { uint32_t loan; Verb verb; };

// 64 bits: loan 31 | verb 2 | layer 6 | expert 9 | place 16
inline uint64_t pack(const Entry& e) {
  struct Bits {
    uint64_t operator()(const Bring& v) const { return put(0, v.expert, v.place); }
    uint64_t operator()(const Show& v) const { return put(1, v.expert, v.place); }
    uint64_t operator()(const Hide& v) const { return put(2, v.expert, 0); }
    uint64_t operator()(const Mark&) const { return put(3, {0, 0}, 0); }
    static uint64_t put(uint64_t verb, Expert e, Place p) { return verb << 31 | uint64_t(e.layer) << 25 | uint64_t(e.expert) << 16 | p; }
  };
  return uint64_t(e.loan) << 33 | std::visit(Bits{}, e.verb);
}
inline Entry unpack(uint64_t w) {
  const Expert e{uint16_t(w >> 25 & 63), uint16_t(w >> 16 & 511)};
  const Place p = Place(w & 0xffff);
  const uint32_t loan = uint32_t(w >> 33);
  switch (w >> 31 & 3) {
    case 0: return {loan, Bring{e, p}};
    case 1: return {loan, Show{e, p}};
    case 2: return {loan, Hide{e}};
    default: return {loan, Mark{}};
  }
}

// Sizes: how many cards, layers, experts a layer, the most places, entries the log's ring holds, steps the ring of steps holds.
template <int Cards, int Layers, int Experts, int MaxPlaces, int Log, int Steps>
struct Sizes {
  static constexpr int kCards = Cards, kLayers = Layers, kExperts = Experts, kMaxPlaces = MaxPlaces, kLog = Log, kSteps = Steps;
  static constexpr int kAll = Layers * Experts;
  // A place takes three entries (Bring, Show, Hide) and then waits for a step on every card. A slow worker may still have to pass over as
  // many from before a loan. So the keeper never overtakes a reader of the ring, and nobody needs to wait for room in it.
  static_assert(Log >= 6 * MaxPlaces + 4 && MaxPlaces <= kAll && Layers <= 64 && Experts <= 512 && MaxPlaces < kNowhere);
  static int id(Expert e) { return e.layer * Experts + e.expert; }
  static Expert expert(int id) { return {uint16_t(id / Experts), uint16_t(id % Experts)}; }
};

// Nanoseconds of a mover's thread, by what it found (mover.cpp; for the keeper's words, it decides nothing): nothing to bring; a copy under way; a copy that stands still for
// an ask, with none under way; lost: the link was free, a copy waited and nobody asked. Of all that kCalls in calls of the runtime and its lock longer than 50 us.
enum Spent : int { kNothing, kCopying, kStill, kLost, kCalls, kSpent };

// What lies in shared memory (file `moves` beside `store` and `box`). Every line has one writer, except `step`, which the first card to start
// the step writes by compare-and-swap, and all of it while nobody is served: then the keeper alone writes it (Keeper::open).
template <class S, template <class> class Atomic>
struct Shared {
  struct alignas(64) Line { Atomic<uint64_t> at; };
  struct alignas(64) Card {     // card c's worker alone
    Line pid, token, places;    // its process, its server's token (the same for the four workers of a server), the arena's places at the join
    Line landed, ended;         // Brings up to here are on the card; launches from before the step that took in this entry have ended
    Line loan, back;            // the last loan it has asked for, the last one it has given back, with this number of places (not `places`: the next
    Line left;                  // server's worker writes that while the keeper may still read this one's loan), this table and what every expert is worth:
    Atomic<uint16_t> table[S::kAll];
    Atomic<uint32_t> worth[S::kAll];  // the bits of a float
    alignas(64) Atomic<uint64_t> spent[kSpent];  // since this process joined or an earlier one: only differences say something
  };
  Line magic;                   // the keeper, last: the file is laid out
  Line open;                    // the keeper: the token of the server it serves, 0 = none
  Line head;                    // the keeper: entries written
  Line hurry;                   // the keeper: copies of entries up to here do not stand still while a layer asks (mover.cpp). It decides when, never what
  Line answer;                  // the keeper: the last loan it has answered, with
  Atomic<uint32_t> worth[S::kAll];  // what every expert is worth: the bits of a float. Rewritten only after all four have given back
  Line step[S::kSteps];         // step number (24 bits) << 40 | entries its table holds
  Card card[S::kCards];
  alignas(64) Atomic<uint64_t> log[S::kLog];
};
constexpr uint64_t kMagic = 0x34305645'4d343156;  // "V14MEV04"

struct Broken : std::runtime_error { using std::runtime_error::runtime_error; };  // the protocol's own rules do not hold: stop the server

template <class S>
using Table = std::array<Place, S::kAll>;  // place of every expert, kNowhere = not on the cards

constexpr auto kAcquire = std::memory_order_acquire;
constexpr auto kRelease = std::memory_order_release;
constexpr auto kRelaxed = std::memory_order_relaxed;

// ---- a worker -------------------------------------------------------------------------------------------------------------------------

// Device: the card's streams.
//   write_table(table, position)  puts a copy of the table on the card in the order of the compute stream, and an event behind it
//   copy(expert, place, position) copies this card's quarter of the record on the mover's own stream
//   ended() / landed()            the last position whose event has fired / whose copy has ended; earlier ones have too
//   lend()                        what is launched and copied from now on, on any stream, comes behind all launches and all copies so far
//   take_back()                   the compute stream waits for the borrower's stream
// Two threads use it: the main thread (begin, ask, give_back) and the mover's (pump). They exclude each other by one lock, held for
// microseconds; nothing in here waits.
template <class S, class SharedT, class Device>
class Worker {
 public:
  Worker(SharedT& shared, int card, Device& device) : s_(&shared), card_(card), device_(&device) { table_.fill(kNowhere); }
  void rebind(SharedT& shared, Device& device) { s_ = &shared; device_ = &device; }  // for the checker, which copies whole worlds

  // Main thread, at the start of every step, before its first launch. In three parts so that the checker can come between them.
  void begin() { look(); settle(); take(); }
  void look() {
    ++step_;
    word_ = s_->step[step_ % S::kSteps].at.load(kAcquire);
    proposal_ = s_->head.at.load(kAcquire);
  }
  void settle() {
    if (!is_step(word_, step_)) {
      const bool older = step_ > uint64_t(S::kSteps) ? is_step(word_, step_ - S::kSteps) : word_ == 0;
      if (!older) throw Broken("card " + std::to_string(card_) + " starts step " + std::to_string(step_) + ", its line in the ring holds " + std::to_string(word_ >> 40));
      const uint64_t mine = (step_ & kStepMask) << 40 | proposal_;
      if (s_->step[step_ % S::kSteps].at.compare_exchange_strong(word_, mine, std::memory_order_acq_rel, kAcquire)) word_ = mine;
      else if (!is_step(word_, step_)) throw Broken("two cards are a whole ring of steps apart at step " + std::to_string(step_));
    }
    agreed_ = word_ & kPositionMask;
    word_ = proposal_ = 0;
    if (agreed_ < taken_) throw Broken("step " + std::to_string(step_) + " holds fewer entries than the step before it");
  }
  void take() {
    bool changed = false;
    for (; taken_ < agreed_; ++taken_) {
      const Entry e = entry(taken_ + 1);
      if (e.loan != loan_) continue;  // written before the keeper heard of a loan
      if (auto* show = std::get_if<Show>(&e.verb)) {
        Place& at = table_[S::id(show->expert)];
        if (at != kNowhere) throw Broken("an expert is shown twice");
        at = show->place;
        changed = true;
      } else if (auto* hide = std::get_if<Hide>(&e.verb)) {
        Place& at = table_[S::id(hide->expert)];
        if (at == kNowhere) throw Broken("an expert is hidden that is not on the cards");
        at = kNowhere;
        changed = true;
      } else if (std::holds_alternative<Mark>(e.verb)) {
        changed = true;
      }
    }
    if (changed) device_->write_table(table_, taken_);
  }

  // Worker "read", between begin() and the step's first launch, on all four cards at the same step: ask(), then wait until answered(). Then
  // table() is the four cards' common one, every place it does not name is the borrower's, and worth() is the same on all four.
  void ask() {
    if (lent_) throw Broken("the pool is lent already");
    lent_ = true;
    ++loan_;
    looked_ = taken_;  // what the mover has not begun yet will not be done
    device_->lend();
    s_->card[card_].loan.at.store(loan_, kRelease);
  }
  bool answered() const { return s_->answer.at.load(kAcquire) >= loan_; }
  float worth(int id) const { return std::bit_cast<float>(s_->worth[id].load(kRelaxed)); }
  // After the last launch of the last step that uses the loan and before the next begin(), or at once, before the step's first launch: `table` is what the card's table says from here on,
  // `places` how many places the arena has from here on. Behind them no launch and no copy of this card's is under way.
  template <class Worth> void give_back(const Table<S>& table, int places, const Worth& worth) {
    if (!lent_ || !answered()) throw Broken("the pool is given back, but it was not lent");
    table_ = table;
    device_->take_back();
    auto& card = s_->card[card_];
    for (int i = 0; i < S::kAll; ++i) card.table[i].store(table[i], kRelaxed), card.worth[i].store(std::bit_cast<uint32_t>(float(worth[i])), kRelaxed);
    card.left.at.store(uint64_t(places), kRelaxed);
    lent_ = false;
    card.back.at.store(loan_, kRelease);
  }

  // The mover's thread, again and again; false: nothing to do just now.
  bool pump() {
    const bool said = report();
    return start_next() || said;
  }
  bool report() {
    bool said = false;
    if (const Position p = device_->landed(); p > landed_) { s_->card[card_].landed.at.store(landed_ = p, kRelease); said = true; }
    if (const Position p = device_->ended(); p > ended_) { s_->card[card_].ended.at.store(ended_ = p, kRelease); said = true; }
    return said;
  }
  bool start_next() {
    if (looked_ >= s_->head.at.load(kAcquire)) return false;
    const Entry e = entry(looked_ + 1);
    ++looked_;
    if (auto* bring = std::get_if<Bring>(&e.verb); bring && e.loan == loan_) device_->copy(bring->expert, bring->place, looked_);
    return true;
  }

  const Table<S>& table() const { return table_; }
  bool lent() const { return lent_; }
  uint64_t step() const { return step_; }
  Position taken() const { return taken_; }
  Position looked() const { return looked_; }

 private:
  static constexpr uint64_t kStepMask = (uint64_t(1) << 24) - 1, kPositionMask = (uint64_t(1) << 40) - 1;
  static bool is_step(uint64_t word, uint64_t step) { return word != 0 && word >> 40 == (step & kStepMask); }
  Entry entry(Position n) const { return unpack(s_->log[n % S::kLog].load(kRelaxed)); }  // the acquire on `head` or `step` covers it

  SharedT* s_;
  int card_;
  Device* device_;
  Table<S> table_;
  uint64_t step_ = 0, word_ = 0;
  Position proposal_ = 0, agreed_ = 0, taken_ = 0, looked_ = 0, landed_ = 0, ended_ = 0;
  uint32_t loan_ = 0;
  bool lent_ = false;

 public:
  template <class Out> void fields(Out& out) const {  // everything that decides what happens next, for the checker's hash
    for (Place p : table_) out(p);
    out(step_), out(word_), out(proposal_), out(agreed_), out(taken_), out(looked_), out(landed_), out(ended_), out(loan_), out(lent_);
  }
};

// ---- the keeper -----------------------------------------------------------------------------------------------------------------------

template <class S, class SharedT>
class Keeper {
 public:
  struct Free {};
  struct Filling { Expert expert; Position since; };
  struct Live { Expert expert; };
  struct Leaving { Position since; };
  using State = std::variant<Free, Filling, Live, Leaving>;

  struct Closed {};
  struct Keeping { uint32_t loan; };
  struct Asked { uint32_t loan; };
  struct Lent { uint32_t loan; int read = 0; };  // `read`: tables of cards 0 .. read-1 are in hand
  using Pool = std::variant<Closed, Keeping, Asked, Lent>;

  explicit Keeper(SharedT& shared) : s_(&shared) { where_.fill(kNowhere); }
  void rebind(SharedT& shared) { s_ = &shared; }

  const Pool& pool() const { return pool_; }
  bool closed() const { return std::holds_alternative<Closed>(pool_); }
  bool keeping() const { return std::holds_alternative<Keeping>(pool_); }
  bool asked() const { return std::holds_alternative<Asked>(pool_); }
  uint32_t loan() const {  // of a pool that is open
    if (auto* k = std::get_if<Keeping>(&pool_)) return k->loan;
    if (auto* a = std::get_if<Asked>(&pool_)) return a->loan;
    return std::get<Lent>(pool_).loan;
  }
  int places() const { return places_; }
  int free_places() const { return free_n_; }
  int filling() const { return fill_.n; }
  int leaving() const { return leave_.n; }
  int live() const { return live_n_; }
  const State& state(Place p) const { return state_[p]; }
  Place where(Expert e) const { return where_[S::id(e)]; }  // the place it fills or lies in
  static constexpr uint8_t kAway = 0, kComing = 1, kHere = 2;
  const std::array<uint8_t, S::kAll>& stands() const { return stands_; }  // of every expert
  bool is_live(Expert e) const { return stands_[S::id(e)] == kHere; }

  // Closed -> Keeping 0. `owner(c)`: the process that holds card c's lock on the file now, 0 = none. A token is good only once.
  template <class Owner> bool try_open(Owner owner) {
    if (!closed()) return false;
    uint64_t token = 0, places = 0;
    for (int c = 0; c < S::kCards; ++c) {
      const auto joined = join_of(c, owner);
      if (!joined || joined->token == last_ || joined->places == 0 || (c > 0 && (joined->token != token || joined->places != places))) return false;
      token = joined->token, places = joined->places;
    }
    if (places > uint64_t(S::kMaxPlaces)) throw Broken("an arena of " + std::to_string(places) + " places: more than moves.h allows");
    open(token, int(places), owner);
    return true;
  }
  // Any -> Closed when one of the four is gone or replaced. The three others die by the server's own hand.
  template <class Owner> bool close_if_gone(Owner owner) {
    if (closed()) return false;
    for (int c = 0; c < S::kCards; ++c) {
      const auto joined = join_of(c, owner);
      if (joined && joined->token == last_ && joined->pid == pid_[c]) continue;
      s_->open.at.store(0, kRelease);
      pool_ = Closed{};
      forget();
      return true;
    }
    return false;
  }

  // The transitions that the cards' words allow; each says whether it made one. In Asked the keeper owes an answer().
  bool hear_loan() {  // Keeping -> Asked
    if (!keeping()) return false;
    const uint32_t next = loan() + 1;
    bool asked = false;
    for (int c = 0; c < S::kCards; ++c) {
      const uint64_t word = s_->card[c].loan.at.load(kAcquire);
      if (word > next) throw Broken("card " + std::to_string(c) + " asks for loan " + std::to_string(word) + " before loan " + std::to_string(next) + " was answered");
      asked |= word == next;
    }
    if (!asked) return false;
    pool_ = Asked{next};
    forget();
    return true;
  }
  template <class Worth> void answer(const Worth& worth) {  // Asked -> Lent
    if (!asked()) throw Broken("an answer that nobody asked for");
    for (int i = 0; i < S::kAll; ++i) s_->worth[i].store(std::bit_cast<uint32_t>(float(worth[i])), kRelaxed);
    pool_ = Lent{loan()};
    s_->answer.at.store(loan(), kRelease);
  }
  std::optional<Expert> show_landed() {  // Filling -> Live, the oldest
    if (!keeping() || fill_.n == 0) return std::nullopt;
    const Place p = fill_.front();
    const Filling f = std::get<Filling>(state_[p]);
    if (!everywhere(f.since, &SharedT::Card::landed)) return std::nullopt;
    fill_.pop();
    make_live(f.expert, p);
    append(Show{f.expert, p});
    return f.expert;
  }
  bool free_ended() {  // Leaving -> Free, the oldest
    if (!keeping() || leave_.n == 0) return false;
    const Place p = leave_.front();
    if (!everywhere(std::get<Leaving>(state_[p]).since, &SharedT::Card::ended)) return false;
    leave_.pop();
    make_free(p);
    return true;
  }
  // Lent -> Keeping, a card a call: all four must have given back the same table. A card that waits for its next answer cannot write over it.
  bool read_back() {
    auto* const lent = std::get_if<Lent>(&pool_);
    if (!lent) return false;
    const auto& card = s_->card[lent->read];
    if (card.back.at.load(kAcquire) != lent->loan) return false;
    const uint64_t places = card.left.at.load(kRelaxed);
    if (lent->read == 0) {
      if (places == 0 || places > uint64_t(S::kMaxPlaces)) throw Broken("the pool is given back with " + std::to_string(places) + " places");
      places_ = int(places);  // states behind them are Free: forget() was here when the loan began
    } else if (places != uint64_t(places_)) {
      throw Broken("card " + std::to_string(lent->read) + " gave back " + std::to_string(places) + " places, card 0 " + std::to_string(places_));
    }
    for (int i = 0; i < S::kAll; ++i) {
      const Place p = card.table[i].load(kRelaxed);
      if (lent->read == 0) where_[i] = p;
      else if (where_[i] != p) throw Broken("card " + std::to_string(lent->read) + " gave back another table than card 0");
    }
    if (++lent->read < S::kCards) return true;
    pool_ = Keeping{lent->loan};
    for (int i = 0; i < S::kAll; ++i) {
      const Place p = where_[i];
      if (p == kNowhere) continue;
      if (p >= places_ || !std::holds_alternative<Free>(state_[p])) throw Broken("the table given back names a place twice, or one that is not there");
      make_live(S::expert(i), p);
    }
    const Position mark = append(Mark{});
    for (int p = 0; p < places_; ++p)
      if (std::holds_alternative<Free>(state_[p])) { state_[p] = Leaving{mark}; leave_.push(Place(p)); }
    return true;
  }
  float worth_back(int id) const { return std::bit_cast<float>(s_->card[0].worth[id].load(kRelaxed)); }  // of the loan read back last, until the next answer()

  // The rule's two hands. Each needs what it says and throws otherwise.
  void bring(Expert e) {  // a free place, an expert that has none
    if (!keeping() || free_n_ == 0 || where(e) != kNowhere) throw Broken("bring: no free place, or the expert has one");
    const Place p = free_[--free_n_];
    state_[p] = Filling{e, append(Bring{e, p})};
    where_[S::id(e)] = p;
    stands_[S::id(e)] = kComing;
    fill_.push(p);
  }
  void hide(Expert e) {  // an expert whose place is Live
    if (!keeping() || !is_live(e)) throw Broken("hide: the expert is not on the cards");
    const Place p = where(e);
    state_[p] = Leaving{append(Hide{e})};
    where_[S::id(e)] = kNowhere;
    stands_[S::id(e)] = kAway;
    --live_n_;
    leave_.push(p);
  }
  // What has been brought so far is worth more than the link's peace beside an ask. Before publish(): a worker that reads an entry finds this too.
  void hurry() { s_->hurry.at.store(head_, kRelaxed); }
  // Everything appended so far becomes the workers' to read.
  void publish() { s_->head.at.store(head_, kRelease); }
  bool unpublished() const { return s_->head.at.load(kRelaxed) != head_; }
  Position head() const { return head_; }

 private:
  struct Join { uint64_t token, places; uint64_t pid; };
  template <class Owner> std::optional<Join> join_of(int c, Owner& owner) const {
    const auto& card = s_->card[c];
    const uint64_t pid = card.pid.at.load(kAcquire);  // written last: the token and the places are this process's
    if (pid == 0 || uint64_t(owner(c)) != pid) return std::nullopt;
    return Join{card.token.at.load(kRelaxed), card.places.at.load(kRelaxed), pid};
  }
  template <class Owner> void open(uint64_t token, int places, Owner& owner) {
    // All four processes of the last server are gone (each lock has a new owner), and the new four wait for `open`: every word is ours.
    for (auto& line : s_->step) line.at.store(0, kRelaxed);
    for (int c = 0; c < S::kCards; ++c) {
      for (auto* line : {&s_->card[c].landed, &s_->card[c].ended, &s_->card[c].loan, &s_->card[c].back}) line->at.store(0, kRelaxed);
      pid_[c] = uint64_t(owner(c));
    }
    head_ = 0;
    s_->head.at.store(0, kRelaxed);
    s_->hurry.at.store(0, kRelaxed);
    s_->answer.at.store(0, kRelaxed);
    places_ = places;
    pool_ = Keeping{0};
    last_ = token;
    forget();
    for (int p = places; p-- > 0;) make_free(Place(p));
    s_->open.at.store(token, kRelease);
  }
  void forget() {  // of the places: nothing is known until the pool is given back or opened again
    where_.fill(kNowhere);
    stands_.fill(kAway);
    free_n_ = live_n_ = 0;
    fill_.clear(), leave_.clear();
    for (int p = 0; p < places_; ++p) state_[p] = Free{};
  }
  bool everywhere(Position n, typename SharedT::Line SharedT::Card::* word) const {
    for (int c = 0; c < S::kCards; ++c) if ((s_->card[c].*word).at.load(kAcquire) < n) return false;
    return true;
  }
  void make_free(Place p) { state_[p] = Free{}; free_[free_n_++] = p; }
  void make_live(Expert e, Place p) { state_[p] = Live{e}; stands_[S::id(e)] = kHere; ++live_n_; }
  Position append(Verb verb) {
    s_->log[(head_ + 1) % S::kLog].store(pack({loan(), verb}), kRelaxed);
    return ++head_;
  }

  struct Queue {  // places in the order of their entries
    std::array<Place, S::kMaxPlaces> at{};
    int first = 0, n = 0;
    Place front() const { return at[first]; }
    void push(Place p) { at[(first + n++) % S::kMaxPlaces] = p; }
    void pop() { first = (first + 1) % S::kMaxPlaces; --n; }
    void clear() { first = n = 0; }
  };

  SharedT* s_;
  Pool pool_ = Closed{};
  std::array<State, S::kMaxPlaces> state_{};
  std::array<Place, S::kAll> where_;
  std::array<uint8_t, S::kAll> stands_{};
  std::array<Place, S::kMaxPlaces> free_{};
  Queue fill_, leave_;
  std::array<uint64_t, S::kCards> pid_{};
  int places_ = 0, free_n_ = 0, live_n_ = 0;
  Position head_ = 0;
  uint64_t last_ = 0;  // the token of the last server

 public:
  template <class Out> void fields(Out& out) const {
    out(pool_.index());
    if (!closed()) out(loan());
    if (auto* lent = std::get_if<Lent>(&pool_)) out(lent->read);
    for (int p = 0; p < places_; ++p) {
      out(state_[p].index());
      if (auto* f = std::get_if<Filling>(&state_[p])) out(S::id(f->expert)), out(f->since);
      if (auto* l = std::get_if<Live>(&state_[p])) out(S::id(l->expert));
      if (auto* l = std::get_if<Leaving>(&state_[p])) out(l->since);
    }
    for (Place p : where_) out(p);
    for (int i = 0; i < free_n_; ++i) out(free_[i]);
    for (const Queue* q : {&fill_, &leave_}) { out(q->n); for (int i = 0; i < q->n; ++i) out(q->at[(q->first + i) % S::kMaxPlaces]); }
    out(places_), out(head_), out(last_);
  }
};

}  // namespace v41ram::moves
