// SPDX-License-Identifier: Apache-2.0
// Every order of events of moves.h, on small worlds: 2 to 4 cards with their streams, a keeper that may do anything it is allowed to, a borrower.
// The code under test is moves.h itself; its words of shared memory are plain here, and an event holds at most one that others can see.
// What must hold at every moment, or this program stops and (SHOW=1) prints the order that breaks it:
//   whole   a round that starts finds under every place its table names the whole record of that expert
//   still   nobody writes into a place that a running round's table names, and never two copies at once into one
//   alike   a step has the same table on all cards
//   there   nobody writes into or reads a place whose memory a chat has (the pool gives its last places away and gets them back, in a loan)
//   through every order ends with all steps done, all streams empty, the pool back with the keeper and every Bring shown; also when every
//           worker of the server dies at any moment and another server's workers come
// Events that nobody else can see are run at once (a stream starts what it may start; a worker launches what it has settled): starting early
// only makes the time longer in which another event can go wrong. FULL=1 in the environment keeps them all apart (tiny worlds), SPLIT=1 the two halves
// of settling a step's number; all ways must agree.
// checks/broken.sh builds it with one line of moves.h, or of the cards here (BREAK), turned wrong: each must be caught.
#include MOVES_H
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#ifndef BREAK
#define BREAK 0  // 1 a card says "ended" when it launches the table  2 the borrower does not wait for the mover's copies  3 nor for the launches before
#endif           // 4 the compute stream does not wait for the borrower when the pool goes back  5 a place's memory goes before the card's launches and copies
                 // have ended  6 one card gives back another number of places than the others
using namespace v41ram::moves;

template <class T> struct Plain {
  T v{};
  T load(std::memory_order) const { return v; }
  void store(T x, std::memory_order) { v = x; }
  bool compare_exchange_strong(T& want, T next, std::memory_order, std::memory_order) { if (v == want) { v = next; return true; } want = v; return false; }
};
struct Wrong { std::string what; };
static const bool kFull = getenv("FULL") != nullptr;
static const bool kSplit = kFull || getenv("SPLIT") != nullptr;  // look() and settle() are two events

struct Script {  // what the main threads do, the same on all cards; the keeper may make so many Brings and Hides
  int steps, ahead;             // steps in all; rounds launched at once at most
  int borrow = 0, back = 0;     // the pool is lent from step `borrow` to the end of step `back`; 0 = never
  int borrow2 = 0, back2 = 0;
  int brings = 2, hides = 1;
  int places = 0, after = 0, after2 = 0;  // the arena's places: at the join (0 = as many as the world has), behind the first loan and behind the second one (0 = as many as before)
  bool at_once = false;         // the pool goes back before the step's round is launched (a chat takes or gives memory between two rounds)
  bool leaves_hole = false;     // the borrower drops its last expert before it gives the pool back, and a copy it no longer needs is still under way to that place
  bool crash = false;           // every worker dies at some moment; another server's workers take the cards and run the same steps
};

template <int C, int E, int P>
struct World {
  using S = Sizes<C, 1, E, P, 6 * P + 4 + 2, 4>;
  using Sh = Shared<S, Plain>;
  using Small = std::array<uint8_t, E>;
  static constexpr int8_t kTorn = -1, kGone = -2;  // what lies in a place: neither record, or no memory
  static constexpr int kMaxSteps = 8;

  struct Op { enum Kind : uint8_t { Write, Round, WaitLoan, WaitOwn, Copy } kind; uint8_t a, b, n, m; Small table; };
  struct Stream {
    std::array<Op, 16> ops{}; uint8_t n = 0, launched = 0, done = 0; bool running = false;
    void push(Op op) { if (n == ops.size()) throw Wrong{"the checker's stream is too short"}; ops[n++] = op; ++launched; }
    void pop() { std::copy(ops.begin() + 1, ops.begin() + n, ops.begin()); --n; ++done; running = false; }
  };
  struct Device {
    std::array<int8_t, P> bytes; Small table;  // the card's memory
    Stream compute, copies, loan;
    Position ended_at = 0, landed_at = 0;
    Position ended() const { return ended_at; }
    Position landed() const { return landed_at; }
    static Small small(const Table<S>& t) { Small o; for (int i = 0; i < E; ++i) o[i] = t[i] == kNowhere ? 255 : uint8_t(t[i]); return o; }
    void write_table(const Table<S>& t, Position at) {
      if (BREAK == 1) ended_at = std::max(ended_at, at);
      compute.push({Op::Write, 0, 0, uint8_t(at), 0, small(t)});
    }
    void copy(Expert e, Place p, Position at) { copies.push({Op::Copy, uint8_t(e.expert), uint8_t(p), uint8_t(at), 0, {}}); }
    void lend() { loan_waits(); }
    void loan_waits() { loan.push({Op::WaitOwn, 0, 0, uint8_t(BREAK == 3 ? 0 : compute.launched), uint8_t(BREAK == 2 ? 0 : copies.launched), {}}); }
    void take_back() { if (BREAK != 4) compute.push({Op::WaitLoan, 0, 0, loan.launched, 0, {}}); }
  };

  Sh sh{};
  Keeper<S, Sh> keeper{sh};
  std::array<Device, C> dev;
  std::array<Worker<S, Sh, Device>, C> work = make(std::make_index_sequence<C>{});
  template <size_t... I> std::array<Worker<S, Sh, Device>, C> make(std::index_sequence<I...>) { return {Worker<S, Sh, Device>(sh, int(I), dev[I])...}; }
  std::array<uint8_t, C> pc{};       // of card c's main thread: 8 * (step - 1) + part
  std::array<Small, kMaxSteps + 1> seen{}; std::array<uint8_t, kMaxSteps + 1> known{};  // the table of each step, by the first card that ran it; how many have
  uint8_t brings = 0, hides = 0, fresh = 0;  // `fresh`: experts from here on were never brought: they are alike, so only the first of them is
  std::array<Table<S>, C> mine;      // the borrower's table on each card
  std::array<uint8_t, C> has{}; uint8_t first = P;  // places of card c now, and of every server at its join
  std::array<uint8_t, C> server{}, join{}, owner{};  // the first or the second server's worker sits on card c; how far it has joined (3: it runs); the process that holds the card's lock
  static constexpr uint64_t kToken[2] = {7, 8};

  World() = default;  // to be overwritten
  explicit World(const Script& s) : first(uint8_t(s.places ? s.places : P)) {
    for (int c = 0; c < C; ++c) { dev[c].table.fill(255); fresh_memory(c); }
    for (int c = 0; c < C; ++c) { mine[c].fill(kNowhere); while (join[c] < 3 && join_can(c)) join_step(c); }
    if (!keeper.try_open(holder())) throw Wrong{"the keeper did not open"};
    for (int c = 0; c < C; ++c) join_step(c);
  }
  World(const World& o) { *this = o; }
  World& operator=(const World& o) {
    std::memcpy(static_cast<void*>(this), &o, sizeof *this);
    keeper.rebind(sh);
    for (int c = 0; c < C; ++c) work[c].rebind(sh, dev[c]);
    return *this;
  }

  void fresh_memory(int c) { has[c] = first; for (int p = 0; p < P; ++p) dev[c].bytes[p] = p < first ? kTorn : kGone; }

  auto holder() const { return [this](int c) { return owner[c]; }; }

  // ---- a worker comes and goes ----
  bool join_can(int c) const { return join[c] == 0 ? owner[c] == 0 : join[c] == 1 || sh.open.at.v == kToken[server[c]]; }
  void join_step(int c) {
    const uint8_t pid = uint8_t(100 * (server[c] + 1) + c);
    switch (join[c]++) {
      case 0: owner[c] = pid; return;  // the system gives the lock to one process, and takes it back when that one dies
      case 1: sh.card[c].token.at.v = kToken[server[c]]; sh.card[c].places.at.v = has[c]; sh.card[c].pid.at.v = pid; return;
      default: return;  // `open` says its token: it begins
    }
  }
  void die(int c) {
    owner[c] = 0; server[c] = 1; join[c] = 0; pc[c] = 0; mine[c].fill(kNowhere);
    dev[c] = Device{}; dev[c].table.fill(255); fresh_memory(c);
    work[c] = Worker<S, Sh, Device>(sh, c, dev[c]);
  }

  // The k-th event that is possible now is run and named by a number; -1: there are fewer.
  enum { kMain, kReport, kNext, kRound, kLanded, kLoan, kDie, kJoin, kEvents };
  static constexpr int kHear = C * kEvents, kRead = kHear + 1, kShow = kHear + 2, kFree = kHear + 3, kClose = kHear + 4, kOpen = kHear + 5, kAnswer = kHear + 6, kBring = kHear + 7, kHide = kBring + E;
  int go(const Script& s, int k) {
    auto now = [&](bool can) { return can && k-- == 0; };
    auto done = [&](int event) { quiet(s); return event; };
    for (int c = 0; c < C; ++c) {
      auto& w = work[c]; auto& d = dev[c]; const int at = c * kEvents;
      if (now(s.crash && server[c] == 0)) { die(c); return done(at + kDie); }
      if (join[c] < 3) { if (now(join_can(c))) { join_step(c); return done(at + kJoin); } continue; }
      if (now(main_can(s, c))) { main_step(s, c); return done(at + kMain); }
      if (now(d.landed_at > sh.card[c].landed.at.v || d.ended_at > sh.card[c].ended.at.v)) { w.report(); return done(at + kReport); }
      if (now(w.looked() < sh.head.at.v)) { w.start_next(); return done(at + kNext); }
      if (now(can_run(d, d.compute))) { step_compute(d, c); return done(at + kRound); }
      if (now(can_run(d, d.copies))) { step_copy(d, d.copies, true); return done(at + kLanded); }
      if (now(can_run(d, d.loan))) { step_loan(d); return done(at + kLoan); }
    }
    if (s.crash) {
      World probe = *this;
      if (probe.keeper.close_if_gone(probe.holder())) { if (k-- == 0) { keeper.close_if_gone(holder()); return done(kClose); } }
      else if (probe.keeper.try_open(probe.holder())) { if (k-- == 0) {
        for (int c = 0; c < C; ++c) if (server[c] == 0) throw Wrong{"the keeper opens for a new server while a worker of the old one lives"};
        keeper.try_open(holder()); seen = {}; known = {}; brings = hides = fresh = 0; return done(kOpen); } }
    }
    if (keeper.closed()) return -1;
    if (k == 0) {
      if (const int event = observe(); event >= 0) { keeper.publish(); return done(event); }
    } else {
      World probe = *this;
      if (probe.observe() >= 0) --k;
    }
    if (!keeper.keeping()) return -1;
    for (int e = 0; e < E; ++e) {
      const Expert x{0, uint16_t(e)};
      if (now(e <= fresh && brings < s.brings && keeper.free_places() > 0 && keeper.where(x) == kNowhere)) { keeper.bring(x); keeper.publish(); ++brings; fresh = std::max<uint8_t>(fresh, uint8_t(e + 1)); return done(kBring + e); }
      if (now(hides < s.hides && keeper.is_live(x))) { keeper.hide(x); keeper.publish(); ++hides; return done(kHide + e); }
    }
    return -1;
  }
  int observe() {  // the keeper's next transition of its own
    if (keeper.asked() || keeper.hear_loan()) { if (kFull && !keeper_heard) { keeper_heard = true; return kHear; } keeper_heard = false; keeper.answer(std::array<float, E>{}); return kAnswer; }
    return keeper.read_back() ? kRead : keeper.show_landed() ? kShow : keeper.free_ended() ? kFree : -1;
  }
  bool keeper_heard = false;
  // What nobody else can see, or what somebody else may always see later than it is, happens at once: a stream starts what it may start, a
  // card reports, the keeper frees, a mover passes over what is not for it, and takes a Bring if no loan to come could forbid it.
  void quiet(const Script& s) {
    if (kFull) return;
    for (int c = 0; c < C; ++c) {
      auto& w = work[c]; auto& d = dev[c];
      if (join[c] < 3) continue;
      while (w.looked() < sh.head.at.v && (!will_borrow(s, c) || !std::holds_alternative<Bring>(unpack(sh.log[(w.looked() + 1) % S::kLog].v).verb))) w.start_next();
      start(d, c);
      w.report();
    }
    while (keeper.free_ended()) {}
  }
  bool will_borrow(const Script& s, int c) const {
    const int step = pc[c] / 8 + 1; const bool before = pc[c] % 8 <= kAsk;
    auto ahead = [&](int b) { return b && (step < b || (step == b && before)); };
    return ahead(s.borrow) || ahead(s.borrow2);
  }
  static std::string name(int event) {
    static const char* const what[] = {"main thread goes on", "mover reports", "mover takes the next entry", "compute stream goes on", "a mover's copy ends", "the borrower's stream goes on", "the worker dies", "the next server's worker joins"};
    static const char* const keepers[] = {"hears of a loan", "reads a table given back, or begins again", "shows what has landed", "frees a place", "closes", "opens for the next server", "answers"};
    if (event < kHear) return "card " + std::to_string(event / kEvents) + ": " + what[event % kEvents];
    if (event < kBring) return std::string("keeper ") + keepers[event - kHear];
    return event >= kHide ? "keeper hides " + std::to_string(event - kHide) : "keeper brings " + std::to_string(event - kBring);
  }

  // ---- the main thread ----
  enum { kLook, kSettle, kTake, kAsk, kWork, kLaunch, kDrop, kBack };
  bool main_can(const Script& s, int c) const {
    if (pc[c] / 8 + 1 > s.steps) return false;
    if (pc[c] % 8 == kWork) return work[c].answered();
    if (pc[c] % 8 == kBack && has[c] != after(s, c) && BREAK != 5) return dev[c].compute.n + dev[c].copies.n + dev[c].loan.n == 0;  // memory comes and goes when nothing of the card's runs
    if (pc[c] % 8 != kLook) return true;
    int open = 0; for (int i = 0; i < dev[c].compute.n; ++i) open += dev[c].compute.ops[i].kind == Op::Round;
    return open < s.ahead;
  }
  int after(const Script& s, int c) const {  // how many places the card has behind the loan that ends in its step
    const int step = pc[c] / 8 + 1, n = step == s.back ? s.after : step == s.back2 ? s.after2 : 0;
    return n ? n : has[c];
  }
  void main_step(const Script& s, int c) {
    const int step = pc[c] / 8 + 1;
    auto& w = work[c]; auto& d = dev[c];
    const bool lent = (s.borrow && step >= s.borrow && step <= s.back) || (s.borrow2 && step >= s.borrow2 && step <= s.back2);
    const bool first = step == s.borrow || step == s.borrow2, last = step == s.back || step == s.back2;
    const int at = 8 * (step - 1);
    switch (pc[c] % 8) {
      case kLook: w.look(); ++pc[c]; if (!kSplit) main_step(s, c); return;
      case kSettle: w.settle(); ++pc[c]; if (kFull) return; [[fallthrough]];
      case kTake: w.take(); pc[c] = uint8_t(at + (!lent ? kLaunch : first ? kAsk : kWork)); if (kFull || lent) return; [[fallthrough]];
      case kLaunch: d.compute.push({Op::Round, uint8_t(step), 0, 0, 0, {}}); pc[c] = uint8_t(lent && last ? at + kDrop : 8 * step); return;
      case kAsk: w.ask(); ++pc[c]; return;
      case kWork:  // the borrower's work before the round
        if (s.at_once) { mine[c] = w.table(); pc[c] = uint8_t(at + kBack); return; }
        if (first) mine[c] = w.table(); else d.loan_waits();  // in its second step it writes over what it hides itself, so it waits again
        borrow_work(d, mine[c], has[c], first, w.taken());
        ++pc[c]; return;
      case kDrop:
        if (s.leaves_hole) for (int e = E; e-- > 0;) if (mine[c][e] != kNowhere) { d.loan_waits(); d.loan.push({Op::Copy, uint8_t((e + 1) % E), uint8_t(mine[c][e]), 0, 0, {}}); mine[c][e] = kNowhere; break; }
        ++pc[c]; if (kFull || after(s, c) != has[c]) return; [[fallthrough]];
      default: {
        const int n = after(s, c); const bool moved = n != has[c];
        for (Place& p : mine[c]) if (p != kNowhere && p >= n) p = kNowhere;  // who lay in the last places leaves
        for (; has[c] > n; --has[c]) lose(c, has[c] - 1);
        for (; has[c] < n; ++has[c]) d.bytes[has[c]] = kTorn;
        w.give_back(mine[c], BREAK == 6 && c == 1 && moved ? n - 1 : n, std::array<float, E>{});
        if (s.leaves_hole || moved) d.write_table(mine[c], w.taken());
        if (s.at_once) d.compute.push({Op::Round, uint8_t(step), 0, 0, 0, {}});
        mine[c].fill(kNowhere); pc[c] = uint8_t(8 * step); return;
      }
    }
  }
  void lose(int c, int place) {  // the memory behind it goes to a chat
    Device& d = dev[c];
    const std::string what = "not there: the memory of place " + std::to_string(place) + " goes while ";
    if (d.compute.running) for (uint8_t p : d.table) if (p == place) throw Wrong{what + "round " + std::to_string(d.compute.ops[0].a) + " reads it"};
    for (const Stream* s : {&d.copies, &d.loan}) if (s->running && s->ops[0].b == place) throw Wrong{what + "a copy writes into it"};
    d.bytes[place] = kGone;
  }
  // Every place the table does not name gets the next expert that has none; in a later step the lowest expert of the table gives way first.
  static void borrow_work(Device& d, Table<S>& t, int places, bool first, Position taken) {
    int next = 0;
    if (!first) for (int e = 0; e < E; ++e) if (t[e] != kNowhere) { t[e] = kNowhere; next = e + 1; break; }
    std::array<bool, P> used{}; for (Place p : t) if (p != kNowhere) used[p] = true;
    for (int p = 0; p < places; ++p) {
      if (used[p]) continue;
      int e = -1; for (int i = 0; i < E; ++i) { const int x = (next + i) % E; if (t[x] == kNowhere) { e = x; break; } }
      if (e < 0) break;
      next = e + 1;
      d.loan.push({Op::Copy, uint8_t(e), uint8_t(p), 0, 0, {}});
      t[e] = Place(p);
    }
    d.compute.push({Op::WaitLoan, 0, 0, d.loan.launched, 0, {}});
    d.compute.push({Op::Write, 0, 0, uint8_t(taken), 0, Device::small(t)});
  }

  // ---- the streams ----
  static bool can_run(const Device& d, const Stream& s) {
    if (s.n == 0) return false;
    const Op& op = s.ops[0];
    if (op.kind == Op::WaitLoan) return d.loan.done >= op.n;
    if (op.kind == Op::WaitOwn) return d.compute.done >= op.n && d.copies.done >= op.m;
    return true;
  }
  void start(Device& d, int c) {  // whatever can start or pass without taking time
    for (bool more = true; more;) {
      more = false;
      if (can_run(d, d.compute) && !(d.compute.ops[0].kind == Op::Round && d.compute.running)) { step_compute(d, c); more = true; }
      if (d.copies.n && !d.copies.running) { step_copy(d, d.copies, true); more = true; }
      if (can_run(d, d.loan) && !d.loan.running) { step_loan(d); more = true; }
    }
  }
  void step_loan(Device& d) { if (d.loan.ops[0].kind == Op::Copy) step_copy(d, d.loan, false); else d.loan.pop(); }
  void step_compute(Device& d, int c) {
    Stream& s = d.compute; const Op& op = s.ops[0];
    if (op.kind == Op::Write) { d.table = op.table; d.ended_at = std::max<Position>(d.ended_at, op.n); s.pop(); return; }
    if (op.kind != Op::Round || s.running) { s.pop(); return; }
    const std::string name = "round " + std::to_string(op.a) + " on card " + std::to_string(c);
    for (int e = 0; e < E; ++e) if (d.table[e] != 255 && d.bytes[d.table[e]] != e) throw Wrong{"not whole: " + name + " finds expert " + std::to_string(int(d.bytes[d.table[e]])) + " where its table says " + std::to_string(e)};
    if (known[op.a] == 0) seen[op.a] = d.table; else if (seen[op.a] != d.table) throw Wrong{"not alike: " + name + " has another table than the first card"};
    if (++known[op.a] == C) seen[op.a] = {};
    s.running = true;
  }
  void step_copy(Device& d, Stream& s, bool movers) {
    const Op& op = s.ops[0];
    if (d.bytes[op.b] == kGone) throw Wrong{std::string("not there: ") + (movers ? "the mover" : "the borrower") + " writes into place " + std::to_string(op.b) + ", which has no memory"};
    if (s.running) { d.bytes[op.b] = int8_t(op.a); if (movers) d.landed_at = op.n; s.pop(); return; }
    if (d.compute.n && d.compute.running) for (uint8_t p : d.table) if (p == op.b) throw Wrong{std::string("not still: ") + (movers ? "the mover" : "the borrower") + " writes into place " + std::to_string(op.b) + " while round " + std::to_string(d.compute.ops[0].a) + " reads it"};
    const Stream& other = movers ? d.loan : d.copies;
    if (other.running && other.ops[0].b == op.b) throw Wrong{"not still: two copies write into place " + std::to_string(op.b) + " at once"};
    d.bytes[op.b] = kTorn; s.running = true;
  }

  // ---- the end and the hash ----
  void check_end(const Script& s) const {
    for (int c = 0; c < C; ++c) {
      if (join[c] < 3) throw Wrong{"card " + std::to_string(c) + "'s new worker is never let in"};
      if (pc[c] / 8 < s.steps) throw Wrong{"card " + std::to_string(c) + " waits for ever before step " + std::to_string(pc[c] / 8 + 1)};
      if (dev[c].compute.n || dev[c].copies.n || dev[c].loan.n) throw Wrong{"a stream of card " + std::to_string(c) + " waits for ever"};
    }
    if (!keeper.keeping()) throw Wrong{"the keeper never got the pool back"};
    if (keeper.filling()) throw Wrong{"a Bring never became a Show"};
  }
  struct Mix {
    uint64_t a = 0x9e3779b97f4a7c15, b = 0xc2b2ae3d27d4eb4f;
    void operator()(uint64_t x) { a = (a ^ x) * 0xff51afd7ed558ccd; a ^= a >> 32; b = (b + x) * 0xc4ceb9fe1a85ec53; b ^= b >> 29; }
  };
  // Two worlds count as one when they go on alike: what nobody will read again is left out, and cards are alike.
  Mix hash(const Script& s) const {
    std::array<Mix, C> card; Position read = sh.head.at.v; uint64_t settled = ~uint64_t(0);
    const auto* lent = std::get_if<typename Keeper<S, Sh>::Lent>(&keeper.pool());
    for (int c = 0; c < C; ++c) {
      Mix& m = card[c]; const auto& x = sh.card[c]; const auto& d = dev[c];
      read = std::min({read, work[c].looked(), work[c].taken()});
      settled = std::min(settled, work[c].step() - (pc[c] % 8 == kSettle));
      m(x.landed.at.v), m(x.ended.at.v), m(x.loan.at.v), m(x.back.at.v), m(x.left.at.v), m(has[c]);
      if (s.crash) m(server[c]), m(join[c]), m(owner[c]), m(x.pid.at.v), m(x.token.at.v);
      if (keeper.closed() || !keeper.keeping() || x.back.at.v > keeper.loan() || x.loan.at.v != x.back.at.v) for (const auto& p : x.table) m(p.v);
      work[c].fields(m); m(pc[c]); for (Place p : mine[c]) m(p);
      for (int8_t v : d.bytes) m(uint8_t(v));
      for (uint8_t v : d.table) m(v);
      m(d.ended_at), m(d.landed_at);
      for (const Stream* s : {&d.compute, &d.copies, &d.loan}) {
        m(s->n), m(s->running);
        for (int i = 0; i < s->n; ++i) {
          const Op& o = s->ops[i]; m(o.kind), m(o.a), m(o.b);
          if (o.kind == Op::WaitLoan) m(o.n > d.loan.done ? o.n - d.loan.done : 0);
          else if (o.kind == Op::WaitOwn) m(o.n > d.compute.done ? o.n - d.compute.done : 0), m(o.m > d.copies.done ? o.m - d.copies.done : 0);
          else m(o.n);
          if (o.kind == Op::Write) for (uint8_t v : o.table) m(v);
        }
      }
    }
    if (!lent || lent->read == 0) std::sort(card.begin(), card.end(), [](const Mix& x, const Mix& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    Mix m; for (const Mix& c : card) m(c.a), m(c.b);
    keeper.fields(m);
    if (s.crash) read = 0, settled = 0, m(sh.open.at.v);
    for (const auto& l : sh.step) m(l.at.v >> 40), m(l.at.v >> 40 > settled ? l.at.v : 0);
    m(sh.head.at.v), m(sh.answer.at.v), m(keeper_heard);
    for (Position n = read + 1; n <= sh.head.at.v; ++n) m(sh.log[n % S::kLog].v);
    for (size_t i = 0; i < seen.size(); ++i) { m(known[i]); for (uint8_t v : seen[i]) m(v); }
    m(brings), m(hides), m(fresh);
    return m;
  }
};

struct Seen {  // open addressing, grows by two
  std::vector<std::pair<uint64_t, uint64_t>> at = std::vector<std::pair<uint64_t, uint64_t>>(1 << 16); size_t n = 0;
  bool add(uint64_t a, uint64_t b) {
    if (a == 0 && b == 0) a = 1;
    if (n * 10 > at.size() * 7) { auto old = std::move(at); at.assign(old.size() * 2, {}); for (auto& k : old) if (k.first || k.second) put(k.first, k.second); }
    if (!put(a, b)) return false;
    ++n; return true;
  }
  bool put(uint64_t a, uint64_t b) { for (size_t i = a & (at.size() - 1);; i = (i + 1) & (at.size() - 1)) { if (!at[i].first && !at[i].second) { at[i] = {a, b}; return true; } if (at[i].first == a && at[i].second == b) return false; } }
};

enum class Verdict { Holds, Wrong, Inconclusive };
template <int C, int E, int P>
Verdict run(const char* title, const Script& s, size_t most) {
  using W = World<C, E, P>;
  struct Frame { W world; int next = 0, event = -1; };
  std::vector<std::unique_ptr<Frame>> stack; size_t depth = 0, ends = 0, events = 0; Seen done; std::string wrong;
  auto push = [&](const W& w, int event) { if (stack.size() == depth) stack.push_back(std::make_unique<Frame>()); Frame& f = *stack[depth++]; f.world = w; f.next = 0; f.event = event; };
  const std::string label = std::to_string(C) + " cards, " + title;
  W next;
  try {
    { W w(s); auto h = w.hash(s); done.add(h.a, h.b); push(w, -1); }
    while (depth) {
      Frame& f = *stack[depth - 1];
      next = f.world;
      int event;
      try { event = next.go(s, f.next); } catch (const Broken& b) { throw Wrong{std::string("moves.h stops: ") + b.what()}; }
      if (event < 0) { if (f.next == 0) { ++ends; f.world.check_end(s); } --depth; continue; }
      ++f.next; ++events;
      const auto h = next.hash(s);
      if (!done.add(h.a, h.b)) continue;
      if (done.n > most) { printf("%-46s INCONCLUSIVE: more than %zu states\n", label.c_str(), most); fflush(stdout); return Verdict::Inconclusive; }
      push(next, event);
    }
  } catch (const Wrong& w) { wrong = w.what; }
  if (wrong.empty()) { printf("%-46s holds: %zu states, %zu events, %zu ends\n", label.c_str(), done.n, events, ends); fflush(stdout); return Verdict::Holds; }
  printf("%-46s WRONG after %zu states: %s\n", label.c_str(), done.n, wrong.c_str());
  if (getenv("SHOW")) for (size_t i = 1; i < depth; ++i) printf("    %s\n", W::name(stack[i]->event).c_str());
  fflush(stdout);
  return Verdict::Wrong;
}

int main(int argc, char** argv) {
  const size_t most = argc > 1 ? strtoull(argv[1], nullptr, 10) : 60'000'000;
  const bool stop_at_first = argc > 2 && std::string(argv[2]) == "broken";
  int holds = 0, wrong = 0, open = 0;
  auto count = [&](Verdict v) { ++(v == Verdict::Holds ? holds : v == Verdict::Wrong ? wrong : open); return !(stop_at_first && wrong); };
  const Script turn{.steps = 3, .ahead = 2, .brings = 2, .hides = 1}, loan{.steps = 3, .ahead = 2, .borrow = 2, .back = 2, .brings = 2, .hides = 1},
      hole{.steps = 3, .ahead = 2, .borrow = 1, .back = 2, .brings = 2, .hides = 1, .leaves_hole = true}, loans{.steps = 4, .ahead = 2, .borrow = 1, .back = 1, .borrow2 = 2, .back2 = 3, .brings = 2, .hides = 1, .leaves_hole = true},
      crash{.steps = 2, .ahead = 1, .brings = 2, .hides = 1, .crash = true}, crash_loan{.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .leaves_hole = true, .crash = true};
  if (kFull) {
    (void)(count(run<2, 2, 1>("one place, two experts", {.steps = 2, .ahead = 2, .brings = 2, .hides = 1}, most)) && count(run<2, 2, 1>("a loan of one step", {.steps = 2, .ahead = 1, .borrow = 2, .back = 2, .brings = 1, .hides = 1}, most)) &&
           count(run<2, 2, 1>("a loan, a hole in the table", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .leaves_hole = true}, most)) &&
           count(run<2, 2, 2>("a loan gives back a place fewer", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .after = 1}, most)));
  } else {
    (void)(count(run<2, 2, 1>("one place, two experts", turn, most)) && count(run<2, 2, 1>("a loan of one step", loan, most)) && count(run<2, 2, 1>("a loan, a hole in the table", hole, most)) &&
           count(run<2, 2, 1>("a late copy of the borrower's", {.steps = 3, .ahead = 2, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .leaves_hole = true}, most)) &&
           count(run<2, 2, 1>("a crash, a new server", crash, most)) && count(run<2, 2, 1>("a crash in a loan", crash_loan, most)) &&
           count(run<2, 2, 1>("two loans one after the other", loans, most)) && count(run<2, 3, 2>("two places, three experts", {.steps = 4, .ahead = 2, .brings = 3, .hides = 2}, most)) &&
           count(run<2, 3, 2>("two places, a loan, a hole", {.steps = 3, .ahead = 2, .borrow = 2, .back = 2, .brings = 3, .hides = 1, .leaves_hole = true}, most)) &&
           count(run<2, 2, 2>("a loan gives back a place fewer", {.steps = 3, .ahead = 2, .borrow = 1, .back = 1, .brings = 2, .hides = 1, .after = 1}, most)) &&
           count(run<2, 2, 2>("a loan gives back a place more", {.steps = 3, .ahead = 2, .borrow = 1, .back = 1, .brings = 2, .hides = 1, .places = 1, .after = 2}, most)) &&
           count(run<2, 2, 2>("a place fewer, back before the round", {.steps = 3, .ahead = 2, .borrow = 2, .back = 2, .brings = 2, .hides = 1, .after = 1, .at_once = true}, most)) &&
           count(run<2, 2, 2>("a place more, back before the round", {.steps = 3, .ahead = 2, .borrow = 2, .back = 2, .brings = 2, .hides = 1, .places = 1, .after = 2, .at_once = true}, most)) &&
           count(run<2, 3, 2>("fewer and more again, three experts", {.steps = 3, .ahead = 1, .borrow = 1, .back = 1, .borrow2 = 2, .back2 = 2, .brings = 2, .hides = 1, .after = 1, .after2 = 2}, most)) &&
           count(run<2, 2, 2>("a crash behind a loan of fewer places", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .after = 1, .crash = true}, most)) &&
           count(run<2, 2, 2>("a crash behind a loan of more places", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .places = 1, .after = 2, .crash = true}, most)) &&
           count(run<3, 2, 2>("a loan gives back a place fewer", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 1, .hides = 1, .after = 1}, most)) &&
           count(run<3, 2, 1>("one place, two experts", turn, most)) && count(run<3, 2, 1>("a loan of one step", loan, most)) && count(run<3, 2, 1>("a crash, a new server", {.steps = 1, .ahead = 1, .brings = 1, .hides = 1, .crash = true}, most)) &&
           count(run<4, 2, 1>("one place, two experts", {.steps = 3, .ahead = 1, .brings = 2, .hides = 1}, most)) && count(run<4, 2, 1>("a loan of one step", {.steps = 2, .ahead = 1, .borrow = 1, .back = 1, .brings = 2, .hides = 1}, most)));
  }
  printf("%d worlds hold, %d wrong, %d inconclusive\n", holds, wrong, open);
  return wrong ? 1 : open ? 3 : 0;
}
