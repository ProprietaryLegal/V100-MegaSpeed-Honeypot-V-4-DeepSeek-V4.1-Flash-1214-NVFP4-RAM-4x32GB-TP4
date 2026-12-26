// SPDX-License-Identifier: Apache-2.0
// See lane.h: who computes what of a turn, and when. The arithmetic is lane_kernel.h's.
#include "lane.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <x86intrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "counts.h"
#include "lane_kernel.h"
#include "learned.h"
#if __has_include("turn.h")
#include "turn.h"
#endif

namespace v41ram {
using namespace kernel;
namespace {

// ---- the threads ----------------------------------------------------------------------------------------------------
template <class T>
struct Aligned {  // n objects at a page's start
  explicit Aligned(size_t n) : at(static_cast<T*>(std::aligned_alloc(4096, (n * sizeof(T) + 4095) / 4096 * 4096))) {
    if (!at) throw std::bad_alloc();
  }
  ~Aligned() { std::free(at); }
  Aligned(const Aligned&) = delete;
  Aligned& operator=(const Aligned&) = delete;
  T* const at;
};

// The routes of a part go through sums() six at a time; behind one another lie the groups, each [blocks][block_bytes(its rows)].
constexpr int groups(int routes) { return (routes + kRows - 1) / kRows; }
constexpr int in_group(int routes, int g) { return std::min(kRows, routes - g * kRows); }
constexpr size_t side_by_side(int routes, int blocks) { return blocks * (64 * static_cast<size_t>(routes) + 32 * static_cast<size_t>(groups(routes))); }

// ---- how a turn is cut into units
// A turn's parts are taken kBatch at a time, and every batch in two stages: up, a unit for every inner block of every part (its gate and up tiles
// and the activation), then down, a unit for every kDownTiles output tiles of each half, all parts of the batch in it. Every thread has its own
// range of a stage's units, the same share as all others, and takes them from the front; whoever is through takes the last ones of the others.
// What a unit gives lies in the memory of the thread that computed it and is made known by one word. So a unit may be computed twice, by two
// threads: the first one counts. That is how a turn goes on when Linux has put a thread off its core in the middle of a unit, and that thread
// does no harm when it comes back in a later turn: every word carries its turn's number, and what it says of an older turn is not taken.
// Only the last step, some output columns written to where the cards read them, is one thread's alone: a fraction of a microsecond.
constexpr int kBatch = 8, kDownTiles = 2, kChunks = kOutTiles / kDownTiles, kChunkColumns = kDownTiles * kBlock;
constexpr int kGroup = 8;  // chunks that are counted together
static_assert(kQuarter % kChunkColumns == 0 && kChunks % kGroup == 0);

using Word = std::atomic<uint64_t>;  // the turn's number in the upper half; a word with another number counts as untouched
constexpr uint64_t word(uint32_t turn, uint32_t value) { return uint64_t(turn) << 32 | value; }
constexpr uint32_t turn_of(uint64_t w) { return static_cast<uint32_t>(w >> 32); }
constexpr uint32_t value_of(uint64_t w) { return static_cast<uint32_t>(w); }

struct alignas(kLine) Lonely {  // a word in a line of its own
  Word at{0};
};

// One less of `all`; what is left.
uint32_t count_down(Word& w, uint32_t turn, uint32_t all) {
  uint64_t was = w.load(std::memory_order_relaxed);
  for (;;) {
    const uint32_t left = (turn_of(was) == turn ? value_of(was) : all) - 1;
    if (w.compare_exchange_weak(was, word(turn, left), std::memory_order_acq_rel, std::memory_order_relaxed)) return left;
  }
}
// The first one to say it in this turn; not one that comes when `started` tells of another turn. (Should that begin just behind the look, the
// word gets an old number, which counts for nothing.)
bool say_first(Word& w, const std::atomic<uint32_t>& started, uint32_t turn, uint32_t value) {
  uint64_t was = w.load(std::memory_order_acquire);
  while (turn_of(was) != turn && started.load(std::memory_order_acquire) == turn)
    if (w.compare_exchange_weak(was, word(turn, value), std::memory_order_acq_rel, std::memory_order_acquire)) return true;
  return false;
}

// Memory that takes room only where it is written, by the thread that writes it.
class Ground {
 public:
  explicit Ground(size_t bytes) : bytes_((bytes + 4095) / 4096 * 4096), at_(mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0)) {
    if (at_ == MAP_FAILED) throw std::bad_alloc();
  }
  ~Ground() { munmap(at_, bytes_); }
  Ground(const Ground&) = delete;
  Ground& operator=(const Ground&) = delete;
  uint8_t* data() const { return static_cast<uint8_t*>(at_); }
  size_t size() const { return bytes_; }

 private:
  const size_t bytes_;
  void* const at_;
};

// A turn as the threads read it. Its tables never move, so that a thread may copy it while the caller writes the next one: it looks afterwards
// whether that happened and drops the copy.
struct Sheet {
  Desk desk{};
  int layer = 0, rows = 0, parts = 0, routes = 0;
  std::vector<Part> part;
  std::vector<int> row, from;  // of a route: its row in y and in x
  std::vector<float> weight;
  std::vector<int> place;     // of a route's row among the different rows of its batch
  std::vector<int> begin;     // of a batch's rows in `row_of`; the last: the end
  std::vector<int> row_of;
  bool rung = false;  // begun by the bells: nobody waits for `finished`, the last thread ends it
  Sheet(size_t most_parts, size_t most_routes)
      : part(most_parts), row(most_routes), from(most_routes), weight(most_routes), place(most_routes), begin((most_parts + kBatch - 1) / kBatch + 1), row_of(most_routes) {}

  int batches() const { return (parts + kBatch - 1) / kBatch; }
  void copy(const Sheet& other) {
    desk = other.desk, layer = other.layer, rows = other.rows, rung = other.rung;
    parts = std::clamp(other.parts, 0, static_cast<int>(part.size())), routes = std::clamp(other.routes, 0, static_cast<int>(row.size()));
    std::copy_n(other.part.begin(), parts, part.begin()), std::copy_n(other.row.begin(), routes, row.begin()), std::copy_n(other.weight.begin(), routes, weight.begin());
    std::copy_n(other.from.begin(), routes, from.begin());
    std::copy_n(other.place.begin(), routes, place.begin()), std::copy_n(other.begin.begin(), batches() + 1, begin.begin());
    std::copy_n(other.row_of.begin(), std::clamp(begin[batches()], 0, static_cast<int>(row_of.size())), row_of.begin());
  }
};

struct Unit {  // in 32 bits: stage, the thread whose range it is of, its place there
  int stage, range, k;
  constexpr uint32_t code() const { return static_cast<uint32_t>(stage << 18 | range << 10 | k); }
  static constexpr Unit of(uint32_t code) { return {static_cast<int>(code >> 18), static_cast<int>(code >> 10 & 255), static_cast<int>(code & 1023)}; }
};
constexpr uint32_t kNone = ~0u;
static_assert(kBatch * kInnerBlocks <= 1024);

struct alignas(kLine) Doing {  // what a thread is at, for the others
  Word unit{0}, helped{0};
  std::atomic<uint64_t> since{0};  // the time stamp counter
};

// One thread's own room, from its own half of the RAM.
struct Room {
  Room(size_t most_parts, size_t most_routes, size_t most_rows, size_t stages, size_t threads)
      : sheet(most_parts, most_routes),
        // The last megabyte stays empty: a thread that comes back from an older turn reads somewhere, and what it makes of that is not taken.
        ground((kInnerBlocks * 96 + 2 * kHidden * sizeof(float)) * most_routes + kInnerBlocks * 64 * most_parts + (1 << 20)),
        x(side_by_side(kPartRoutes, kUpBlocks)), inner(kBatch * side_by_side(kPartRoutes, kInnerBlocks)), gate(kPartRoutes * kBlock), sum(most_rows * kChunkColumns),
        through(stages * threads), up_known(stages / 2) {
    std::memset(x.at, 0, side_by_side(kRows, kUpBlocks));
    std::memset(ground.data(), 0, 1 << 16);
  }
  Sheet sheet;
  Ground ground;          // what this thread's units gave in this turn
  size_t used = 0;
  Aligned<uint8_t> x;     // the rows of one part as integers, side by side
  uint64_t x_of = 0;      // turn and part
  Aligned<uint8_t> inner;  // of a batch's parts, card by card: what gate, up and the activation left behind for down, times weight and down's factor
  struct Kept {
    uint64_t of = 0;     // turn and part
    uint32_t cards = 0;  // as bits
  } kept[kBatch];        // what `inner` holds: another part's blocks lie elsewhere there, over all cards'
  Aligned<float> gate;     // [routes][32]
  Aligned<float> sum;      // [rows][kChunkColumns]
  alignas(32) float out[kRows * kBlock];
  std::vector<uint32_t> through;  // [stages][threads]: the turn in which that range was seen with nothing left to take
  std::vector<uint64_t> up_known;  // [batches]: the turn, and how many of its inner blocks were seen known, from the front
  double pace[2] = {};     // ticks that a unit of up and of down lately took for every row and one more
  uint32_t dice = 1;
  Reading reading;         // its own part of the weights of the down stage that it waits for
  uint64_t reading_of = 0;  // turn and stage
  Reading ahead;           // of the guess: as many ranges for each of its experts
  uint32_t ahead_of = 0;

  uint8_t* take(size_t bytes) {
    uint8_t* at = ground.data() + used;
    used += (bytes + 63) / 64 * 64;
    if (used + (1 << 20) > ground.size()) throw std::bad_alloc();
    return at;
  }
};

void pin(int cpu) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (const int e = pthread_setaffinity_np(pthread_self(), sizeof set, &set)) throw std::runtime_error("no thread on processor " + std::to_string(cpu) + ": " + std::strerror(e));
}

[[noreturn]] void cannot_be(const char* what) { throw std::runtime_error(std::string("a turn that cannot be: ") + what); }

}  // namespace

void plan_of(const Ask& ask, const Guess& guess, Plan& plan) {
  if (ask.layer >= kLayers) cannot_be("layer");
  if (ask.rows < 1 || ask.rows > kRows) cannot_be("rows");
  if (ask.routes == 0 || ask.routes >> (ask.rows * kTop)) cannot_be("routes");
  plan.layer = static_cast<int>(ask.layer), plan.rows = static_cast<int>(ask.rows), plan.guessed = 0;
  plan.parts.clear(), plan.row.clear(), plan.weight.clear();
  uint64_t of[kRoutes];  // every part's routes, as bits
  for (uint64_t left = ask.routes; left; left &= left - 1) {
    const int route = __builtin_ctzll(left), expert = ask.expert[route];
    if (expert >= kExperts) cannot_be("expert");
    size_t p = 0;
    while (p < plan.parts.size() && plan.parts[p].expert != expert) ++p;
    if (p == plan.parts.size()) plan.parts.push_back({expert, 0, 0, ask.blocks[route]}), of[p] = 0;
    if (of[p] >> (route / kTop * kTop) & 63) cannot_be("an expert twice in one row");
    if (ask.blocks[route] > kParts || ask.blocks[route] != plan.parts[p].share) cannot_be("the cards' share of an expert");
    of[p] |= uint64_t(1) << route;
  }
  size_t ours = 0;
  for (size_t p = 0; p < plan.parts.size(); ++p)
    if (plan.parts[p].share < kParts) plan.parts[ours] = plan.parts[p], of[ours++] = of[p];
  plan.parts.resize(ours);
  if (guess.layer == plan.layer)
    for (int g = 0; g < guess.experts; ++g)
      for (size_t p = plan.guessed; p < plan.parts.size(); ++p)
        if (plan.parts[p].expert == guess.expert[g]) {
          std::swap(plan.parts[plan.guessed], plan.parts[p]), std::swap(of[plan.guessed], of[p]), ++plan.guessed;
          break;
        }
  for (size_t p = 0; p < plan.parts.size(); ++p) {
    plan.parts[p].first = static_cast<int>(plan.row.size());
    for (uint64_t left = of[p]; left; left &= left - 1) plan.row.push_back(__builtin_ctzll(left) / kTop), plan.weight.push_back(ask.weight[__builtin_ctzll(left)]);
    plan.parts[p].routes = static_cast<int>(plan.row.size()) - plan.parts[p].first;
  }
}

struct Lane::Impl {
  const uint8_t* const store;
  const Factors& factors;
  const LaneOptions options;
  const int threads, per_side, all_threads;  // per_side: threads of a half, each with its own range of the units; all: with those for lists alone
  const size_t most_parts, stages;
  std::vector<std::unique_ptr<Room>> rooms;
  Sheet sheet;                     // the turn; written by the caller alone
  std::vector<int> place_of_row;   // for make_sheet
  alignas(kLine) std::atomic<uint32_t> sheet_of{0};  // twice the turn's number when the sheet is whole, odd while it is written
  alignas(kLine) std::atomic<uint32_t> started{0};
  alignas(kLine) std::atomic<uint32_t> finished{0};  // the last turn that is done
  alignas(kLine) std::atomic<uint32_t> lists{0};     // the last turn of more rows than a round has
  std::vector<Lonely> range;                         // [stages][threads]: how much of it is taken, from the front and from the back
  std::vector<Word> up_at, down_at;                  // [batches][kBatch][kInnerBlocks], [batches][halves][kChunks]: who has the unit's values, and where
  std::vector<Word> handed;                          // [kChunks]: somebody writes these columns to the desk
  std::array<Lonely, kChunks / kGroup> group_left;   // columns not yet there
  Lonely all_left;                                   // groups
  std::vector<Doing> doing;
  std::atomic<uint64_t> twice{0};  // units that a thread did because another one was away
  alignas(kLine) std::atomic<uint32_t> guesses{0};  // counts them; the one that holds is guess_ring[guesses % 8]
  Guess guess_ring[8];                             // a thread that reads one while seven more come pulls something useless, nothing worse
  alignas(kLine) std::atomic<bool> resting{false};
  std::atomic<bool> quit{false};
  Lane& lane;
  Bells* const bells;
  alignas(kLine) std::atomic<bool> taken{true};  // somebody answers the bells, or a turn that they began is not over, or the caller is in the lane, or it does not stand yet
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
  uint32_t caller_seen = 0;  // the last turn the caller had a part in
  std::vector<std::thread> crew;

  static const LaneOptions& checked(const LaneOptions& o) {
    const int n = static_cast<int>(o.cpus.size());
    if (n < 1 || n > kInnerBlocks) throw std::runtime_error("the lane wants 1 to 72 threads");
    if (o.halves != 1 && (o.halves != 2 || n % 2)) throw std::runtime_error("one half, or two with as many threads each");
    if (o.most_rows < kRows || o.most_routes < kRoutes) throw std::runtime_error("the lane takes at least a round's rows and routes");
    if (o.also.size() + o.cpus.size() > 255) throw std::runtime_error("the lane has at most 255 threads");
    if (o.near_bytes % kTileCodes) throw std::runtime_error("near: a multiple of 512 bytes");
    return o;
  }
  // The most parts of a turn: every route alone in its part for a small turn; else one of each expert and one of each part that a crowded expert is cut into.
  static size_t parts_of(const LaneOptions& o) { return std::min<size_t>(o.most_routes, kExperts + o.most_routes / kPartRoutes); }

  Impl(const uint8_t* s, const Factors& f, const LaneOptions& o, Lane& l, Bells* b)
      : store(s), factors(f), options(checked(o)), threads(static_cast<int>(o.cpus.size())), per_side(threads / o.halves), all_threads(threads + static_cast<int>(o.also.size())),
        most_parts(parts_of(o)),
        stages((most_parts + kBatch - 1) / kBatch * 2), rooms(all_threads), sheet(most_parts, o.most_routes), place_of_row(o.most_rows, -1), range(stages * threads), up_at(stages / 2 * kBatch * kInnerBlocks), down_at(stages / 2 * o.halves * kChunks), handed(kChunks), doing(all_threads), lane(l), bells(b) {
    pin(options.cpus[0]);
    std::atomic<int> ready{1};
    const auto furnish = [this](int i) {  // by the thread itself: its pages come from its own half
      rooms[i] = std::make_unique<Room>(most_parts, options.most_routes, options.most_rows, stages, threads);
      rooms[i]->dice = static_cast<uint32_t>(i) * 2654435761u + 1;
    };
    furnish(0);
    for (int i = 1; i < threads; ++i)
      crew.emplace_back([this, i, &ready, furnish] {
        pin(options.cpus[i]);
        furnish(i);
        ++ready;
        for (uint32_t seen = 0;;) {
          seen = next_after(seen, i);
          if (quit.load(std::memory_order_relaxed)) return;
          work(i, seen);
        }
      });
    for (int i = threads; i < all_threads; ++i)
      crew.emplace_back([this, i, &ready, furnish] {
        pin(options.also[i - threads]);
        const sched_param none{};
        if (sched_setscheduler(0, SCHED_IDLE, &none)) throw std::runtime_error(std::string("no thread at the lowest priority: ") + std::strerror(errno));
        furnish(i);
        uint32_t seen = lists.load();
        ++ready;
        for (;; work(i, seen)) {
          lists.wait(seen, std::memory_order_acquire);
          seen = lists.load(std::memory_order_acquire);
          if (quit.load(std::memory_order_relaxed)) return;
        }
      });
    while (ready.load() != all_threads) _mm_pause();
  }
  ~Impl() {
    quit = true;
    const uint32_t end = started.load(std::memory_order_relaxed) + 1;
    start(end);
    lists.store(end, std::memory_order_release), lists.notify_all();
    for (auto& t : crew) t.join();
  }

  void start(uint32_t turn) {
    started.store(turn, std::memory_order_release);
    if (resting.exchange(false, std::memory_order_relaxed)) started.notify_all();
  }
  uint32_t next_after(uint32_t seen, int i) {
    for (;;) {
      for (int looks = 0; looks < 1000; ++looks) {
        const uint32_t now = started.load(std::memory_order_acquire);
        if (now != seen) return now;
        if (!answer_bells() && !read_ahead(i)) _mm_pause();
      }
      if (resting.load(std::memory_order_relaxed)) started.wait(seen, std::memory_order_acquire);  // back at once if it has changed
    }
  }

  bool enter() { return !taken.load(std::memory_order_relaxed) && !taken.exchange(true, std::memory_order_acquire); }
  void leave() { taken.store(false, std::memory_order_release); }
  bool answer_bells() {
    if (!bells || !bells->call() || !enter()) return false;
    try {
      if (bells->answer(lane)) return true;  // the turn has it now
      leave();
    } catch (...) {  // for the caller; nobody answers any more
      failure = std::current_exception(), failed.store(true, std::memory_order_release);
    }
    return false;
  }
  bool step() {
    if (failed.load(std::memory_order_acquire)) std::rethrow_exception(failure);
    if (started.load(std::memory_order_acquire) == caller_seen && !answer_bells()) return false;
    caller_seen = started.load(std::memory_order_acquire);
    work(0, caller_seen);
    return true;
  }

  // ---- where a unit lies
  int half_of(int thread) const { return thread < threads ? thread / per_side : (thread - threads) * options.halves / (all_threads - threads); }
  int place_of(int thread) const { return thread % per_side; }
  int cards() const { return kCards / options.halves; }
  // Where the ranges of a half's threads begin among `n` things. Of an odd part the middle ones fall to the thread before: two parts make equal ranges.
  int cut(int place, int n, int part) const { return (n * place + (part % 2 ? per_side - 1 : 0)) / per_side; }
  static int share_of(const Sheet& s, int part) { return s.part[part].share; }  // of a part: so many of its inner blocks are the cards', the first of every record
  int inner_blocks(const Sheet& s, int part) const { return cards() * (kDownBlocks - share_of(s, part)); }  // the lane's, in one half

  int units(const Sheet& s, int stage, int thread) const {
    const int place = thread % per_side;
    if (stage % 2) return kChunks * (place + 1) / per_side - kChunks * place / per_side;
    int n = 0;
    for (int p = stage / 2 * kBatch; p < std::min(s.parts, (stage / 2 + 1) * kBatch); ++p) n += cut(place + 1, inner_blocks(s, p), p) - cut(place, inner_blocks(s, p), p);
    return n;
  }
  struct Inner {
    int part, card, block;
    int at() const { return card * kDownBlocks + block; }
  };
  Inner inner_unit(const Sheet& s, const Unit& u) const {
    const int place = u.range % per_side;
    for (int p = u.stage / 2 * kBatch, k = u.k;; ++p) {
      const int n = inner_blocks(s, p), begin = cut(place, n, p), count = cut(place + 1, n, p) - begin;
      if (k < count) {
        const int share = share_of(s, p), of_card = kDownBlocks - share, at = begin + k;
        return {p, half_of(u.range) * cards() + at / of_card, share + at % of_card};
      }
      k -= count;
    }
  }
  int chunk_of(const Unit& u) const { return kChunks * (u.range % per_side) / per_side + u.k; }

  Word& known(const Sheet& s, const Unit& u) {
    if (u.stage % 2) return down_at[static_cast<size_t>(u.stage / 2 * options.halves + half_of(u.range)) * kChunks + chunk_of(u)];
    const Inner at = inner_unit(s, u);
    return up_at[static_cast<size_t>(at.part) * kInnerBlocks + at.at()];
  }
  const uint8_t* values(uint64_t known) const { return rooms[value_of(known) >> 24]->ground.data() + static_cast<size_t>(value_of(known) & 0xFFFFFF) * 64; }

  // Tile t of gate and up: gate's 18, then up's; tile t of down.
  const uint8_t* record(const Sheet& s, int part, int card) const { return store + record_at(s.layer, card, s.part[part].expert); }
  static const uint8_t* up_codes(const uint8_t* record, int t) { return record + kUpCodesAt + static_cast<size_t>(t) * kUpBlocks * kTileCodes; }
  static const uint8_t* up_words(const uint8_t* record, int t) { return record + kUpScalesAt + static_cast<size_t>(t) * stretches(kUpBlocks) * kWords; }
  static const uint8_t* down_codes(const uint8_t* record, int t) { return record + kDownCodesAt + static_cast<size_t>(t) * kDownBlocks * kTileCodes; }
  static const uint8_t* down_words(const uint8_t* record, int t) { return record + kDownScalesAt + static_cast<size_t>(t) * stretches(kDownBlocks) * kWords; }

  // What a thread reads first of a unit, for the one before it.
  Beside before(const Sheet& s, Unit u) const {
    if (u.k >= units(s, u.stage, u.range)) {
      if (u.stage % 2) return {options.near_bytes, options.passing, store, store};  // the turn's end, or the next batch: whatever lies there
      ++u.stage, u.k = 0;
      if (u.k >= units(s, u.stage, u.range)) return {options.near_bytes, options.passing, store, store};
    }
    if (u.stage % 2) {
      const int part = u.stage / 2 * kBatch, tile = chunk_of(u) * kDownTiles;
      const uint8_t* r = record(s, part, half_of(u.range) * cards());
      return {options.near_bytes, options.passing, down_codes(r, tile) + share_of(s, part) * kTileCodes, down_words(r, tile)};
    }
    const Inner at = inner_unit(s, u);
    const uint8_t* r = record(s, at.part, at.card);
    return {options.near_bytes, options.passing, up_codes(r, at.block), up_words(r, at.block)};
  }

  // ---- what thread i reads of an expert
  void list_up(int i, int layer, int expert, int share, Reading& reading) const {
    const int of_card = kDownBlocks - share, place = i % per_side;
    for (int at = cut(place, cards() * of_card, 0), end = cut(place + 1, cards() * of_card, 0); at < end;) {
      const int card = at / of_card, stop = std::min(end, (card + 1) * of_card), first = share + at % of_card;
      const uint8_t* r = store + record_at(layer, half_of(i) * cards() + card, expert);
      for (const int t : {first, first + kDownBlocks}) reading.add(up_words(r, t), (stop - at) * stretches(kUpBlocks) * kWords), reading.add(up_codes(r, t), (stop - at) * kUpBlocks * kTileCodes);
      at = stop;
    }
  }
  void list_down(int i, int layer, int expert, int share, Reading& reading) const {
    const int place = i % per_side, begin = kChunks * place / per_side * kDownTiles, tiles = kChunks * (place + 1) / per_side * kDownTiles - begin;
    const int run = share ? 1 : tiles, blocks = share ? kDownBlocks - share : tiles * kDownBlocks;  // tiles that are read in one stretch
    for (int card = half_of(i) * cards(); card < (half_of(i) + 1) * cards(); ++card) {
      const uint8_t* r = store + record_at(layer, card, expert);
      reading.add(down_words(r, begin), tiles * stretches(kDownBlocks) * kWords);
      for (int t = begin; t < begin + tiles; t += run) reading.add(down_codes(r, t) + share * kTileCodes, blocks * kTileCodes);
    }
  }
  // Half a microsecond of what the guess wants of thread i.
  bool read_ahead(int i) {
    Room& room = *rooms[i];
    const uint32_t number = guesses.load(std::memory_order_acquire);
    if (room.ahead_of != number) {
      room.ahead_of = number;
      const Guess guess = guess_ring[number % 8];
      room.ahead.clear();
      for (int g = 0; g < guess.experts; ++g) list_up(i, guess.layer, guess.expert[g], 0, room.ahead), list_down(i, guess.layer, guess.expert[g], 0, room.ahead);
    }
    return room.ahead.read(64) > 0;
  }

  // ---- a unit
  void nap(Room& room) const {  // for tests: a thread that Linux puts off its core
    if (!options.asleep) return;
    room.dice ^= room.dice << 13, room.dice ^= room.dice >> 17, room.dice ^= room.dice << 5;
    if (room.dice % options.asleep == 0) std::this_thread::sleep_for(std::chrono::milliseconds(3));
  }
  static void only_read(const uint8_t* codes, const uint8_t* words, int blocks, int stretches) {
    __m256i all = _mm256_setzero_si256();
    const auto read = [&](const uint8_t* at, size_t bytes) {
      for (const uint8_t* end = at + bytes; at < end; at += kLine) all = _mm256_or_si256(all, _mm256_load_si256(reinterpret_cast<const __m256i*>(at)));
    };
    read(codes, blocks * kTileCodes), read(words, stretches * kWords);
    asm volatile("" : : "x"(all));
  }

  // The rows of a part, side by side as integers.
  void take_rows(Room& room, uint32_t turn, int p) const {
    if (room.x_of == word(turn, p + 1)) return;
    const Sheet& s = room.sheet;
    const Part& part = s.part[p];
    for (int g = 0; g < groups(part.routes); ++g) {
      const int n = in_group(part.routes, g);
      for (int r = 0; r < n; ++r) {
        const uint16_t* of_card_0 = s.desk.x + static_cast<size_t>(s.from[part.first + g * kRows + r]) * kQuarter;
        uint8_t* to = room.x.at + side_by_side(g * kRows, kUpBlocks);
        for (int b = 0; b < kUpBlocks; ++b, to += block_bytes(n)) {
          constexpr int kOfCard = kUpBlocks / kCards;
          const uint16_t* x = of_card_0 + b / kOfCard * s.desk.x_rows * kQuarter + b % kOfCard * kBlock;
          const auto load = [&](int i) { return _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i*>(x + 8 * i))); };
          put_step(to, n, r, quantize(load(0), load(1), load(2), load(3), to + 64 * r));
        }
      }
    }
    room.x_of = word(turn, p + 1);
  }

  // Gate, up and the activation of one inner block.
  uint8_t* up(Room& room, uint32_t turn, const Unit& u) const {
    const Sheet& s = room.sheet;
    const Inner at = inner_unit(s, u);
    const Part& part = s.part[at.part];
    const uint8_t *r = record(s, at.part, at.card), *gate_codes = up_codes(r, at.block), *codes = up_codes(r, at.block + kDownBlocks);
    const uint8_t *gate_words = up_words(r, at.block), *words = up_words(r, at.block + kDownBlocks);
    uint8_t* to = room.take(side_by_side(part.routes, 1));
    if (options.only_read) return only_read(gate_codes, gate_words, kUpBlocks, stretches(kUpBlocks)), only_read(codes, words, kUpBlocks, stretches(kUpBlocks)), to;
    take_rows(room, turn, at.part);
    const float* factor = factors.at[s.layer][at.card][part.expert];
    const Beside then_up{options.near_bytes, options.passing, codes, words}, then = before(s, {u.stage, u.range, u.k + 1});
    for (int g = 0; g < groups(part.routes); ++g)
      kSums[in_group(part.routes, g)](gate_codes, gate_words, 0, kUpBlocks, room.x.at + side_by_side(g * kRows, kUpBlocks), room.gate.at + g * kRows * kBlock, then_up);
    alignas(32) float up_out[kRows * kBlock];
    const __m256 f = _mm256_set1_ps(factor[0]);
    for (int g = 0; g < groups(part.routes); ++g) {
      const int n = in_group(part.routes, g);
      kSums[n](codes, words, 0, kUpBlocks, room.x.at + side_by_side(g * kRows, kUpBlocks), up_out, then);
      uint8_t* block = to + side_by_side(g * kRows, 1);
      for (int j = 0; j < n; ++j) {
        const float* gate = room.gate.at + (g * kRows + j) * kBlock;
        const __m256 w = _mm256_set1_ps(s.weight[part.first + g * kRows + j] * factor[1]);
        const auto eight = [&](int k) {
          return _mm256_mul_ps(w, inner(_mm256_mul_ps(f, _mm256_loadu_ps(gate + 8 * k)), _mm256_mul_ps(f, _mm256_loadu_ps(up_out + kBlock * j + 8 * k))));
        };
        put_step(block, n, j, quantize(eight(0), eight(1), eight(2), eight(3), block + 64 * j));
      }
    }
    return to;
  }

  // The inner blocks of a part that one card's record of down wants, side by side.
  const uint8_t* inner_blocks_of(Room& room, uint32_t turn, int p, int card) const {
    const Sheet& s = room.sheet;
    const int routes = s.part[p].routes, first = card * kDownBlocks;
    uint8_t* all = room.inner.at + p % kBatch * side_by_side(kPartRoutes, kInnerBlocks);
    Room::Kept& kept = room.kept[p % kBatch];
    if (kept.of != word(turn, p + 1)) kept = {word(turn, p + 1), 0};
    if (kept.cards >> card & 1) return all;
    kept.cards |= 1u << card;
    for (int b = first + share_of(s, p); b < first + kDownBlocks; ++b) {
      const uint8_t* from = values(up_at[static_cast<size_t>(p) * kInnerBlocks + b].load(std::memory_order_acquire));
      for (int g = 0; g < groups(routes); ++g) {
        const size_t bytes = block_bytes(in_group(routes, g));
        std::memcpy(all + side_by_side(g * kRows, kInnerBlocks) + b * bytes, from + side_by_side(g * kRows, 1), bytes);
      }
    }
    return all;
  }

  // Down, for some output tiles of one half: the sums over a batch's parts, [its rows][kChunkColumns].
  uint8_t* down(Room& room, uint32_t turn, const Unit& u) const {
    const Sheet& s = room.sheet;
    const int batch = u.stage / 2, tile = chunk_of(u) * kDownTiles, first_card = half_of(u.range) * cards();
    const int last_part = std::min(s.parts, (batch + 1) * kBatch) - 1, last_card = first_card + cards() - 1;
    const size_t bytes = static_cast<size_t>(s.begin[batch + 1] - s.begin[batch]) * kChunkColumns * sizeof(float);
    uint8_t* to = room.take(bytes);
    std::memset(to, 0, bytes);
    float* sum = reinterpret_cast<float*>(to);
    for (int p = batch * kBatch; p <= last_part; ++p) {
      const Part& part = s.part[p];
      const int share = share_of(s, p), blocks = kDownBlocks - share;
      for (int card = first_card; card <= last_card; ++card) {
        const uint8_t* r = record(s, p, card);
        const uint8_t* x = options.only_read ? nullptr : inner_blocks_of(room, turn, p, card);
        for (int t = tile; t < tile + kDownTiles; ++t) {
          if (options.only_read) {
            only_read(down_codes(r, t) + share * kTileCodes, down_words(r, t), blocks, stretches(kDownBlocks));
            continue;
          }
          Beside then{options.near_bytes, options.passing, nullptr, nullptr};
          if (t + 1 < tile + kDownTiles) then.codes = down_codes(r, t + 1) + share * kTileCodes, then.words = down_words(r, t + 1);
          else if (p == last_part && card == last_card) then = before(s, {u.stage, u.range, u.k + 1});
          else {
            const uint8_t* next = card < last_card ? record(s, p, card + 1) : record(s, p + 1, first_card);
            then.codes = down_codes(next, tile) + share_of(s, card < last_card ? p : p + 1) * kTileCodes, then.words = down_words(next, tile);
          }
          for (int g = 0; g < groups(part.routes); ++g) {
            const int n = in_group(part.routes, g);
            kSums[n](down_codes(r, t), down_words(r, t), share, blocks, x + side_by_side(g * kRows, kInnerBlocks) + (card * kDownBlocks + share) * block_bytes(n), room.out, then);
            for (int j = 0; j < n; ++j) {
              float* y = sum + static_cast<size_t>(s.place[part.first + g * kRows + j]) * kChunkColumns + (t - tile) * kBlock;
              for (int k = 0; k < kBlock; k += 8) _mm256_store_ps(y + k, _mm256_add_ps(_mm256_load_ps(y + k), _mm256_load_ps(room.out + kBlock * j + k)));
            }
          }
        }
      }
    }
    return to;
  }

  // All halves and batches have their sums of these columns: they go to the desk.
  void hand_over(Room& room, int chunk) {
    const Sheet& s = room.sheet;
    const int columns = chunk * kChunkColumns, halves = options.halves, batches = s.batches();
    const auto known = [&](int batch, int half) {
      return reinterpret_cast<const float*>(values(down_at[static_cast<size_t>(batch * halves + half) * kChunks + chunk].load(std::memory_order_acquire)));
    };
    const auto put = [&](int row, const auto& eight) {
      uint16_t* to = s.desk.y + (columns / kQuarter * s.desk.y_rows + row) * kQuarter + columns % kQuarter;
      for (int c = 0; c < kChunkColumns; c += 8) _mm_store_si128(reinterpret_cast<__m128i*>(to + c), _mm256_cvtps_ph(eight(c), _MM_FROUND_TO_NEAREST_INT));
    };
    if (batches == 1 && s.begin[1] == s.rows) {
      const float *one = known(0, 0), *other = halves == 2 ? known(0, 1) : nullptr;
      for (int n = 0; n < s.begin[1]; ++n) {
        const float *a = one + static_cast<size_t>(n) * kChunkColumns, *b = other ? other + static_cast<size_t>(n) * kChunkColumns : nullptr;
        put(s.row_of[n], [&](int c) { return b ? _mm256_add_ps(_mm256_load_ps(a + c), _mm256_load_ps(b + c)) : _mm256_load_ps(a + c); });
      }
      return;
    }
    std::memset(room.sum.at, 0, static_cast<size_t>(s.rows) * kChunkColumns * sizeof(float));
    for (int half = 0; half < halves; ++half)
      for (int batch = 0; batch < batches; ++batch) {
        const float* from = known(batch, half);
        for (int n = s.begin[batch]; n < s.begin[batch + 1]; ++n, from += kChunkColumns) {
          float* y = room.sum.at + static_cast<size_t>(s.row_of[n]) * kChunkColumns;
          for (int c = 0; c < kChunkColumns; c += 8) _mm256_store_ps(y + c, _mm256_add_ps(_mm256_load_ps(y + c), _mm256_load_ps(from + c)));
        }
      }
    for (int row = 0; row < s.rows; ++row) put(row, [&](int c) { return _mm256_load_ps(room.sum.at + static_cast<size_t>(row) * kChunkColumns + c); });
  }

  // Unit u, from the first look at its inputs until all may know what it gave.
  void run(int i, uint32_t turn, const Unit& u) {
    Room& room = *rooms[i];
    const Sheet& s = room.sheet;
    const uint64_t begin = __rdtsc();
    doing[i].since.store(begin, std::memory_order_relaxed), doing[i].unit.store(word(turn, u.code()), std::memory_order_release);
    nap(room);
    const uint8_t* at = u.stage % 2 ? down(room, turn, u) : up(room, turn, u);
    nap(room);
    say_first(known(s, u), started, turn, static_cast<uint32_t>(i) << 24 | static_cast<uint32_t>((at - room.ground.data()) / 64));
    double& pace = room.pace[u.stage % 2];
    const double now = static_cast<double>(__rdtsc() - begin) / weight(s, u);
    pace = pace ? std::min(1.25 * pace, now) : now;
    doing[i].unit.store(word(turn, kNone), std::memory_order_relaxed);
  }
  // Writes the columns to the desk whose sums are all known, if nobody else does; the last one ends the turn.
  bool hand_over_some(int i, uint32_t turn) {
    Room& room = *rooms[i];
    const Sheet& s = room.sheet;
    const int first = kChunks * (i % per_side) / per_side + (half_of(i) ? kChunks / per_side / 2 : 0);
    for (int k = 0; k < kChunks; ++k) {
      const int chunk = (first + k) % kChunks;
      if (turn_of(handed[chunk].load(std::memory_order_relaxed)) == turn || !chunk_known(s, turn, chunk) || !say_first(handed[chunk], started, turn, 0)) continue;
      if (!options.only_read) hand_over(room, chunk);
      if (!count_down(group_left[chunk / kGroup].at, turn, kGroup) && !count_down(all_left.at, turn, kChunks / kGroup)) {
        end(s, turn);
      }
      return true;
    }
    return false;
  }
  void end(const Sheet& s, uint32_t turn) {
    if (s.rung) bells->over(lane), finished.store(turn, std::memory_order_release), leave();  // the next bells ring when they see the number
    if (s.desk.number_at) __atomic_store_n(s.desk.number_at, s.desk.number, __ATOMIC_RELEASE);
    if (!s.rung) finished.store(turn, std::memory_order_release);  // the caller waits for this
  }
  bool chunk_known(const Sheet& s, uint32_t turn, int chunk) const {
    for (int n = 0; n < options.halves * s.batches(); ++n)
      if (turn_of(down_at[static_cast<size_t>(n) * kChunks + chunk].load(std::memory_order_acquire)) != turn) return false;
    return true;
  }
  // About what a unit costs, in rows: one more for reading it.
  double weight(const Sheet& s, const Unit& u) const {
    if (u.stage % 2 == 0) return 1.0 + s.part[inner_unit(s, u).part].routes;
    const int from = u.stage / 2 * kBatch, to = std::min(s.parts, from + kBatch);
    return to - from + (s.part[to - 1].first + s.part[to - 1].routes - s.part[from].first);
  }

  // ---- a turn
  bool copy_sheet(Room& room, uint32_t turn) const {
    if (sheet_of.load(std::memory_order_acquire) != 2 * turn) return false;
    room.sheet.copy(sheet);
    nap(room);
    std::atomic_thread_fence(std::memory_order_acquire);
    return sheet_of.load(std::memory_order_relaxed) == 2 * turn;
  }
  enum class Took { unit, nothing, later };
  // One unit of a range: its own thread takes the first, another one the last.
  Took take(Room& room, uint32_t turn, Unit& u, bool own) {
    Word& w = range[u.stage * threads + u.range].at;
    uint32_t& through = room.through[u.stage * threads + u.range];
    if (through == turn) return Took::nothing;
    uint64_t was = w.load(std::memory_order_acquire);
    for (;;) {
      if (turn_of(was) != turn && started.load(std::memory_order_acquire) != turn) return Took::later;
      const uint32_t left = turn_of(was) == turn ? value_of(was) : static_cast<uint32_t>(units(room.sheet, u.stage, u.range));  // first << 16 | end
      const uint32_t first = left >> 16, end = left & 0xFFFF;
      if (first >= end) return through = turn, Took::nothing;
      if (w.compare_exchange_weak(was, word(turn, own ? (first + 1) << 16 | end : first << 16 | (end - 1)), std::memory_order_acq_rel, std::memory_order_acquire))
        return u.k = static_cast<int>(own ? first : end - 1), Took::unit;
    }
  }
  Took take_any(int i, uint32_t turn, int stage, Unit& u) {
    Room& room = *rooms[i];
    const int half = half_of(i), place = place_of(i);
    for (int h = 0; h < options.halves; ++h)
      for (int k = 0; k < per_side; ++k) {
        u = {stage, (half + h) % options.halves * per_side + (place + k) % per_side, 0};
        if (const Took took = take(room, turn, u, u.range == i); took != Took::nothing) return took;
      }
    return Took::nothing;
  }
  // Whether all inner values of a batch are known. A thread looks at each word once a turn.
  bool up_done(Room& room, uint32_t turn, int batch) const {
    const Sheet& s = room.sheet;
    uint64_t& known = room.up_known[batch];
    uint32_t n = turn_of(known) == turn ? value_of(known) : 0;
    const uint32_t all = static_cast<uint32_t>(std::min(s.parts - batch * kBatch, kBatch)) * kInnerBlocks;
    const Word* const words = &up_at[static_cast<size_t>(batch) * kBatch * kInnerBlocks];
    while (n < all && (static_cast<int>(n) % kDownBlocks < share_of(s, batch * kBatch + static_cast<int>(n) / kInnerBlocks) || turn_of(words[n].load(std::memory_order_acquire)) == turn)) ++n;
    known = word(turn, n);
    return n == all;
  }
  // A unit whose thread should have been through long ago, if nobody has taken it up.
  bool find_late(int i, uint32_t turn, Unit& u) {
    const Room& room = *rooms[i];
    const uint64_t now = __rdtsc();
    for (int t = 0; t < all_threads; ++t) {
      if (t == i) continue;
      const uint64_t at = doing[t].unit.load(std::memory_order_acquire);
      if (turn_of(at) != turn || value_of(at) == kNone) continue;
      const uint64_t since = doing[t].since.load(std::memory_order_relaxed);
      u = Unit::of(value_of(at));
      const double pace = room.pace[u.stage % 2];
      if (static_cast<int64_t>(now - since) < (pace ? 3 * pace * weight(room.sheet, u) : kLongAgo)) continue;
      uint64_t helped = doing[t].helped.load(std::memory_order_relaxed);
      if (helped == at || turn_of(known(room.sheet, u).load(std::memory_order_relaxed)) == turn) continue;
      if (doing[t].helped.compare_exchange_strong(helped, at, std::memory_order_relaxed)) return twice.fetch_add(1, std::memory_order_relaxed), true;
    }
    return false;
  }
  static constexpr double kLongAgo = 400e3;  // ticks, some 100 us: before a thread knows its own pace

  void work(int i, uint32_t turn) {
    Room& room = *rooms[i];
    if (!copy_sheet(room, turn)) return;
    const Sheet& s = room.sheet;
    const int stages_now = 2 * s.batches();
    room.used = 0;
    // A thread that has nothing of its own stage left goes on with the next batch's up stage.
    for (int low = 0; finished.load(std::memory_order_acquire) != turn && started.load(std::memory_order_relaxed) == turn;) {
      Took took = Took::nothing;
      Unit u{};
      int waits = -1;  // the first down stage whose inner values are not all there
      for (int stage = low; took == Took::nothing && stage < std::min(stages_now, low + 3); ++stage) {
        if (stage % 2 && !up_done(room, turn, stage / 2)) {
          if (waits < 0) waits = stage;
          continue;
        }
        took = take_any(i, turn, stage, u);
        if (took == Took::nothing && stage == low) ++low;
      }
      if (took == Took::later) return;
      if (took == Took::nothing && low == stages_now) {
        if (i >= threads) return;
        if (hand_over_some(i, turn)) continue;
      }
      if (took == Took::unit || find_late(i, turn, u)) {
        run(i, turn, u);
        continue;
      }
      if (waits >= 0 && options.wait_lines) {  // its own part of what comes next, from the RAM into its caches
        if (std::exchange(room.reading_of, word(turn, waits)) != word(turn, waits)) {
          room.reading.clear();
          for (int p = waits / 2 * kBatch; p < std::min(s.parts, (waits / 2 + 1) * kBatch); ++p) list_down(i, s.layer, s.part[p].expert, share_of(s, p), room.reading);
        }
        if (room.reading.read(options.wait_lines)) continue;
      }
      for (int k = 0; k < 4; ++k) _mm_pause();
    }
  }

  void set_guess(const Guess& guess) {
    const uint32_t number = guesses.load(std::memory_order_relaxed) + 1;
    guess_ring[number % 8] = guess;
    guesses.store(number, std::memory_order_release);
  }

  void write_sheet(const Plan& plan, const Desk& desk, bool rung) {
    sheet.desk = desk, sheet.layer = plan.layer, sheet.rows = plan.rows, sheet.rung = rung;
    sheet.parts = static_cast<int>(plan.parts.size()), sheet.routes = static_cast<int>(plan.row.size());
    std::copy(plan.parts.begin(), plan.parts.end(), sheet.part.begin()), std::copy(plan.row.begin(), plan.row.end(), sheet.row.begin());
    std::copy(plan.weight.begin(), plan.weight.end(), sheet.weight.begin());
    for (int n = 0; n < sheet.routes; ++n) sheet.from[n] = desk.at ? desk.at[plan.row[n]] : plan.row[n];
    int rows = 0;
    for (int batch = 0; batch < sheet.batches(); ++batch) {
      sheet.begin[batch] = rows;
      const Part& last = sheet.part[std::min(sheet.parts, (batch + 1) * kBatch) - 1];
      for (int n = sheet.part[batch * kBatch].first; n < last.first + last.routes; ++n) {
        int& place = place_of_row[sheet.row[n]];
        if (place < 0) place = rows - sheet.begin[batch], sheet.row_of[rows++] = sheet.row[n];
        sheet.place[n] = place;
      }
      for (int n = sheet.begin[batch]; n < rows; ++n) place_of_row[sheet.row_of[n]] = -1;
    }
    sheet.begin[sheet.batches()] = rows;
  }
  // Nothing is read ahead behind a turn until somebody guesses again.
  uint32_t begin(const Plan& plan, const Desk& desk, bool rung) {
    set_guess(Guess{});
    const uint32_t turn = started.load(std::memory_order_relaxed) + 1;
    sheet_of.store(2 * turn - 1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);
    write_sheet(plan, desk, rung);
    sheet_of.store(2 * turn, std::memory_order_release);
    if (plan.parts.empty()) {  // the cards compute all of it
      for (int card = 0; card < kCards; ++card) std::memset(desk.y + card * desk.y_rows * kQuarter, 0, static_cast<size_t>(plan.rows) * kQuarter * sizeof *desk.y);
      finished.store(turn, std::memory_order_release), start(turn);
      if (rung) bells->over(lane), leave();
      if (desk.number_at) __atomic_store_n(desk.number_at, desk.number, __ATOMIC_RELEASE);
      return turn;
    }
    start(turn);
    if (all_threads > threads && plan.rows > kRows) lists.store(turn, std::memory_order_release), lists.notify_all();
    return turn;
  }
  void run(const Plan& plan, const Desk& desk) {
    caller_seen = begin(plan, desk, false);
    work(0, caller_seen);
    while (finished.load(std::memory_order_acquire) != caller_seen) _mm_pause();
  }
};

Lane::Lane(const uint8_t* store, const Factors& factors, const LaneOptions& options, Bells* bells) : impl_(std::make_unique<Impl>(store, factors, options, *this, bells)) { impl_->leave(); }
Lane::~Lane() = default;

void Lane::compute(const Ask& ask, const Guess& had, Answer& answer, uint32_t turn) {
  Impl& m = *impl_;
  plan_of(ask, had, plan_);
  m.run(plan_, {ask.x[0][0], kRows, nullptr, answer.y[0][0], kRows, &answer.turn, turn});
}
void Lane::begin(const Ask& ask, const Guess& had, Answer& answer, uint32_t turn) {
  plan_of(ask, had, plan_);
  impl_->begin(plan_, {ask.x[0][0], kRows, nullptr, answer.y[0][0], kRows, &answer.turn, turn}, true);
}
bool Lane::step() { return impl_->step(); }
bool Lane::enter() { return impl_->enter(); }
void Lane::leave() { impl_->leave(); }
void Lane::compute(const Plan& plan, const Desk& desk) {
  Impl& m = *impl_;
  size_t next = 0;
  for (const Part& part : plan.parts) {
    if (part.expert < 0 || part.expert >= kExperts || part.routes < 1 || part.routes > kPartRoutes || static_cast<size_t>(part.first) != next || part.share < 0 || part.share >= kParts) cannot_be("a part");
    next += part.routes;
  }
  if (plan.layer < 0 || plan.layer >= kLayers || plan.rows < 1 || plan.rows > m.options.most_rows || plan.parts.empty() || plan.parts.size() > m.most_parts) cannot_be("layer, rows or parts");
  if (next > static_cast<size_t>(m.options.most_routes) || plan.row.size() != next || plan.weight.size() != next) cannot_be("routes");
  for (const int row : plan.row)
    if (row < 0 || row >= plan.rows) cannot_be("a route's row");
  m.run(plan, desk);
}
void Lane::guess(const Guess& guess) { impl_->set_guess(guess); }
bool Lane::read_ahead() { return impl_->read_ahead(0); }
void Lane::rest() { impl_->resting.store(true, std::memory_order_relaxed); }
uint64_t Lane::twice() const { return impl_->twice.load(std::memory_order_relaxed); }

LaneOptions lane_options(const std::string& words) {
  LaneOptions o;
  size_t at = words.find('/');
  const auto processors = [](const std::string& list) {
    std::vector<int> all;
    for (const char* p = list.c_str(); *p;) {
      char* end;
      all.push_back(static_cast<int>(std::strtol(p, &end, 10)));
      if (end == p || (*end && *end != ',')) throw std::runtime_error("the lane's processors: numbers with commas, not " + list);
      p = *end ? end + 1 : end;
    }
    return all;
  };
  o.cpus = processors(words.substr(0, at));
  while (at != std::string::npos) {
    const size_t next = words.find('/', at + 1), equal = words.find('=', at);
    const std::string word = words.substr(at + 1, next == std::string::npos ? next : next - at - 1), key = word.substr(0, word.find('='));
    if (equal == std::string::npos || equal > next) throw std::runtime_error("the lane's options: KEY=NUMBER, not " + word);
    at = next;
    size_t used = 0;
    const std::string number = word.substr(key.size() + 1);
    if (key == "also") {
      o.also = processors(number);
      continue;
    }
    const int n = std::stoi(number, &used);
    if (used != number.size() || n < 0) throw std::runtime_error("the lane's options: KEY=NUMBER, not " + word);
    if (key == "halves") o.halves = n;
    else if (key == "rest") o.rest_after = n;
    else if (key == "turns") o.turns = n;
    else if (key == "near") o.near_bytes = n;
    else if (key == "wait") o.wait_lines = n;
    else if (key == "passing") o.passing = n;
    else if (key == "asleep") o.asleep = n;
    else if (key == "read") o.only_read = n;
    else throw std::runtime_error("the lane has no option " + key);
  }
  return o;
}

namespace {
using Clock = std::chrono::steady_clock;
// What the cards took of a turn.
struct Divided {
  int kind, experts, blocks;  // how many experts were divided; the cards' blocks of all of them
  long program;               // ns from the bells to the answer
};
Divided divided_of(const Ask& ask) {
  Divided d{static_cast<int>(ask.kind), static_cast<int>(ask.divided), 0, 0};
  if (ask.kind > kKinds || ask.divided > kRoutes || (ask.kind < kKinds && !ask.divided)) cannot_be("the kind of a turn");
  uint64_t seen[(kExperts + 63) / 64] = {};
  for (uint64_t left = ask.routes; left; left &= left - 1) {
    const int route = std::countr_zero(left), expert = ask.expert[route];
    if (route >= kRoutes || expert >= kExperts || ask.blocks[route] > kParts) cannot_be("an ask's route");
    if (std::exchange(seen[expert / 64], seen[expert / 64] | uint64_t(1) << expert % 64) >> expert % 64 & 1) continue;
    d.blocks += ask.blocks[route];
  }
  return d;
}
// How long the slowest card took for its own part of the turn that is over, ns: every card has said it before it waited, and that was before this bell.
long own_of(const Box& box, uint32_t turn) {
  long most = 0;
  for (const Own& own : box.own[turn & 1]) {
    if (own.turn != turn) cannot_be("a card has not said how long its own part took");
    most = std::max<long>(most, own.nanoseconds);
  }
  return most;
}
// The guesses as card 0 writes them. Layers follow each other, and the guess for the next one may come before this one's bells: so two are kept.
class Guesses {
 public:
  explicit Guesses(const Ahead& ahead) : ahead_(ahead) {}
  bool new_one() const { return __atomic_load_n(&ahead_.number, __ATOMIC_RELAXED) != number_.load(std::memory_order_relaxed); }  // any thread at any time
  // Whether another one has come. While the next one is being written this one is none: `number` was not the same before and behind.
  bool look() {
    const uint32_t number = __atomic_load_n(&ahead_.number, __ATOMIC_ACQUIRE);
    if (number == number_.load(std::memory_order_relaxed)) return false;
    Ahead said;
    std::memcpy(&said, &ahead_, sizeof said);
    std::atomic_thread_fence(std::memory_order_acquire);
    if (__atomic_load_n(&ahead_.number, __ATOMIC_RELAXED) != number) return false;
    Guess guess{said.layer, said.experts, {}};
    if (guess.layer >= kLayers || guess.experts > kGuesses) cannot_be("the guess's layer or number");
    for (int g = 0; g < guess.experts; ++g)
      if ((guess.expert[g] = said.expert[g]) >= kExperts) cannot_be("a guessed expert");
    before_ = std::exchange(last_, guess), number_.store(number, std::memory_order_relaxed);
    return true;
  }
  const Guess& last() const { return last_; }
  const Guess& of(int layer) const { return last_.layer == layer ? last_ : before_; }  // it may be for another layer: whoever takes it looks

 private:
  const Ahead& ahead_;
  Guess last_, before_;
  std::atomic<uint32_t> number_{0};
};
void learn(Learned& learned, const Divided& turn, long cards, Counts::Divided& counts) {
  if (turn.kind < kKinds) learned.turn(turn.kind, turn.experts, turn.blocks, turn.program * 1e-3, cards * 1e-3);
  more(counts.turns, 1), more(counts.blocks, turn.blocks), more(counts.cards, cards), more(counts.program, turn.program), more(counts.program_first, turn.program < cards);
  now_is(counts.waited, counts.waited + std::max(0L, turn.program - cards));
  const Table table = learned.table();
  for (int k = 0; k < kKinds; ++k) std::atomic_ref(counts.quarters[k]).store(table.quarters[k], std::memory_order_relaxed);
}
}  // namespace

namespace {
// The rounds' turns, as the four cards ask them. What stands here belongs to whoever answers or ends one (Bells); call() reads atomics.
class Rounds final : public Bells {
 public:
  explicit Rounds(const Duty& duty) : box_(duty.box), counts_(duty.dir), guesses_(duty.box.ahead) {}
  bool call() const override { return rung() || guesses_.new_one(); }
  bool answer(Lane& lane) override {
    if (!rung()) {
      if (guesses_.look()) lane.guess(guesses_.last());
      return false;
    }
    begun_ = Clock::now();
    const uint32_t turn = turn_.load(std::memory_order_relaxed);
    asked_ = asked_of(box_.ask), layer_ = static_cast<int>(box_.ask.layer);
    try {
      if (turn > 1) learn(learned_, now_, own_of(box_, turn - 1), counts_->divided);
      now_ = divided_of(box_.ask);
      box_.answer.table = learned_.table();  // every card has read the last one: its bell came after that
      guesses_.look();
      lane.begin(box_.ask, guesses_.of(layer_), box_.answer, turn);
    } catch (const std::exception&) {
      box_.head.fault_turn = turn, box_.head.fault_layer = box_.ask.layer;
      throw;
    }
    return true;
  }
  void over(Lane& lane) override {
    const Clock::duration took = Clock::now() - begun_;
    add(counts_->rounds, asked_.experts, asked_.routes, took);
    now_.program = std::chrono::nanoseconds(took).count();
    turn_.fetch_add(1, std::memory_order_relaxed);
    if (guesses_.look() || guesses_.last().layer > layer_) lane.guess(guesses_.last());
  }

 private:
  bool rung() const {
    const uint32_t turn = turn_.load(std::memory_order_relaxed);
    for (const Bell& bell : box_.bell)
      if (__atomic_load_n(&bell.turn, __ATOMIC_ACQUIRE) != turn) return false;
    return true;
  }
  Box& box_;
  const Counting counts_;
  alignas(64) std::atomic<uint32_t> turn_{1};  // the one that comes next, or that runs
  Guesses guesses_;
  Learned learned_;
  Divided now_{};  // what the cards took of the turn that runs, or of the last one
  Asked asked_{};
  int layer_ = 0;
  Clock::time_point begun_;
};
}  // namespace

void run_lane(const Duty& duty) {
  LaneOptions options = lane_options(duty.words);
  std::unique_ptr<Asker> prompts;
#if __has_include("turn.h")
  if (options.turns) prompts = turn_desk(duty, options);  // it makes its box and says how many rows and routes it can ask
#else
  if (options.turns) throw std::runtime_error("this program was built without turn.cpp");
#endif
  Rounds rounds(duty);
  Lane lane(duty.store, duty.factors, options, &rounds);
  duty.box.head.most_share = kDownBlocks;
  duty.waiting.count_down();
  Clock::time_point since = Clock::now();
  bool resting = false;
  for (uint32_t looks = 1;; ++looks) {
    bool served = lane.step();
    if (!served && prompts && prompts->asks() && lane.enter()) served = prompts->serve(lane), lane.leave();
    if (served) {
      since = Clock::now(), resting = false;
      continue;
    }
    if (looks % 64 == 0 && duty.stop.stop_requested() && lane.enter()) return;
    if (resting) {
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    } else if (looks % 4096 == 0 && std::chrono::duration<double>(Clock::now() - since).count() > options.rest_after) {
      lane.rest();
      resting = true;
    } else if (!lane.read_ahead()) {
      _mm_pause();
    }
  }
}

}  // namespace v41ram
