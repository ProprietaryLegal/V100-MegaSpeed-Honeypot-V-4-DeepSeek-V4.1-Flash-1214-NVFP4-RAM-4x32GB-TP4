// SPDX-License-Identifier: Apache-2.0
// The processor computes the experts the cards do not hold. See mailbox.h for the words between them.
//
// One expert, for a row x of 5,120 values: gate and up (each 2,304 columns), inner = silu(min(gate, 10)) * clamp(up, +-10),
// down (5,120 columns). Its weights are 4-bit codes with a power of two for 32 inputs (scale_word.h), read here in the card's own order.
// The rows become 16-bit integers with one power of two for 32 values, so that a multiply-add takes 16 weights at once;
// sums over 32 inputs are exact integers, everything above that is FP32.
#pragma once
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "mailbox.h"
#include "part.h"

namespace v41ram {

struct LaneOptions {
  std::vector<int> cpus;  // one thread on each; the first is the caller's. Threads that share a cache stand side by side.
  int halves = 2;         // 2: the records of cards 0 and 1 lie in the RAM of one half of the processor, 2 and 3 in the other's; the first
                          // half of the threads, on the first half of the processor, computes 0 and 1, the other 2 and 3, and the sums meet at the end
  std::vector<int> also;  // further threads for turns of more rows than a round has. They sleep between them and run only where nobody else wants to
  double rest_after = 5.0;  // seconds without a turn: then the threads sleep and the caller looks at the bells every 0.1 ms
  int turns = 0;            // 1: a prompt's experts with few rows too (turn.h)
  int most_rows = kRows, most_routes = kRoutes;  // of one turn
  // How the RAM is asked before the arithmetic needs it.
  int near_bytes = 1024;    // software prefetch at this distance; 0: only the processor's own (a fifth to a third slower)
  bool passing = false;     // what is prefetched so leaves the caches when it was used, and the L3 keeps what was read ahead
  int wait_lines = 16;      // a thread that waits for the others' gate and up reads so many lines at a time of its own part of down; 0: it only waits
  int asleep = 0;           // for tests: in one of so many units a thread sleeps 3 ms, as if Linux had put it off its core
  bool only_read = false;   // for measuring: the same bytes by the same threads, no arithmetic, no answer
};
LaneOptions lane_options(const std::string& words);  // CPUS[/KEY=NUMBER...][/also=CPUS], as behind v41ram's --lane: 0,1,3,4,6,7,9,10/rest=5

// One expert that a turn asks: `routes` of the plan's routes from `first` on. One pass over its weights serves them all.
constexpr int kPartRoutes = 60;
struct Part {
  int expert, first, routes;
  int share = 0;  // the cards compute so many of the kParts inner blocks of its record themselves, the first ones (Ask::blocks); fewer than all
};

// A turn, checked: every index in it is inside its table.
struct Plan {
  int layer = 0, rows = 0;
  int guessed = 0;  // so many parts at the front were guessed before they were asked
  std::vector<Part> parts;
  std::vector<int> row;       // of every route, the parts' side by side
  std::vector<float> weight;
};

// Experts that a coming turn will probably ask, the surest first.
struct Guess {
  int layer = 0, experts = 0;
  int expert[kGuesses] = {};
};
void plan_of(const Ask& ask, const Guess& guess, Plan& plan);  // guess: what was read ahead for this layer, if it was. Throws std::runtime_error
                                                               // where the cards wrote something that cannot be. An expert that the cards compute whole has
                                                               // no part in the plan, so it may have none at all: then the sums are 0

// Where a turn's rows lie and its sums go: FP16, the columns c * 1280 to c * 1280 + 1279 in card c's part.
struct Desk {
  const uint16_t* x;    // [kCards][x_rows][kQuarter]
  size_t x_rows;
  const int* at;        // the plan's row r is row at[r] of x; null: row r
  uint16_t* y;          // [kCards][y_rows][kQuarter], the plan's row r at r, 16-byte aligned as x
  size_t y_rows;
  uint32_t* number_at;  // gets `number` when every sum lies in y; null: the caller says so himself
  uint32_t number;
};

class Lane;
// Who asks at any moment and waits. All the lane's threads look out for him, for any one of them may lose its core for some ms: the first that sees him
// begins the turn, and the last one to have done something for it ends it.
class Bells {
 public:
  virtual ~Bells() = default;
  virtual bool call() const = 0;       // whether there is something to answer; any thread at any time
  virtual bool answer(Lane& lane) = 0;  // one thread at a time, and none while a turn runs. It looks itself what there is. true: it has begun a turn (Lane::begin)
  virtual void over(Lane& lane) = 0;    // the turn's sums are there; its number comes behind this
};

class Lane {
 public:
  Lane(const uint8_t* store, const Factors& factors, const LaneOptions& options, Bells* bells = nullptr);
  ~Lane();
  Lane(const Lane&) = delete;
  Lane& operator=(const Lane&) = delete;

  // The sums of the asked routes, in FP16, then `turn` into answer.turn. The caller is the first thread and waits for the others.
  // had: the guess for this layer; experts that it names come first, for they lie in the caches.
  void compute(const Ask& ask, const Guess& had, Answer& answer, uint32_t turn);
  // The same for Bells::answer, which does not wait: the threads go to work.
  void begin(const Ask& ask, const Guess& had, Answer& answer, uint32_t turn);
  // For a caller with Bells, between his own turns: his part of one that has begun, or the bells' answer. false: there was nothing. Throws what answer() threw.
  bool step();
  // Before a caller with Bells computes, guesses or lets the threads rest: false if a turn runs. Until leave() nobody answers the bells.
  bool enter();
  void leave();
  // Any turn, up to the options' most_rows and most_routes: a part's routes are taken in one pass over its weights.
  void compute(const Plan& plan, const Desk& desk);
  // What the threads read into their caches until the next turn, each what it would compute of it, in place of what they were at. Three experts fill them.
  void guess(const Guess& guess);
  // The caller's share of that reading, about half a microsecond of it; false when there is nothing (more) to read.
  bool read_ahead();
  // The threads wait for the next turn asleep, not spinning; the turn after that wakes them.
  void rest();
  // Units of work that were done a second time because their thread was away for long.
  uint64_t twice() const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
  Plan plan_;
};

// Another place where turns come from. run_lane's own thread asks it while the cards' bells are silent.
class Asker {
 public:
  virtual ~Asker() = default;
  virtual bool asks() const = 0;       // whether there is a turn to serve
  virtual bool serve(Lane& lane) = 0;  // true: it had a turn, and that is answered
};

}  // namespace v41ram
