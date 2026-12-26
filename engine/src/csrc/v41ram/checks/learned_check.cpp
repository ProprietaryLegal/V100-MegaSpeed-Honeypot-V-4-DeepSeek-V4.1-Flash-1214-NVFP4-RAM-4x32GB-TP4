// SPDX-License-Identifier: Apache-2.0
// The division of the missing experts (share.h) and how the program learns it (learned.h), on a played machine. No card, no store.
//   learned_check      exit 0: PASS
// The machine: how long the cards and the program take for a turn, by what was measured (a layer with K = 0, 4 and 5 blocks
// of 1, 2, 3 and 6 experts; 285 us an expert of one row, a further row 0.8 of it), with noise and with turns that something else holds up.
// Truth for a kind of turn: the cheapest of all 73 entries, by trying each of them on the same machine.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#ifndef LEARNED_H
#define LEARNED_H "learned.h"
#endif
#include LEARNED_H

using namespace v41ram;

static void must(bool right, const std::string& what) {
  if (!right) std::printf("FAIL %s\n", what.c_str()), std::exit(1);
}

struct Machine {
  double program = 1, line = 1;  // how much slower than measured: the program; the lines to the host
  double held_up = 0.05;         // of the turns, one side comes 200 us later
};
struct Took {
  double program, cards;
  double turn() const { return std::max(program, cards); }
};
// rows: of every missing expert.
static Took play(const Machine& m, const std::vector<int>& rows, int all, std::mt19937& dice) {
  std::vector<int> order = rows;
  std::sort(order.rbegin(), order.rend());
  double program = 15, blocks = 0;
  for (size_t i = 0; i < order.size(); ++i) {
    const int own = blocks_of(all, static_cast<int>(i));
    blocks += own, program += m.program * 285.0 / 18 * (kParts - own) * (1 + 0.8 * (order[i] - 1));
  }
  std::normal_distribution<double> noise(1, 0.06);
  std::uniform_real_distribution<double> chance(0, 1);
  Took t{program * noise(dice), std::max(170.0, 80 + m.line * 38 * blocks) * noise(dice)};
  if (chance(dice) < m.held_up) (dice() % 2 ? t.program : t.cards) += 200;
  return t;
}
static double cost_of(const Machine& m, const std::vector<int>& rows, int quarters) {
  std::mt19937 dice(5);
  double sum = 0;
  constexpr int kTurns = 3000;
  for (int i = 0; i < kTurns; ++i) sum += play(m, rows, blocks_of_all(quarters, static_cast<int>(rows.size())), dice).turn();
  return sum / kTurns;
}

int main() {
  // Every block goes to one expert, whole ones first, none twice; the numbers of share.h are the record's.
  for (int experts = 1; experts <= 36; ++experts)
    for (int quarters = 0; quarters <= 4 * kParts; ++quarters) {
      const int all = blocks_of_all(quarters, experts);
      int given = 0, open = 0;
      for (int before = 0, last = kParts; before < experts; ++before) {
        const int own = blocks_of(all, before);
        must(own >= 0 && own <= last, "an expert has 0 to 18 blocks and no more than the one before it");
        given += own, open += own > 0 && own < kParts, last = own;
      }
      must(given == all && open <= 1, "the blocks are all given, at most one expert is divided within");
      must(4 * all <= quarters * experts + 1 && 4 * all > quarters * experts - 4, "a block that is not whole is left to the program, from three quarters on it is the cards'");
    }
  bool seen[kKinds] = {};
  for (int experts = 1; experts <= 36; ++experts)
    for (const int routes : {experts, experts + 1}) {
      const int kind = kind_of(experts, routes);
      must(kind >= 0 && kind < kKinds && (kind >= kSizes) == (routes > experts), "a turn's kind");
      seen[kind] = true;
    }
  must(std::all_of(seen, seen + kKinds, [](bool s) { return s; }), "every kind comes");

  const std::vector<std::vector<int>> turns = {{1}, {1, 1}, {1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}, {2}, {3, 1}, {2, 1, 1}, {4, 2, 2, 1}, {3, 1, 1, 1, 1, 1}};
  const std::pair<const char*, Machine> machines[] = {{"as measured", {}}, {"a program twice as fast", {0.5, 1, 0.05}}, {"lines half as fast", {1, 2, 0.05}}, {"a program half as fast", {2, 1, 0.05}}};
  double worst = 0;
  for (const auto& [name, m] : machines)
    for (const int start : {0, 18, 72}) {
      Table from{};
      std::fill(from.quarters, from.quarters + kKinds, static_cast<uint8_t>(start));
      Learned learned(from);
      std::mt19937 dice(11);
      std::vector<double> cost(turns.size());
      constexpr int kSettle = 300, kThen = 1500;  // turns of each kind; a round has some twenty
      for (int i = 0; i < kSettle + kThen; ++i)
        for (size_t k = 0; k < turns.size(); ++k) {
          int routes = 0;
          for (const int r : turns[k]) routes += r;
          const int experts = static_cast<int>(turns[k].size()), kind = kind_of(experts, routes), blocks = blocks_of_all(learned.table().quarters[kind], experts);
          const Took t = play(m, turns[k], blocks, dice);
          learned.turn(kind, experts, blocks, t.program, t.cards);
          if (i >= kSettle) cost[k] += t.turn() / kThen;
        }
      for (size_t k = 0; k < turns.size(); ++k) {
        double best = 1e9;
        int at = 0;
        for (int q = 0; q <= 4 * kParts; ++q)
          if (const double c = cost_of(m, turns[k], q); c < best) best = c, at = q;
        int routes = 0;
        for (const int r : turns[k]) routes += r;
        const int found = learned.table().quarters[kind_of(static_cast<int>(turns[k].size()), routes)];
        worst = std::max(worst, cost[k] / best);
        if (start == 18) std::printf("%-24s %zu experts, %d routes: %4.0f us, the best entry %4.0f; entry %d, the best %d; none shared %4.0f\n", name, turns[k].size(), routes, cost[k], best, found, at, cost_of(m, turns[k], 0));
        must(cost[k] < 1.05 * best, std::string(name) + ", from " + std::to_string(start) + ": the learned division costs " + std::to_string(cost[k]) + " us, the best " + std::to_string(best));
      }
    }
  // One turn that something held up moves an entry by no more than half a quarter.
  Learned learned;
  learned.turn(0, 1, 4, 100000, 200);
  must(learned.table().quarters[0] <= 19, "a turn held up moves the table by a step at most");
  for (int i = 0; i < 1000; ++i) learned.turn(3, 4, 72, 1e6, 1), learned.turn(4, 5, 0, 1, 1e6);
  must(learned.table().quarters[3] == 4 * kParts && learned.table().quarters[4] == 0, "no entry leaves 0 to 72");
  std::printf("PASS: within %.1f %% of the best entry at worst\n", 100 * (worst - 1));
}
