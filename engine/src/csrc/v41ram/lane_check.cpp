// SPDX-License-Identifier: Apache-2.0
// The lane against FP64 arithmetic on official weights and captured rows, and its time from RAM.
//   lane_check MINI right SETTING       every case of MINI (mini_store.py, mini_pack.py): the largest and mean relative error of a row, beside
//                                       the error the card's own roundings make; exit 1 over the line (1e-3, or over the card's).
//                                       With wide=1 also all rows of a layer in one turn, four times over, as a prompt's rows come
//   lane_check MINI many SETTING TURNS  so many turns in quick succession, any choice of the cases' rows and routes, every row against FP64
//   lane_check MINI time CPUS FOLDER    a layer of 384 experts in a file under FOLDER (tmpfs): time of a turn by experts and rows
//   lane_check MINI tune FOLDER ROUNDS SETTING...   several settings in turns, one row: so what else the machine does hits all alike
//   lane_check MINI turn FOLDER ROUNDS SETTING...   the same for a layer of a follow-up of 900 rows: the 104 missing experts with the fewest rows
//     SETTING: as behind v41ram's --lane (lane_options): CPUS[/KEY=NUMBER...], CPUS 0,1,2,... one thread each, the first is the caller's.
//     Here also warm=1: every expert a second time, so that it lies in the L3; own=1: every card's records in their half's RAM, as halves=2 always has; share=K: the cards compute K of 18 inner blocks of every expert (Ask::blocks),
//     and `right` adds their part itself, in FP64, for every fifth case; share=mixed: another K for every expert
#include <immintrin.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "lane.h"
#include "lane_mini.h"

using namespace v41ram;

namespace {

constexpr int kWideRows = 1024;

struct Case {
  int32_t layer, rows;
  uint64_t routes;
  uint16_t expert[kRoutes];
  float weight[kRoutes];
};

void put_rows(Ask& ask, const uint16_t* x, int rows) {
  for (int c = 0; c < kCards; ++c)
    for (int r = 0; r < rows; ++r) std::memcpy(ask.x[c][r], x + r * kHidden + c * kQuarter, sizeof ask.x[c][r]);
}

// `y`: of so many rows a card.
double distance(const uint16_t* of_card_0, int rows, int row, const double* want, double whole = 0) {  // whole: the square of what the error is a part of; 0: of `want`
  double off = 0, all = 0;
  for (int k = 0; k < kHidden; ++k) {
    const double y = _cvtsh_ss(of_card_0[(size_t(k / kQuarter) * rows + row) * kQuarter + k % kQuarter]);
    off += (y - want[k]) * (y - want[k]), all += want[k] * want[k];
  }
  return std::sqrt(off / (whole ? whole : all));  // no number where y is none: the comparisons below are written so that this fails
}

struct Setting {
  LaneOptions options;
  bool warm = false, wide = false, own = false;
  int share = 0;  // -1: mixed
  int of(int expert) const {
    constexpr int kMixed[7] = {0, 5, 18, 1, 11, 17, 3};
    return share < 0 ? kMixed[expert % 7] : share;
  }
};
Setting setting_of(std::string text) {
  Setting s;
  const auto taken = [&](const std::string& word) {
    const size_t at = text.find(word);
    if (at != std::string::npos) text.erase(at, word.size());
    return at != std::string::npos;
  };
  s.warm = taken("/warm=1"), s.wide = taken("/wide=1"), s.own = taken("/own=1");
  for (int k = kInter / 32; k > 0; --k)
    if (taken("/share=" + std::to_string(k))) s.share = k;
  if (taken("/share=mixed")) s.share = -1;
  s.options = lane_options(text);
  s.own |= s.options.halves == 2;
  if (s.wide) s.options.most_rows = kWideRows, s.options.most_routes = kWideRows;
  return s;
}

// A turn of many rows: some rows of a step of kWideRows, routes in groups by expert, no more than kPartRoutes in a part.
struct Wide {
  uint16_t* const x = pages<uint16_t>(size_t(kCards) * kWideRows * kQuarter);
  uint16_t* const y = pages<uint16_t>(size_t(kCards) * kWideRows * kQuarter);
  std::vector<int> at;
  Plan plan;
  struct Route {
    int row, expert;
    float weight;
  };
  void put_row(int row, const char* from) {
    for (int c = 0; c < kCards; ++c) std::memcpy(x + (size_t(c) * kWideRows + row) * kQuarter, from + c * kQuarter * 2, kQuarter * 2);
  }
  void ask(int layer, int rows, std::vector<Route> routes) {
    std::stable_sort(routes.begin(), routes.end(), [](const Route& a, const Route& b) { return a.expert < b.expert; });
    plan.layer = layer, plan.rows = rows, plan.guessed = 0, plan.parts.clear(), plan.row.clear(), plan.weight.clear();
    for (const Route& r : routes) {
      if (plan.parts.empty() || plan.parts.back().expert != r.expert || plan.parts.back().routes == kPartRoutes) plan.parts.push_back({r.expert, static_cast<int>(plan.row.size()), 0});
      ++plan.parts.back().routes, plan.row.push_back(r.row), plan.weight.push_back(r.weight);
    }
  }
  void compute(Lane& lane, int y_rows) { lane.compute(plan, {x, size_t(kWideRows), at.empty() ? nullptr : at.data(), y, size_t(y_rows), nullptr, 0}); }
};

// The cases of each layer, all rows in one turn, the whole four times over, the routes in any order, the rows anywhere in the step.
double wide_right(const std::vector<char>& cases, Lane& lane) {
  Wide wide;
  std::mt19937 dice(3);
  double worst = 0;
  size_t rows_seen = 0, turns = 0, most_rows = 0, most_of_one = 0;
  for (int layer = 0; layer < kLayers; ++layer) {
    std::vector<size_t> want_at;
    std::vector<Wide::Route> routes;
    wide.at.resize(kWideRows);
    for (int i = 0; i < kWideRows; ++i) wide.at[i] = i;
    std::shuffle(wide.at.begin(), wide.at.end(), dice);
    size_t of[kExperts] = {};
    for (int copy = 0; copy < 4; ++copy)
      for (size_t p = 0; p < cases.size();) {
        Case c;
        std::memcpy(&c, cases.data() + p, sizeof c), p += sizeof c;
        for (int r = 0; c.layer == layer && r < c.rows; ++r) {
          const int row = static_cast<int>(want_at.size()), asked = __builtin_popcountll(c.routes >> (r * kTop) & 63);
          if (!asked || row == kWideRows || routes.size() + asked > size_t(kWideRows)) continue;
          for (int j = 0; j < kTop; ++j)
            if (c.routes >> (r * kTop + j) & 1) routes.push_back({row, c.expert[r * kTop + j], c.weight[r * kTop + j]}), most_of_one = std::max(most_of_one, ++of[c.expert[r * kTop + j]]);
          wide.put_row(wide.at[row], cases.data() + p + r * size_t(kHidden) * 2);
          want_at.push_back(p + (c.rows * 2 + r * 8) * size_t(kHidden));
        }
        p += c.rows * size_t(kHidden) * 18;
      }
    if (want_at.empty()) continue;
    std::shuffle(routes.begin(), routes.end(), dice);
    const int rows = static_cast<int>(want_at.size()), y_rows = rows + static_cast<int>(dice() % 9);
    wide.ask(layer, rows, routes);
    wide.compute(lane, y_rows);
    std::vector<double> want(kHidden);
    for (int r = 0; r < rows; ++r) {
      std::memcpy(want.data(), cases.data() + want_at[r], kHidden * 8);
      const double e = distance(wide.y, y_rows, r, want.data());
      if (!(e <= worst) && worst == worst) worst = e;  // what is no number stays
    }
    ++turns, rows_seen += rows, most_rows = std::max(most_rows, want_at.size());
  }
  printf("many rows: %zu turns, %zu rows (at most %zu in a turn, %zu for one expert): largest error %.2e\n", turns, rows_seen, most_rows, most_of_one, worst);
  return worst;
}

int right(const Mini& mini, const std::string& dir, const Setting& setting) {
  const LaneOptions& options = setting.options;
  Store store("", options.halves == 2);
  for (size_t i = 0; i < mini.keys.size(); ++i) store.put(mini, i, mini.keys[i].layer, mini.keys[i].expert);
  Lane lane(store.at, *store.factors, options);
  auto ask = std::make_unique<Ask>();
  auto answer = std::make_unique<Answer>();
  const std::vector<char> cases = read_all(dir + "/cases.bin");
  double worst = 0, sum = 0, card_worst = 0, card_sum = 0, shared = 0;
  size_t rows = 0, turns = 0, worse = 0, by_rows[kRows + 1] = {};
  std::vector<double> want(kRows * kHidden);
  std::map<int, Plain> plain;  // of one layer
  int plain_layer = -1;
  for (size_t p = 0, number = 0; p < cases.size(); ++number) {
    Case c;
    std::memcpy(&c, cases.data() + p, sizeof c), p += sizeof c;
    if (setting.share && number % 5) {
      p += c.rows * size_t(kHidden) * 18;
      continue;
    }
    ++turns;
    ask->layer = c.layer, ask->rows = c.rows, ask->routes = c.routes;
    for (int route = 0; route < kRoutes; ++route) ask->blocks[route] = static_cast<uint8_t>(setting.of(c.expert[route]));
    std::memcpy(ask->expert, c.expert, sizeof c.expert), std::memcpy(ask->weight, c.weight, sizeof c.weight);
    std::vector<uint16_t> x(c.rows * kHidden);
    std::memcpy(x.data(), cases.data() + p, x.size() * 2), p += x.size() * 2;
    put_rows(*ask, x.data(), c.rows);
    lane.compute(*ask, {}, *answer, static_cast<uint32_t>(turns));
    if (answer->turn != turns) fail("the turn's number did not come");
    const char* card = cases.data() + p + c.rows * kHidden * 8;
    for (int r = 0; r < c.rows; ++r) {
      std::memcpy(want.data(), cases.data() + p + r * kHidden * 8, kHidden * 8);
      if (!(c.routes >> (r * kTop) & 63)) {  // a row that asks nothing gets zeros
        for (int k = 0; k < kHidden; ++k)
          if (answer->y[k / kQuarter][r][k % kQuarter] & 0x7FFF) fail("a row that asked nothing got something");
        continue;
      }
      const char* whole_row = cases.data() + p + r * kHidden * 8;
      double whole = 0;  // where the cards' part may be all there is, the error is one of the whole row
      if (setting.share) {  // what the cards add; the lane is compared with the rest
        std::vector<double> row(kHidden), part(kHidden);
        for (int k = 0; k < kHidden; ++k) row[k] = _cvtsh_ss(x[r * kHidden + k]);
        for (int j = 0; j < kTop; ++j)
          if (c.routes >> (r * kTop + j) & 1) {
            const int e = c.expert[r * kTop + j];
            if (plain_layer != c.layer) plain.clear(), plain_layer = c.layer;
            if (!plain.count(e)) plain.emplace(e, Plain(store.at, *store.factors, c.layer, e, setting.of(e)));
            plain.at(e).add(row.data(), c.weight[r * kTop + j], part.data());
          }
        double all = 0, rest = 0;
        for (int k = 0; k < kHidden; ++k) all += want[k] * want[k], want[k] -= part[k], rest += want[k] * want[k];
        shared += rest / all;
        if (setting.share < 0 || setting.share == kParts) whole = all;
      }
      const double e = distance(answer->y[0][0], kRows, r, want.data(), whole);
      double off = 0, all = 0;
      for (int k = 0; k < kHidden; ++k) {
        double v, w;
        std::memcpy(&v, card + (r * kHidden + k) * 8, 8), std::memcpy(&w, whole_row + k * 8, 8);
        off += (v - w) * (v - w), all += w * w;
      }
      const double ec = std::sqrt(off / all);
      if (!(e <= worst) && worst == worst) worst = e;  // what is no number stays
      sum += e, card_worst = std::max(card_worst, ec), card_sum += ec, ++rows, worse += !(e <= ec), ++by_rows[c.rows];
    }
    p += 2 * c.rows * kHidden * 8;
  }
  printf("%zu turns, %zu rows (by rows a turn: %zu %zu %zu %zu %zu %zu): relative error of a row against FP64: largest %.2e, mean %.2e\n", turns, rows, by_rows[1],
         by_rows[2], by_rows[3], by_rows[4], by_rows[5], by_rows[6], worst, sum / rows);
  printf("the card's roundings on the same rows: largest %.2e, mean %.2e; rows where the lane is farther away than the card: %zu\n", card_worst, card_sum / rows, worse);
  if (setting.share)
    printf("without the first %s of 18 inner blocks of every record; what is left has %.2f of the whole row's square on the mean\n",
           setting.share < 0 ? "0, 5, 18, 1, 11, 17 or 3" : std::to_string(setting.share).c_str(), shared / rows);
  const double wide = setting.wide ? wide_right(cases, lane) : 0;
  if (options.asleep) printf("threads fell asleep in one of %d units; %llu units were done twice\n", options.asleep, static_cast<unsigned long long>(lane.twice()));
  const bool ok = worst <= 1e-3 && worst <= card_worst && sum <= card_sum && wide <= card_worst && (!options.asleep || options.cpus.size() == 1 || lane.twice());
  puts(ok ? "RIGHT" : "WRONG");
  return ok ? 0 : 1;
}

// So many turns, one after the other as fast as they come: one to six rows in any choice of their routes, with and without a right guess, now and
// then after a rest; with wide=1 also turns of up to 300 rows. Every row against FP64. Before a turn its answer is filled with what is no number.
int many(const Mini& mini, const std::string& dir, const Setting& setting, int turns) {
  struct Row {
    const char* x;
    std::vector<int> expert;
    std::vector<float> weight;
    std::vector<std::vector<double>> gives, whole;  // of each expert: what the lane computes of it, and all of it
  };
  Store store("", setting.options.halves == 2);
  for (size_t i = 0; i < mini.keys.size(); ++i) store.put(mini, i, mini.keys[i].layer, mini.keys[i].expert);
  const std::vector<char> cases = read_all(dir + "/cases.bin");
  std::map<int, std::vector<Row>> layers;
  std::map<std::pair<int, int>, std::vector<std::pair<Row*, int>>> asked;
  for (size_t p = 0; p < cases.size();) {
    Case c;
    std::memcpy(&c, cases.data() + p, sizeof c), p += sizeof c;
    for (int r = 0; r < c.rows; ++r) {
      Row row{cases.data() + p + r * size_t(kHidden) * 2, {}, {}, {}, {}};
      for (int j = r * kTop; j < (r + 1) * kTop; ++j)
        if (c.routes >> j & 1) row.expert.push_back(c.expert[j]), row.weight.push_back(c.weight[j]);
      row.gives.resize(row.expert.size()), row.whole.resize(row.expert.size());
      if (!row.expert.empty()) layers[c.layer].push_back(row);
    }
    p += c.rows * size_t(kHidden) * 18;
  }
  for (auto& [layer, rows] : layers)
    for (Row& row : rows)
      for (size_t j = 0; j < row.expert.size(); ++j) asked[{layer, row.expert[j]}].push_back({&row, static_cast<int>(j)});
  {
    std::vector<std::pair<int, int>> experts;
    for (const auto& a : asked) experts.push_back(a.first);
    std::atomic<size_t> next{0};
    std::vector<std::thread> crew;
    for (size_t t = 0; t < setting.options.cpus.size(); ++t)
      crew.emplace_back([&] {
        for (size_t i; (i = next++) < experts.size();) {
          const auto [layer, expert] = experts[i];
          const Plain whole(store.at, *store.factors, layer, expert, kInter / 32), cards(store.at, *store.factors, layer, expert, setting.of(expert));
          for (const auto& [row, j] : asked.at(experts[i])) {
            std::vector<double> x(kHidden), all(kHidden), part(kHidden);
            for (int k = 0; k < kHidden; ++k) x[k] = _cvtsh_ss(reinterpret_cast<const uint16_t*>(row->x)[k]);
            whole.add(x.data(), row->weight[j], all.data());
            cards.add(x.data(), row->weight[j], part.data());
            row->whole[j] = all;
            for (int k = 0; k < kHidden; ++k) all[k] -= part[k];
            row->gives[j] = std::move(all);
          }
        }
      });
    for (auto& t : crew) t.join();
  }
  Lane lane(store.at, *store.factors, setting.options);
  auto ask = std::make_unique<Ask>();
  auto answer = std::make_unique<Answer>();
  Wide wide;
  std::mt19937 dice(static_cast<unsigned>(turns));
  std::vector<const std::vector<Row>*> of;
  std::vector<int> layer_of;
  for (const auto& [layer, rows] : layers) of.push_back(&rows), layer_of.push_back(layer);
  constexpr uint16_t kNoNumber = 0x7E00;
  Guess had;
  double worst = 0;
  size_t seen = 0, silent = 0, wrong = 0, most_parts = 0, wide_turns = 0;
  for (int turn = 1; turn <= turns; ++turn) {
    const size_t l = dice() % of.size();
    const auto& from = *of[l];
    const bool big = setting.wide && dice() % 4 == 0;
    const int rows = big ? 7 + dice() % 294 : 1 + dice() % kRows, some = std::array{100, 50, 15}[dice() % 3], y_rows = big ? rows + dice() % 9 : kRows;
    std::vector<const Row*> row(rows);
    std::vector<std::vector<double>> want(rows, std::vector<double>(kHidden)), whole = want;
    std::vector<Wide::Route> routes;
    for (int r = 0; r < rows; ++r) {
      row[r] = &from[dice() % from.size()];
      for (size_t j = 0; j < row[r]->expert.size(); ++j) {
        if (static_cast<int>(dice() % 100) >= some && !(routes.empty() && r == rows - 1)) continue;
        if (routes.size() == kWideRows) break;
        routes.push_back({r, row[r]->expert[j], row[r]->weight[j]});
        for (int k = 0; k < kHidden; ++k) want[r][k] += row[r]->gives[j][k], whole[r][k] += row[r]->whole[j][k];
      }
    }
    const uint16_t* y;
    if (big) std::erase_if(routes, [&](const Wide::Route& route) { return setting.of(route.expert) == kParts; });  // such a one is in no plan
    if (routes.empty()) continue;
    if (big) {
      wide.at.resize(kWideRows);
      for (int i = 0; i < kWideRows; ++i) wide.at[i] = i;
      std::shuffle(wide.at.begin(), wide.at.end(), dice), std::shuffle(routes.begin(), routes.end(), dice);
      for (int r = 0; r < rows; ++r) wide.put_row(wide.at[r], row[r]->x);
      std::fill_n(wide.y, size_t(kCards) * y_rows * kQuarter, kNoNumber);
      wide.ask(layer_of[l], rows, routes);
      for (Part& part : wide.plan.parts) part.share = setting.of(part.expert);
      most_parts = std::max(most_parts, wide.plan.parts.size()), ++wide_turns;
      wide.compute(lane, y_rows), y = wide.y;
    } else {
      ask->layer = layer_of[l], ask->rows = rows, ask->routes = 0;
      int place[kRows] = {};
      for (const Wide::Route& route : routes) {
        const int at = route.row * kTop + place[route.row]++;
        ask->expert[at] = route.expert, ask->weight[at] = route.weight, ask->blocks[at] = static_cast<uint8_t>(setting.of(route.expert)), ask->routes |= uint64_t(1) << at;
      }
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < kCards; ++c) std::memcpy(ask->x[c][r], row[r]->x + c * kQuarter * 2, sizeof ask->x[c][r]);
      std::fill_n(answer->y[0][0], size_t(kCards) * kRows * kQuarter, kNoNumber);
      lane.compute(*ask, had, *answer, static_cast<uint32_t>(turn)), y = answer->y[0][0];
      if (answer->turn != static_cast<uint32_t>(turn)) fail("the turn's number did not come");
    }
    for (int r = 0; r < rows; ++r) {
      const bool asks = std::any_of(routes.begin(), routes.end(), [&](const Wide::Route& route) { return route.row == r; });
      double e = 0;
      if (asks) e = distance(y, y_rows, r, want[r].data(), setting.share ? std::inner_product(whole[r].begin(), whole[r].end(), whole[r].begin(), 0.0) : 0), ++seen;
      else {
        ++silent;
        for (int k = 0; k < kHidden; ++k) e += (y[(size_t(k / kQuarter) * y_rows + r) * kQuarter + k % kQuarter] & 0x7FFF) != 0;
      }
      if (!(e <= worst) && worst == worst) worst = e;  // what is no number stays
      if (!(e <= 1e-3) && ++wrong <= 5) printf("turn %d: row %d of %d is off by %.2e (%zu routes)\n", turn, r, rows, e, routes.size());
    }
    // What happens between two turns: nothing, some reading ahead for a guess, or a rest.
    if (const unsigned what = dice() % 8; what < 3) {
      Guess guess{layer_of[l], 1 + static_cast<int>(dice() % 3), {}};
      for (int g = 0; g < guess.experts; ++g) guess.expert[g] = from[(turn + g) % from.size()].expert[0];
      for (int g = 1; g < guess.experts; ++g)
        if (std::count(guess.expert, guess.expert + g, guess.expert[g])) guess.experts = g;
      lane.guess(guess), had = guess;
      for (unsigned looks = dice() % 200; looks && lane.read_ahead(); --looks);
    } else if (what == 3) lane.rest();
  }
  printf("%d turns, %zu of them with up to 300 rows and %zu parts; %zu rows against FP64: largest error %.2e; %zu rows that asked nothing; %zu units done twice; %zu rows wrong\n", turns, wide_turns, most_parts, seen, worst,
         silent, static_cast<size_t>(lane.twice()), wrong);
  puts(wrong ? "WRONG" : "RIGHT");
  return wrong ? 1 : 0;
}

double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

int timed(const Mini& mini, const std::string& dir, const LaneOptions& options, const std::string& folder) {
  Store store(folder);
  for (int e = 0; e < kExperts; ++e) store.put(mini, e % mini.keys.size(), 0, e);
  Lane lane(store.at, *store.factors, options);
  auto ask = std::make_unique<Ask>();
  auto answer = std::make_unique<Answer>();
  // Real rows: the first six of the cases.
  const std::vector<char> cases = read_all(dir + "/cases.bin");
  Case c;
  std::memcpy(&c, cases.data(), sizeof c);
  if (c.rows != kRows) fail("the first case should have six rows");
  std::vector<uint16_t> x(kRows * kHidden);
  std::memcpy(x.data(), cases.data() + sizeof c, x.size() * 2);
  put_rows(*ask, x.data(), kRows);
  std::mt19937 dice(1);
  std::vector<int> order(kExperts);
  for (int i = 0; i < kExperts; ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), dice);
  size_t next = 0;
  uint32_t turn = 0;
  printf("%zu threads. One turn, every expert from RAM; ms, middle of the turns (fastest)\n", options.cpus.size());
  printf("%8s", "experts");
  for (int r = 1; r <= kRows; ++r) printf("  %7d row%s      ", r, r > 1 ? "s" : " ");
  puts("  one row: ms an expert, GB/s");
  for (int experts : {1, 2, 3, 4, 6}) {
    printf("%8d", experts);
    double one = 0;
    for (int rows = 1; rows <= kRows; ++rows) {
      std::vector<double> ms;
      for (int rep = 0; rep < 60; ++rep) {
        ask->layer = 0, ask->rows = rows, ask->routes = 0;
        for (int j = 0; j < experts; ++j) {
          const int e = order[next++ % kExperts];
          for (int r = 0; r < rows; ++r) ask->expert[r * kTop + j] = e, ask->weight[r * kTop + j] = 0.17f, ask->routes |= uint64_t(1) << (r * kTop + j);
        }
        const double t = now();
        lane.compute(*ask, {}, *answer, ++turn);
        ms.push_back((now() - t) * 1e3);
      }
      std::sort(ms.begin(), ms.end());
      printf("  %7.3f (%7.3f)", ms[ms.size() / 2], ms[0]);
      if (rows == 1) one = ms[ms.size() / 2] / experts;
      fflush(stdout);
    }
    printf("  %.3f, %.1f\n", one, kRecord * kCards / one * 1e-6);
  }
  return 0;
}

// A lane for every setting, and 128 experts (2.3 GB, 36 times the L3) for those with one half, pages of both memory nodes in turn, and for those
// with two, every half its own cards.
struct Bench {
  static constexpr int kSome = 128;
  std::unique_ptr<Store> store[2];
  std::vector<std::unique_ptr<Lane>> lanes;
  std::vector<Setting> how;
  std::vector<int> order;  // experts in no order
  size_t next = 0;
  Bench(const Mini& mini, const std::string& folder, char** settings, int count) : order(kSome) {
    for (int i = 0; i < count; ++i) {
      how.push_back(setting_of(settings[i]));
      how[i].options.most_rows = kWideRows, how[i].options.most_routes = kWideRows;
      const bool own = how[i].own;
      if (!store[own]) {
        store[own] = std::make_unique<Store>(folder, own);
        for (int e = 0; e < kSome; ++e) store[own]->put(mini, e % mini.keys.size(), 0, e);
      }
      lanes.push_back(std::make_unique<Lane>(store[own]->at, *store[own]->factors, how[i].options));
      lanes.back()->rest();
    }
    for (int i = 0; i < kSome; ++i) order[i] = i;
    std::mt19937 dice(1);
    std::shuffle(order.begin(), order.end(), dice);
  }
  int expert() { return order[next++ % kSome]; }
};
// Six real rows of the first case.
std::vector<uint16_t> six_rows(const std::string& dir) {
  const std::vector<char> cases = read_all(dir + "/cases.bin");
  Case c;
  std::memcpy(&c, cases.data(), sizeof c);
  if (c.rows != kRows) fail("the first case should have six rows");
  std::vector<uint16_t> x(kRows * kHidden);
  std::memcpy(x.data(), cases.data() + sizeof c, x.size() * 2);
  return x;
}

int turn_time(const Mini& mini, const std::string& dir, const std::string& folder, int rounds, char** settings, int count) {
  Bench bench(mini, folder, settings, count);
  const std::vector<uint16_t> x = six_rows(dir);
  Wide wide;
  constexpr int kStepRows = 877;
  for (int r = 0; r < kStepRows; ++r) wide.put_row(r, reinterpret_cast<const char*>(x.data() + r % kRows * kHidden));
  // Of the experts missing in a layer 37 have one row, 23 two, 27 three or four, 26 five to eight.
  std::vector<int> rows_of;
  for (const auto& [experts, rows] : {std::pair{37, 1}, {23, 2}, {14, 3}, {13, 4}, {7, 5}, {7, 6}, {3, 7}}) rows_of.insert(rows_of.end(), experts, rows);
  std::mt19937 dice(2);
  std::vector<std::vector<double>> ms(count);
  size_t routes = 0;
  for (int round = 0; round < rounds; ++round)
    for (int i = 0; i < count; ++i) {
      std::shuffle(rows_of.begin(), rows_of.end(), dice);
      std::vector<Wide::Route> asked;
      for (const int n : rows_of) {
        const int e = bench.expert(), first = static_cast<int>(dice() % kStepRows);
        for (int k = 0; k < n; ++k) asked.push_back({(first + 97 * k) % kStepRows, e, 0.17f});
      }
      routes = asked.size();
      wide.ask(0, kStepRows, asked);
      const double t = now();
      wide.compute(*bench.lanes[i], kWideRows);
      ms[i].push_back((now() - t) * 1e3);
      bench.lanes[i]->rest();
    }
  printf("one layer of a follow-up: %zu experts from RAM, %zu routes, %d rows; ms: middle, tenth of a hundred, fastest; %d rounds\n", rows_of.size(), routes, kStepRows, rounds);
  for (int i = 0; i < count; ++i) {
    std::sort(ms[i].begin(), ms[i].end());
    printf("%-46s %7.2f %7.2f %7.2f\n", settings[i], ms[i][ms[i].size() / 2], ms[i][ms[i].size() / 10], ms[i][0]);
  }
  return 0;
}

int tune(const Mini& mini, const std::string& dir, const std::string& folder, int rounds, char** settings, int count) {
  Bench bench(mini, folder, settings, count);
  auto& lanes = bench.lanes;
  auto& how = bench.how;
  auto ask = std::make_unique<Ask>();
  auto answer = std::make_unique<Answer>();
  put_rows(*ask, six_rows(dir).data(), kRows);
  uint32_t turn = 0;
  const std::vector<int> sizes = {1, 2, 3, 4, 6};
  std::vector<std::vector<std::vector<double>>> ms(count, std::vector<std::vector<double>>(sizes.size()));
  for (int round = 0; round < rounds; ++round)
    for (int i = 0; i < count; ++i) {
      for (size_t k = 0; k < sizes.size(); ++k)
        for (int rep = 0; rep < (k ? 2 : 3); ++rep) {
          ask->layer = 0, ask->rows = 1, ask->routes = 0;
          for (int j = 0; j < sizes[k]; ++j) ask->expert[j] = bench.expert(), ask->blocks[j] = static_cast<uint8_t>(how[i].of(ask->expert[j])), ask->weight[j] = 0.17f, ask->routes |= uint64_t(1) << j;
          if (how[i].warm) lanes[i]->compute(*ask, {}, *answer, ++turn);
          const double t = now();
          lanes[i]->compute(*ask, {}, *answer, ++turn);
          if (k || rep) ms[i][k].push_back((now() - t) * 1e3);  // the first one wakes the threads
        }
      lanes[i]->rest();
      const double until = now() + 100e-6;
      while (now() < until) _mm_pause();
    }
  printf("one row, every expert from RAM; ms an expert: middle, tenth of a hundred, fastest; %d rounds\n", rounds);
  for (int i = 0; i < count; ++i) {
    printf("%-46s", settings[i]);
    for (size_t k = 0; k < sizes.size(); ++k) {
      auto& v = ms[i][k];
      std::sort(v.begin(), v.end());
      printf(" | %d: %.3f %.3f %.3f", sizes[k], v[v.size() / 2] / sizes[k], v[v.size() / 10] / sizes[k], v[0] / sizes[k]);
    }
    puts("");
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 4) fail("lane_check MINI right|time CPUS [FOLDER], or MINI tune FOLDER ROUNDS SETTING...");
    if (argc > 5 && !strcmp(argv[2], "tune")) return tune(Mini(argv[1]), argv[1], argv[3], atoi(argv[4]), argv + 5, argc - 5);
    if (argc > 5 && !strcmp(argv[2], "turn")) return turn_time(Mini(argv[1]), argv[1], argv[3], atoi(argv[4]), argv + 5, argc - 5);
    const Setting setting = setting_of(argv[3]);
    const std::string dir = argv[1], what = argv[2];
    const Mini mini(dir);
    if (what == "right") return right(mini, dir, setting);
    if (what == "many" && argc == 5) return many(mini, dir, setting, atoi(argv[4]));
    if (what == "time" && argc == 5) return timed(mini, dir, setting.options, argv[4]);
    fail("right, many TURNS or time FOLDER");
  } catch (const std::exception& e) {
    fprintf(stderr, "lane_check: %s\n", e.what());
    return 2;
  }
}
