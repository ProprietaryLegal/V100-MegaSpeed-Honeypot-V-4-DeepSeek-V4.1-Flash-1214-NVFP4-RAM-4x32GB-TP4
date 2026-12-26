// SPDX-License-Identifier: Apache-2.0
// rule.h over moves.h where loans begin and end: what is known must survive them, and the moves must go on behind them. And several chats: what an expert is
// worth against sums made here with powers of the speed of forgetting, and that no chat's uses touch another's.
//   g++ -O2 -std=c++20 rule_check.cpp && ./a.out
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <vector>

#include "../rule.h"
using namespace v41ram;
using namespace v41ram::moves;

template <class T> struct Plain { T v{}; T load(std::memory_order) const { return v; } void store(T x, std::memory_order) { v = x; } };
using S = Sizes<4, 3, 64, 100, 1024, 8>;
using Sh = Shared<S, Plain>;
using K = Keeper<S, Sh>;
using R = Rule<3, 64>;

static void sure(bool right, const char* what) { if (!right) { std::printf("WRONG: %s\n", what); std::exit(1); } }

struct Played {  // the four cards: everything lands and ends at once
  std::unique_ptr<Sh> sh = std::make_unique<Sh>();
  K keeper{*sh};
  uint32_t loan = 0;
  explicit Played(int places) {
    for (auto& c : sh->card) c.token.at.v = 5, c.places.at.v = places, c.pid.at.v = 1;
    sure(keeper.try_open([](int) { return 1; }), "the keeper opens");
  }
  template <class M> void run(M& mover, const R& rule) {
    for (bool more = true; more;) {
      more = false;
      while (const auto e = keeper.show_landed()) mover.changed(keeper, rule, e->layer), more = true;
      while (keeper.free_ended()) more = true;
      mover.decide(keeper, rule);
      more |= keeper.unpublished();
      keeper.publish();
      for (auto& c : sh->card) c.landed.at.v = c.ended.at.v = keeper.head();
    }
  }
  template <class M> void lend(M& mover, R& rule, const std::vector<Place>& table, int places) {  // and back, with this table
    ++loan;
    for (auto& c : sh->card) c.loan.at.v = loan;
    sure(keeper.hear_loan(), "the keeper hears of the loan");
    std::vector<float> worth(S::kAll);
    for (int i = 0; i < S::kAll; ++i) worth[i] = rule.worth(i);
    keeper.answer(worth);
    for (auto& c : sh->card) {
      for (int i = 0; i < S::kAll; ++i) c.table[i].v = table[i], c.worth[i].v = sh->worth[i].v;
      c.left.at.v = places, c.back.at.v = loan;
    }
    while (keeper.read_back()) {}
    sure(keeper.keeping(), "the pool is back");
    rule.set(rule.chat(), [&](int id) { return keeper.worth_back(id); });
    mover.changed(keeper, rule);
  }
  std::vector<Place> table() const { std::vector<Place> t(S::kAll, kNowhere); for (int i = 0; i < S::kAll; ++i) if (keeper.is_live(S::expert(i))) t[i] = keeper.where(S::expert(i)); return t; }
};

static std::vector<int> best(const R& rule, int n) {  // by hand
  std::vector<int> ids(S::kAll);
  for (int i = 0; i < S::kAll; ++i) ids[i] = i;
  std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return rule.worth(a) > rule.worth(b); });
  ids.resize(n);
  std::sort(ids.begin(), ids.end());
  return ids;
}
static std::vector<int> here(const K& keeper) { std::vector<int> ids; for (int i = 0; i < S::kAll; ++i) if (keeper.is_live(S::expert(i))) ids.push_back(i); return ids; }

// What rule.h counts one row after the other, as the sum that it stands for: every use of a chat weighs forget^(rows of that chat since its round's end).
struct Sums {
  struct Used { uint32_t chat; int layer, end; std::vector<uint16_t> experts; };  // `end`: rows of the chat in the layer with this round
  std::vector<Used> used;
  std::map<std::pair<uint32_t, int>, int> rows;
  const float forget;
  void seen(uint32_t chat, int layer, const std::vector<uint16_t>& experts, int n) { used.push_back({chat, layer, rows[{chat, layer}] += n, experts}); }
  double of(uint32_t chat, int layer, int e) const {
    double sum = 0;
    for (const Used& u : used)
      if (u.chat == chat && u.layer == layer) for (uint16_t x : u.experts) if (x == e) sum += std::pow(double(forget), rows.at({chat, layer}) - u.end);
    return sum;
  }
};

static void chats() {
  std::mt19937 dice(11);
  R rule({}, 0.97f);
  Sums sums{.forget = 0.97f};
  double rows[3] = {}, all[3][64] = {};  // over a long time, of all chats
  const auto play = [&](uint32_t chat, int rounds) {
    for (int r = 0; r < rounds; ++r) for (int l = 0; l < 3; ++l) {
      const int n = 1 + int(dice() % 6);
      std::vector<uint16_t> experts(size_t(n) * 6);
      for (auto& e : experts) e = uint16_t((dice() % 16 + chat * 16) % 64);  // other experts for every chat
      rule.seen(chat, l, experts.data(), n, 6);
      sums.seen(chat, l, experts, n);
      const double slowly = std::pow(double(R::kLongForget), n);
      rows[l] = rows[l] * slowly + n;
      for (double& a : all[l]) a *= slowly;
      for (uint16_t e : experts) all[l][e] += 1;
    }
  };
  const auto right = [&](uint32_t chat, const char* what) {
    rule.turn_to(chat);
    for (int l = 0; l < 3; ++l) {
     double own = 0;  // of the chat, in rows: every row has six uses
     for (int e = 0; e < 64; ++e) own += sums.of(chat, l, e) / 6;
     for (int e = 0; e < 64; ++e) {
      const double want = sums.of(chat, l, e) + (rows[l] > 0 ? 10 / rows[l] : 0) * all[l][e] + 1e-6 * (64 - e);
      sure(std::abs(rule.worth(l * 64 + e) - want) <= 1e-4 * want + 1e-6, what);
      sure(std::abs(rule.a_row(l * 64 + e) - want / (own + 10)) <= 2e-4 * want / (own + 10) + 1e-6, "how often a row uses an expert");
     }
    }
  };
  // Three chats in turns, and rounds of one that is not the one written now (the keeper reads them late).
  for (int i = 0; i < 12; ++i) { rule.turn_to(1 + i % 3); play(1 + i % 3, 1 + int(dice() % 9)); play(1 + (i + 1) % 3, 1); }
  for (uint32_t chat : {1u, 2u, 3u, 1u}) right(chat, "the uses of three chats in turns");
  sure(!rule.turn_to(1) && rule.turn_to(2), "turn_to says whether it is another chat");
  // The pool is lent to chat 2, and before it comes back the rounds of chat 3 go on.
  std::vector<float> lent(S::kAll), before(S::kAll);
  for (int i = 0; i < S::kAll; ++i) lent[i] = rule.worth(i) + float(i % 7);
  rule.turn_to(1);
  for (int i = 0; i < S::kAll; ++i) before[i] = rule.worth(i);
  rule.set(2, [&](int id) { return lent[id]; });
  for (int i = 0; i < S::kAll; ++i) sure(rule.worth(i) == before[i], "what comes back for chat 2 changes what an expert is worth to chat 1");
  rule.turn_to(2);
  for (int i = 0; i < S::kAll; ++i) sure(std::abs(rule.worth(i) - lent[i]) <= 1e-4f * lent[i] + 1e-6f, "what comes back for chat 2 is not what chat 2 gets");
  right(3, "a loan of chat 2 touches chat 3");
  // Eight are known. The one that was looked at longest ago makes room: chat 1, when 4 to 9 have come.
  for (uint32_t chat = 4; chat <= 8; ++chat) { rule.turn_to(chat); play(chat, 2); }
  right(1, "eight chats are known"); right(3, "eight chats are known"); right(2 + 2, "eight chats are known");
  rule.turn_to(9); play(9, 2);
  right(9, "a ninth chat begins with nothing");
  right(1, "the chats that were looked at lately stay");
  rule.forget_chats();
  sure(rule.chat() == 0, "a new server begins without a chat");
}

// Another subject. 100 places, 10 spare: chat 1 has filled 90 with the 30 experts a layer that it uses, chat 2 uses 24 others a layer, 72 in all.
static void hurry() {
  const auto rows = [](R& rule, uint32_t chat, int from, int many, int n) {
    for (int r = 0; r < n; ++r) for (int l = 0; l < 3; ++l) { uint16_t six[6]; for (int k = 0; k < 6; ++k) six[k] = uint16_t(from + (r * 6 + k) % many); rule.seen(chat, l, six, 1, 6); }
  };
  struct Case { float hurry; int live, marked; };
  // One decision while no copy lands and no step ends. In a hurry: 40 places empty (`most`; 10 + 72 would be wanted), so 60 live, and the four that begin are marked. Otherwise
  // four begin and four leave. Within 2 rows a newcomer is used at most 0.5 times more: no hurry.
  for (const Case c : {Case{300, 60, 4}, Case{0, 86, 0}, Case{2, 86, 0}}) {
    R rule({}, 0.99f);
    rule.turn_to(1);
    rows(rule, 1, 0, 30, 200);
    Played pool(100);
    Mover<S, K> mover({.spare = 10, .depth = 4, .margin = 0, .hurry = c.hurry, .most = 40});
    mover.changed(pool.keeper, rule);
    pool.run(mover, rule);
    sure(here(pool.keeper) == best(rule, 90) && pool.keeper.places() - pool.keeper.live() == 10, "at rest only the spare places are empty");
    const uint64_t before = mover.hurried(), mark = pool.sh->hurry.at.v;
    rows(rule, 1, 0, 30, 30);
    mover.changed(pool.keeper, rule);
    sure(mover.decide(pool.keeper, rule) == 0 && pool.keeper.live() == 90, "the same subject moves nobody");
    rule.turn_to(2);
    rows(rule, 2, 32, 24, 12);
    mover.changed(pool.keeper, rule);
    sure(mover.decide(pool.keeper, rule) == 4, "as many begin as may be on their way");
    sure(pool.keeper.live() == c.live, "places are emptied ahead of those that wait, and only in a hurry");
    sure(int(mover.hurried() - before) == c.marked && pool.sh->hurry.at.v == (c.marked ? pool.keeper.head() : mark), "the copies that do not stand still are marked, the others are not");
    pool.run(mover, rule);
    sure(here(pool.keeper) == best(rule, 90) && pool.keeper.places() - pool.keeper.live() == 10, "behind the change the best 90 lie there, and only the spare places are empty");
  }
}

int main() {
  chats();
  hurry();
  std::mt19937 dice(7);
  R::Long known;
  for (float& r : known.rows) r = 1000;
  for (float& u : known.uses) u = float(dice() % 400);
  R rule(known);
  for (int round = 0; round < 50; ++round) for (int l = 0; l < 3; ++l) {
    uint16_t six[36];
    for (int j = 0; j < 6; ++j) for (int k = 0; k < 6; ++k) six[j * 6 + k] = uint16_t((dice() % 10) * (k + 1) % 64);
    rule.seen(0, l, six, 6, 6);
  }
  Played pool(100);
  Mover<S, K> mover({.spare = 10, .depth = 4, .margin = 0});
  mover.changed(pool.keeper, rule);
  pool.run(mover, rule);
  sure(here(pool.keeper) == best(rule, 90), "the best 90 of a pool of 100 with 10 spare");

  // A chat that grows borrows the pool again and again and reads nothing: what every expert is worth stays what it was.
  std::vector<float> before(S::kAll);
  for (int i = 0; i < S::kAll; ++i) before[i] = rule.worth(i);
  for (int i = 0; i < 300; ++i) pool.lend(mover, rule, pool.table(), 100);
  for (int i = 0; i < S::kAll; ++i) sure(std::abs(rule.worth(i) - before[i]) <= 1e-3f * before[i] + 1e-4f, "300 loans in which nothing was read change what an expert is worth");
  pool.run(mover, rule);
  sure(here(pool.keeper) == best(rule, 90), "the best 90 again");

  // The pool comes back with an expert in every place, the worst that there are.
  const std::vector<int> good = best(rule, S::kAll - 100);
  std::vector<Place> full(S::kAll, kNowhere);
  for (int i = 0, p = 0; i < S::kAll; ++i) if (!std::binary_search(good.begin(), good.end(), i)) full[i] = Place(p++);
  pool.lend(mover, rule, full, 100);
  sure(pool.keeper.live() == 100, "every place holds somebody");
  pool.run(mover, rule);
  sure(here(pool.keeper) == best(rule, 90), "behind a full pool the best 90 come");

  // It comes back smaller, then larger.
  for (int places : {61, 100, 37, 99}) {
    std::vector<Place> table = pool.table();
    for (Place& p : table) if (p != kNowhere && p >= places) p = kNowhere;
    pool.lend(mover, rule, table, places);
    pool.run(mover, rule);
    sure(here(pool.keeper) == best(rule, places - 10), "the best of a pool of another size");
    for (int i = 0; i < S::kAll; ++i) if (pool.keeper.is_live(S::expert(i))) sure(pool.keeper.where(S::expert(i)) < places, "nobody lies where there is no memory");
  }
  std::printf("RIGHT\n");
}
