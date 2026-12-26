// SPDX-License-Identifier: Apache-2.0
// Which experts are worth a place on the cards, and the moves that follow from it. No clock, no thread, no shared memory of its own:
// keeper.cpp feeds it, checks/ and our simulator feed it with captured routes.
//
// Worth of an expert = its uses in the chat that is written now, forgotten by kForget a row of that chat, + a little of its use over a long time (that of
// all chats). The uses of kChats chats are known apart: what one of them wants says nothing about the next.
// MEASURED on public texts (518,284 rows; the second half of 44 documents written in rounds of six new rows, a third of the experts on the
// cards, 20 moves a round, usable one round later): 123 experts a round are missing; 127 at 0.995, 126 at 0.999; "last used stays" 147; two speeds of forgetting
// together gain nothing. A move must gain a fifth (kMargin): 17 % fewer moves, the same misses.
// Those were long texts only. ESTIMATE (2026-12-26, public texts of four kinds, agents' among them, a table of uses for every chat, a third to two fifths on the cards): 0.996
// misses 2.6 % more than 0.998 at 8 moves a round and wants twice as many. With one table for all chats it had looked better by 4 %.
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>

#include "moves.h"

namespace v41ram {

template <int Layers, int Experts>
class Rule {
 public:
  static constexpr int kAll = Layers * Experts;
  static constexpr int kChats = 8;  // for a ninth the one that was looked at longest ago is forgotten
  static constexpr float kRoutes = 6;  // experts that a row uses in a layer: so the uses of a chat, forgotten as they are, say how many rows they rest on
  static constexpr float kForget = 0.998f, kLongForget = 0.99999f, kGeneral = 10;  // of the use a row over a long time

  struct Long {  // what stays from one server to the next: the use of every expert a row, and how many rows it rests on (at most 1 / (1 - kLongForget))
    std::array<float, kAll> uses{};
    std::array<float, Layers> rows{};
  };

  explicit Rule(const Long& known = {}, float forget = kForget) : forget_(forget), long_(known) { for (int l = 0; l < Layers; ++l) value(l); }
  Rule(const Rule&) = delete;  // `now_` points into it

  // From now on this chat's uses say what an expert is worth. False: they did before.
  bool turn_to(uint32_t chat) {
    Uses* const to = &of(chat);
    if (to == now_) return false;
    now_ = to;
    for (int l = 0; l < Layers; ++l) value(l);
    return true;
  }
  uint32_t chat() const { return now_->chat; }

  // The routes in one layer of a round of `chat`: `rows` rows of `top` experts. It need not be the chat that is written now.
  void seen(uint32_t chat, int layer, const uint16_t* experts, int rows, int top) {
    float* const use = &of(chat).at[size_t(layer) * Experts];
    float* const all = &long_.uses[size_t(layer) * Experts];
    const float forget = std::pow(forget_, float(rows)), slowly = std::pow(kLongForget, float(rows));
    for (int e = 0; e < Experts; ++e) use[e] *= forget, all[e] *= slowly;
    long_.rows[layer] = long_.rows[layer] * slowly + float(rows);
    for (int i = 0; i < rows * top; ++i) use[experts[i]] += 1, all[experts[i]] += 1;
    value(layer);
  }
  // Behind a loan: what the borrower, `chat`, says every expert is worth to it, but never under its general use, which was in what the borrower was
  // told. So a loan in which nothing was read changes nothing, however many there are.
  template <class Worth> void set(uint32_t chat, const Worth& worth) {
    Uses& to = of(chat);
    for (int l = 0; l < Layers; ++l) {
      for (int e = 0; e < Experts; ++e) to.at[size_t(l) * Experts + e] = std::max(worth(l * Experts + e) - general(l, e), 0.0f);
      value(l);
    }
  }
  void forget_chats() {
    uses_ = {};
    now_ = &uses_[0];
    for (int l = 0; l < Layers; ++l) value(l);
  }

  float worth(int id) const { return std::bit_cast<float>(value_[id]); }
  // How often a row of this chat is likely to use it: its worth over the rows that this rests on, those of the chat and kGeneral of all chats.
  float a_row(int id) const { return worth(id) * per_row_[id / Experts]; }
  const std::array<int32_t, kAll>& values() const { return value_; }  // the bits of floats of 0 and more: they compare as numbers do
  const Long& known() const { return long_; }

 private:
  struct Uses {
    uint32_t chat = 0;
    uint64_t looked = 0;  // when; 0: never, it is nobody's
    std::array<float, kAll> at{};
  };
  Uses& of(uint32_t chat) {  // a chat that is not known has used nothing yet
    Uses* oldest = nullptr;
    for (Uses& u : uses_) {
      if (u.chat == chat && (u.looked || &u == now_)) return u.looked = ++looks_, u;
      if (&u != now_ && (!oldest || u.looked < oldest->looked)) oldest = &u;
    }
    oldest->chat = chat, oldest->looked = ++looks_;
    oldest->at.fill(0);
    return *oldest;
  }
  // Equal ones (a first start knows nothing): the lower number first, so that every layer gets as many.
  float general(int layer, int e) const {
    return (long_.rows[layer] > 0 ? kGeneral / long_.rows[layer] : 0) * long_.uses[size_t(layer) * Experts + e] + 1e-6f * float(Experts - e);
  }
  void value(int layer) {
    const size_t at = size_t(layer) * Experts;
    float uses = 0;
    for (int e = 0; e < Experts; ++e) uses += now_->at[at + e], value_[at + e] = std::bit_cast<int32_t>(now_->at[at + e] + general(layer, e));
    per_row_[layer] = 1 / (uses / kRoutes + kGeneral);
  }
  float forget_;
  std::array<Uses, kChats> uses_{};
  Uses* now_ = &uses_[0];
  uint64_t looks_ = 0;
  std::array<int32_t, kAll> value_{};
  std::array<float, Layers> per_row_{};
  Long long_;
};

struct Pace {
  int spare = 24;       // places that are not shown at rest: a move begins at once in a free one, and the one it empties is free a round later
  int depth = 4;        // records on their way at once: enough that the bus never waits, few enough that the best one is always next
  float margin = 0.2f;  // a newcomer must be worth so much more than the one that leaves
  // A move that is likely to be used once more than what it drives out within so many rows is worth its copy beside a layer's ask: 0.69 ms of the link make the
  // layer's own reads about 0.19 ms later, a missing expert costs 0.20 ms (measured). Such moves do not stand still, and while there are some, places are
  // emptied ahead of them, up to `most`: one is free only when the step behind the next has begun, so `spare` alone lets 9 to 14 moves through a round. 0: never.
  float hurry = 0;
  int most = 96;
};

// Brings the best that are away and hides the worst that are here, as many as the places allow.
template <class S, class Keeper>
class Mover {
 public:
  using R = Rule<S::kLayers, S::kExperts>;
  explicit Mover(Pace pace) : pace_(pace) {}

  void changed(const Keeper& keeper, const R& rule, int layer) { look(keeper, rule, layer); }  // its uses, or who is there
  void changed(const Keeper& keeper, const R& rule) { for (int l = 0; l < S::kLayers; ++l) look(keeper, rule, l); }

  // As much as can be begun now. Returns the number of Brings.
  int decide(Keeper& keeper, const R& rule) {
    if (keeper.places() <= pace_.spare) throw moves::Broken("a pool of " + std::to_string(keeper.places()) + " places with " + std::to_string(pace_.spare) + " of them spare holds nobody");
    // A pool may come back with an expert in every place, or smaller than it was: nothing could come before something leaves.
    while (keeper.live() > 0 && keeper.live() + keeper.filling() > keeper.places() - pace_.spare) leave(keeper, rule, worst_here());
    make_room(keeper, rule);
    int begun = 0;
    while (keeper.filling() < pace_.depth && keeper.free_places() > 0) {
      const int in = best_away();
      if (in < 0) break;
      const bool now = pays(rule, in, worst_here());
      if (keeper.live() + keeper.filling() >= keeper.places() - pace_.spare) {
        const int out = worst_here();
        if (out < 0 || !(rule.worth(in) > rule.worth(out) * (1 + pace_.margin))) break;
        leave(keeper, rule, out);
      }
      keeper.bring(S::expert(in));
      if (now) keeper.hurry(), ++hurried_;
      look(keeper, rule, in / S::kExperts);
      ++begun;
    }
    return begun;
  }
  uint64_t hurried() const { return hurried_; }  // Brings so far that do not stand still

 private:
  bool pays(const R& rule, int in, int out) const {
    return pace_.hurry > 0 && in >= 0 && (rule.a_row(in) - (out < 0 ? 0 : rule.a_row(out))) * pace_.hurry >= 1;
  }
  // As many places empty, or on their way there, as experts wait that are worth the hurry, beside the spare ones.
  void make_room(Keeper& keeper, const R& rule) {
    if (!pays(rule, best_away(), worst_here())) return;
    const float least = worst_here() < 0 ? 0 : rule.a_row(worst_here());
    int waiting = 0;
    for (int id = 0; id < S::kAll; ++id) waiting += keeper.stands()[id] == Keeper::kAway && (rule.a_row(id) - least) * pace_.hurry >= 1;
    const int empty = std::max(pace_.spare, std::min(pace_.most, pace_.spare + waiting));
    while (keeper.live() > 0 && keeper.places() - keeper.live() - keeper.filling() < empty && pays(rule, best_away(), worst_here())) leave(keeper, rule, worst_here());
  }
  void leave(Keeper& keeper, const R& rule, int id) {
    keeper.hide(S::expert(id));
    look(keeper, rule, id / S::kExperts);
  }
  static constexpr int32_t kMost = std::numeric_limits<int32_t>::max();
  struct Edge { int32_t away = -1, here = kMost; int away_id = -1, here_id = -1; };
  void look(const Keeper& keeper, const R& rule, int layer) {  // the best of a layer that is away, the worst that is here
    const int32_t* const value = &rule.values()[size_t(layer) * S::kExperts];
    const uint8_t* const stands = &keeper.stands()[size_t(layer) * S::kExperts];
    Edge edge;
    for (int e = 0; e < S::kExperts; ++e) {
      if (stands[e] == Keeper::kAway && value[e] > edge.away) edge.away = value[e], edge.away_id = layer * S::kExperts + e;
      if (stands[e] == Keeper::kHere && value[e] < edge.here) edge.here = value[e], edge.here_id = layer * S::kExperts + e;
    }
    edge_[layer] = edge;
  }
  int best_away() const {
    const Edge* best = &edge_[0];
    for (const Edge& e : edge_) if (e.away > best->away) best = &e;
    return best->away_id;
  }
  int worst_here() const {
    const Edge* worst = &edge_[0];
    for (const Edge& e : edge_) if (e.here < worst->here) worst = &e;
    return worst->here_id;
  }
  Pace pace_;
  uint64_t hurried_ = 0;
  std::array<Edge, S::kLayers> edge_{};
};

}  // namespace v41ram
