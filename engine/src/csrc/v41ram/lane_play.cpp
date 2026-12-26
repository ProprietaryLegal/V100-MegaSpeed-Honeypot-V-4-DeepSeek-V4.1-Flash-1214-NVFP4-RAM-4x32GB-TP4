// SPDX-License-Identifier: Apache-2.0
// Another process plays the four cards: real rows, every expert they ask, any rows and routes of them, random gaps; every answer is checked.
//   lane_play ROUTES RECORDS_DIR FOLDER LANE PLAYER_CPU TURNS [GAP_US] [break | guess | share=K | share=mixed]
// LANE: the lane's words, as behind v41ram's --lane.
// ROUTES (mini_pack.py's routes.bin): per layer int32 layer, uint16 ids[6][6], float weights[6][6], fp16 x[6][5120], float32 out[6][6][5120], the last
// from the official values in FP64. FOLDER (tmpfs) holds the box and the store for the time of the run.
// break: the player asks with one route's bit wrong now and then, which the check must notice. guess: every turn names experts of the
// next one, three in four of them right, and the times are given by how many of a turn's experts had been guessed.
// share=K: in every second turn the cards keep K of the 18 inner blocks of every expert for themselves (Ask::blocks); their part is computed
// beforehand, in FP64. share=mixed: of every expert either none, 3, 11 or all, as the dice fall. Always: the cards say how long their own part took,
// as long as cards take, so that the program learns; its table must stand still from the answer to the next bell.
#include <fcntl.h>
#include <immintrin.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "lane.h"
#include "lane_mini.h"

using namespace v41ram;

namespace {

struct Rows {
  int32_t layer;
  uint16_t ids[kRows][kTop];
  float weights[kRows][kTop];
  uint16_t x[kRows][kHidden];
  float out[kRows][kTop][kHidden];
};
static_assert(sizeof(Rows) == 4 + 72 + 144 + kRows * kHidden * 2 + kRoutes * kHidden * 4);

double now() {
  timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}

// What v41ram's main() does around run_lane.
int serve(Box& box, const std::string& mini_dir, const std::string& folder, const std::string& words) {
  prctl(PR_SET_PDEATHSIG, SIGTERM);
  sigset_t ends;
  sigemptyset(&ends);
  sigaddset(&ends, SIGTERM);
  sigprocmask(SIG_BLOCK, &ends, nullptr);
  const Mini mini(mini_dir);
  Store store(folder);
  for (size_t i = 0; i < mini.keys.size(); ++i) store.put(mini, i, mini.keys[i].layer, mini.keys[i].expert);
  Waiting waiting(box, 1);
  std::atomic<bool> failed = false;
  std::jthread lane([&](std::stop_token stop) {
    try {
      run_lane(Duty{folder, box, store.at, *store.factors, words, waiting, stop});
    } catch (const std::exception& e) {
      fprintf(stderr, "lane: %s\n", e.what());
      __atomic_store_n(&box.head.fault, 101, __ATOMIC_RELEASE);
      failed = true;
      kill(getpid(), SIGTERM);
    }
  });
  int got = 0;
  sigwait(&ends, &got);
  lane.request_stop();
  lane.join();
  return failed ? 3 : 0;
}

struct Times {
  std::vector<float> us;
};

struct Move {  // what the player will ask
  int layer, rows, pick[kRows];
  uint64_t routes;
};

// The cards' part of every route: [layers][rows][top][5120].
std::vector<float> parts_of(const Mini& mini, const std::vector<Rows>& layers, int share) {
  std::vector<float> parts(layers.size() * kRoutes * size_t(kHidden));
  Store store("");
  for (size_t i = 0; i < mini.keys.size(); ++i) store.put(mini, i, mini.keys[i].layer, mini.keys[i].expert);
  for (size_t l = 0; l < layers.size(); ++l) {
    std::map<int, Plain> experts;
    for (int route = 0; route < kRoutes; ++route) {
      const int e = layers[l].ids[route / kTop][route % kTop];
      if (!experts.count(e)) experts.emplace(e, Plain(store.at, *store.factors, layers[l].layer, e, share));
      std::vector<double> x(kHidden), y(kHidden);
      for (int k = 0; k < kHidden; ++k) x[k] = _cvtsh_ss(layers[l].x[route / kTop][k]);
      experts.at(e).add(x.data(), 1.0, y.data());
      std::copy(y.begin(), y.end(), parts.begin() + (l * kRoutes + route) * kHidden);
    }
  }
  return parts;
}

// What the cards keep of an expert, and of every route what that is.
struct Kept {
  int blocks;
  const std::vector<float> parts;  // none: nothing or all
};

int play(Box& box, const std::vector<Rows>& layers, long turns, double gap_us, bool broken, bool guess, bool mixed, const std::vector<Kept>& kept) {
  std::mt19937 dice(7);
  const auto upto = [&](int n) { return static_cast<int>(dice() % n); };
  const auto think = [&](long turn) {
    Move m{upto(static_cast<int>(layers.size())), 1 + upto(kRows), {}, 0};
    for (int& p : m.pick) p = upto(kRows);  // the same row twice is a turn like any other
    const int one_in = turn % 4 ? 12 : 1 + upto(6);  // few routes as in a round of writing, or many
    while (!m.routes)
      for (int k = 0; k < m.rows * kTop; ++k)
        if (upto(one_in) == 0) m.routes |= uint64_t(1) << k;
    return m;
  };
  std::map<std::pair<int, int>, Times> by;  // experts; rows or experts guessed
  Move next = think(1);
  std::vector<int> named;
  std::vector<double> want(kHidden), whole(kHidden);
  Table table{};  // as it came with the last answer
  uint32_t told = 0;
  const auto tell = [&](int layer, const std::vector<int>& experts) {
    box.ahead.layer = static_cast<uint16_t>(layer), box.ahead.experts = static_cast<uint16_t>(experts.size());
    std::copy(experts.begin(), experts.end(), box.ahead.expert);
    __atomic_store_n(&box.ahead.number, ++told, __ATOMIC_RELEASE);
  };
  double worst = 0, sum = 0;
  long rows_seen = 0, broken_turns = 0, noticed = 0, late = 0;  // late: a card would have given up
  const double began = now();
  for (long turn = 1; turn <= turns; ++turn) {
    const Move move = next;
    next = think(turn + 1);
    const Rows& from = layers[move.layer];
    const int rows = move.rows;
    const int* pick = move.pick;
    const uint64_t routes = move.routes;
    const std::vector<int> had = named;
    if (guess && upto(2)) {  // a layer that asks nothing tells its guess too, and rings nothing
      tell(from.layer, had);
      for (const double until = now() + 1e-6 * upto(30); now() < until;) _mm_pause();
    }
    named.clear();
    if (guess)
      for (int k = 0; k < next.rows * kTop && named.size() < kGuesses; ++k)
        if (next.routes >> k & 1) {
          const Rows& then = layers[next.layer];
          const int e = upto(4) ? then.ids[next.pick[k / kTop]][k % kTop] : then.ids[upto(kRows)][upto(kTop)];
          if (std::find(named.begin(), named.end(), e) == named.end()) named.push_back(e);
        }
    const bool wrong = broken && turn % 5 == 0;
    uint8_t keeps[kExperts];  // of every expert which of `kept`
    for (uint8_t& k : keeps) k = static_cast<uint8_t>(mixed ? upto(static_cast<int>(kept.size())) : turn % 2 ? 0 : kept.size() - 1);
    int blocks = 0, divided = 0;
    // The cards write in any order; the first writes the routes.
    int order[kCards] = {0, 1, 2, 3};
    std::shuffle(order, order + kCards, dice);
    for (const int c : order) {
      for (int r = 0; r < rows; ++r) std::memcpy(box.ask.x[c][r], from.x[pick[r]] + c * kQuarter, sizeof box.ask.x[c][r]);
      if (c) continue;
      box.ask.layer = from.layer, box.ask.rows = rows, box.ask.routes = wrong ? routes ^ 1 : routes;
      for (int r = 0; r < rows; ++r) std::memcpy(box.ask.expert + r * kTop, from.ids[pick[r]], sizeof from.ids[0]), std::memcpy(box.ask.weight + r * kTop, from.weights[pick[r]], sizeof from.weights[0]);
      if (wrong && box.ask.routes == 0) box.ask.routes = 2;
      bool counted[kExperts] = {};
      int asked = 0;
      for (int k = 0; k < rows * kTop; ++k) {
        const int e = box.ask.expert[k];
        box.ask.blocks[k] = static_cast<uint8_t>(kept[keeps[e]].blocks);
        if (box.ask.routes >> k & 1) ++asked, divided += !counted[e], blocks += counted[e] ? 0 : kept[keeps[e]].blocks, counted[e] = true;
      }
      box.ask.kind = mixed ? kind_of(divided, asked) : kKinds, box.ask.divided = divided;
    }
    if (turn > 1 && std::memcmp(&table, &box.answer.table, sizeof table)) return printf("turn %ld: the table changed after the answer\n", turn), 1;
    std::shuffle(order, order + kCards, dice);
    for (const int c : order) {
      if (upto(8) == 0)
        for (const double until = now() + 1e-6 * upto(5); now() < until;) _mm_pause();
      __atomic_store_n(&box.bell[c].turn, static_cast<uint32_t>(turn), __ATOMIC_RELEASE);
    }
    const double rung = now();
    if (guess) tell(layers[next.layer].layer, named);  // behind the bells, as the cards do
    for (int c = 0; c < kCards; ++c) {
      const Own own{static_cast<uint32_t>(turn), static_cast<uint32_t>(1000 * (175 + 38 * blocks) + upto(8000))};
      __atomic_store_n(reinterpret_cast<uint64_t*>(&box.own[turn & 1][c]), std::bit_cast<std::array<uint64_t, 8>>(own)[0], __ATOMIC_RELEASE);
    }
    while (__atomic_load_n(&box.answer.turn, __ATOMIC_ACQUIRE) != turn) {
      if (__atomic_load_n(&box.head.fault, __ATOMIC_ACQUIRE)) return printf("turn %ld: the lane stopped with fault %u\n", turn, box.head.fault), 1;
      if (now() - rung > 60.0) return printf("turn %ld: no answer in a minute\n", turn), 1;
      _mm_pause();
    }
    const double took = (now() - rung) * 1e6;
    table = box.answer.table;
    if (took > 0.5e6) ++late, printf("turn %ld: the answer came after %.1f s\n", turn, took * 1e-6);
    bool experts[kExperts] = {};
    double farthest = 0;
    for (int r = 0; r < rows; ++r) {
      std::fill(want.begin(), want.end(), 0.0), std::fill(whole.begin(), whole.end(), 0.0);
      for (int j = 0; j < kTop; ++j)
        if (routes >> (r * kTop + j) & 1) {
          experts[from.ids[pick[r]][j]] = true;
          const double w = from.weights[pick[r]][j];
          const Kept& cards = kept[keeps[from.ids[pick[r]][j]]];
          const float* card = cards.parts.empty() ? nullptr : cards.parts.data() + ((move.layer * size_t(kRows) + pick[r]) * kTop + j) * kHidden;
          for (int k = 0; k < kHidden; ++k) whole[k] += w * from.out[pick[r]][j][k];
          if (cards.blocks < kParts)
            for (int k = 0; k < kHidden; ++k) want[k] += w * (from.out[pick[r]][j][k] - (card ? card[k] : 0.0f));
        }
      double off = 0, all = 0;
      for (int k = 0; k < kHidden; ++k) {
        const double y = _cvtsh_ss(box.answer.y[k / kQuarter][r][k % kQuarter]);
        off += (y - want[k]) * (y - want[k]), all += mixed ? whole[k] * whole[k] : want[k] * want[k];
      }
      const double e = all > 0 ? std::sqrt(off / all) : off > 0 ? 1.0 : 0.0;
      if (!(e <= farthest)) farthest = e;
      if (!wrong) sum += e, ++rows_seen;
    }
    if (wrong) {
      ++broken_turns, noticed += !(farthest <= 1e-3);
    } else {
      if (!(farthest <= worst)) worst = farthest;
      if (!(farthest <= 1e-3)) return printf("turn %ld (%d rows, routes %llx, layer %d): error %.2e\n", turn, rows, (unsigned long long)routes, from.layer, farthest), 1;
    }
    const int right = static_cast<int>(std::count_if(had.begin(), had.end(), [&](int e) { return experts[e]; }));
    by[{static_cast<int>(std::count(experts, experts + kExperts, true)), guess ? right : rows}].us.push_back(static_cast<float>(took));
    if (gap_us > 0)
      for (const double until = now() + 1e-6 * gap_us * (dice() % 1000) / 500.0; now() < until;) _mm_pause();
  }
  printf("%ld turns in %.1f s, %ld rows: relative error of a row against FP64: largest %.2e, mean %.2e\n", turns, now() - began, rows_seen, worst, sum / rows_seen);
  if (broken) printf("%ld turns were asked wrongly, the check noticed %ld\n", broken_turns, noticed);
  printf("last bell to answer, us, middle (fastest) of the turns, by experts of the turn and %s\n", guess ? "how many of them had been guessed, 0 to 5" : "its rows, 1 to 6");
  for (int e = 1; e <= 8; ++e) {
    printf("%2d experts:", e);
    for (int r = !guess; r < kRows + !guess; ++r) {
      auto& v = by[{e, r}].us;
      if (v.size() < 5) {
        printf("  %16s", "-");
        continue;
      }
      std::sort(v.begin(), v.end());
      printf("  %7.0f (%6.0f)", v[v.size() / 2], v[0]);
    }
    puts("");
  }
  printf("the table at the end, quarters of a block for every expert, one row and more: ");
  for (int k = 0; k < kKinds; ++k) printf(" %d", table.quarters[k]);
  puts("");
  const bool ok = !late && worst <= 1e-3 && (!broken || (broken_turns > 0 && noticed == broken_turns));
  puts(ok ? "RIGHT" : "WRONG");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 7) return fprintf(stderr, "lane_play ROUTES RECORDS_DIR FOLDER LANE PLAYER_CPU TURNS [GAP_US] [break | guess | share=K | share=mixed]\n"), 2;
  try {
    const std::vector<char> raw = read_all(argv[1]);
    std::vector<Rows> layers(raw.size() / sizeof(Rows));
    if (layers.empty() || layers.size() * sizeof(Rows) != raw.size()) fail("the routes' file has another size");
    std::memcpy(static_cast<void*>(layers.data()), raw.data(), raw.size());
    const std::string how = argc > 8 ? argv[8] : "";
    const bool mixed = how == "share=mixed";
    std::vector<Kept> kept;
    kept.push_back({0, {}});
    for (const int k : mixed ? std::vector<int>{3, 11} : how.rfind("share=", 0) == 0 ? std::vector<int>{std::stoi(how.substr(6))} : std::vector<int>{})
      kept.push_back({k, parts_of(Mini(argv[2]), layers, k)});
    if (mixed) kept.push_back({kParts, {}});
    const std::string folder = argv[3], name = folder + "/lane_play.box";
    const int fd = open(name.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
    if (fd < 0 || ftruncate(fd, sizeof(Box))) fail("cannot make " + name);
    unlink(name.c_str());
    void* at = mmap(nullptr, sizeof(Box), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (at == MAP_FAILED) fail("no memory for the box");
    Box& box = *static_cast<Box*>(at);
    const pid_t child = fork();
    if (child < 0) fail("fork");
    if (child == 0) _exit(serve(box, argv[2], folder, argv[4]));
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(atoi(argv[5]), &set);
    if (sched_setaffinity(0, sizeof set, &set)) fail("the player's processor");
    int status = 0;
    while (!__atomic_load_n(&box.head.ready, __ATOMIC_ACQUIRE)) {
      if (waitpid(child, &status, WNOHANG) == child) fail("the lane ended before it was ready");
      usleep(1000);
    }
    const int rc = play(box, layers, atol(argv[6]), argc > 7 ? atof(argv[7]) : 0, how == "break", how == "guess", mixed, kept);
    kill(child, SIGTERM);
    waitpid(child, &status, 0);
    printf("the lane ended with %d\n", WIFEXITED(status) ? WEXITSTATUS(status) : -1);
    return rc ? rc : !(WIFEXITED(status) && WEXITSTATUS(status) == 0);
  } catch (const std::exception& e) {
    fprintf(stderr, "lane_play: %s\n", e.what());
    return 2;
  }
}
