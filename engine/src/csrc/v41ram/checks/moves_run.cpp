// SPDX-License-Identifier: Apache-2.0
// The keeper's thread and four movers as they are (keeper.cpp, mover.cpp), four processes, real shared memory and real routes; only the cards are
// played: their streams are threads that take their time, their memory remembers which expert's record lies where.
//   [PIECE=KIB] moves_run ROUTES.ids ROWS_IN_FILE FIRST_ROW STEPS PLACES KILLS SEED [WORDS for the keeper]
// PIECE: the movers copy in pieces and stand still while the round has an ask open, which it has for half of its time.
// Among WORDS, for the test itself: `chats=K,R`: K chats are written in turns of R rounds, each from a part of the file of its own, and the workers say whose
// a round is (chats.h), and borrow the pool at every change; `silent`: they do not say it; `kept`: nobody borrows the pool.
// Every `KILLS` times the four workers of a server are killed at a moment nobody chose, and four new ones come. A step in ten borrows the pool
// and gives it back with a few places more or fewer: the last ones have no memory then, and a copy into them is an error.
// Checked: every round finds the whole record under every place its table names, from its start to its end; no two copies into one place at once; the four
// cards have the same table at every step; the keeper has counted the last server's rounds; of several chats that are named, the one that borrows the pool is
// told what the experts are worth to it and not to another. Told at the end: how many experts a round missed, first and
// last tenth, against a set that never changes; and all together behind the first turn of every chat.
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "../chats.h"
#include "../counts.h"
#include "../keeper.h"
#include "../moves_file.h"
#include "../store.h"

using namespace v41ram;
struct MoverCuda { int (*memcpy_async)(void*, const void*, size_t, int, void*); int (*event_create)(void**, unsigned); int (*event_record)(void*, void*); int (*event_query)(void*); int (*event_destroy)(void*); int (*stream_wait_event)(void*, void*, unsigned); int (*set_device)(int); };
struct MoverPlace { const char* moves; int card, device, places, absent; uint64_t token; uint8_t* pool; const uint8_t* store; int32_t* table; int32_t* images; void* copies; double patience; const Box* box; size_t piece; int pieces; double grace; };
extern "C" {
const char* v41ram_mover_wrong(); size_t v41ram_mover_image_bytes();
int v41ram_mover_open(const MoverPlace*, const MoverCuda*, void**); int v41ram_mover_begin(void*, void*); int v41ram_mover_ask(void*, void*, int32_t*, double*);
int v41ram_mover_give_back(void*, void*, const int32_t*, int, const double*); int v41ram_mover_tell(void*, uint64_t*); int v41ram_mover_close(void*);
}

constexpr int kAll = kLayers * kExperts, kWords = kLayers * (kExperts + 1);
struct Common {  // between the test's processes
  std::atomic<uint64_t> wrong{0}; char words[400];
  std::atomic<uint32_t> done[kCards];       // rounds that have ended on card c
  std::atomic<uint64_t> alike[1 << 17];     // step -> hash of its table, by the first card
  std::atomic<uint32_t> missed[1 << 17], still[1 << 17];
};
static Common* common;
static void bad(const std::string& what) { uint64_t none = 0; if (common->wrong.compare_exchange_strong(none, 1)) std::snprintf(common->words, sizeof common->words, "%s", what.c_str()); std::_Exit(7); }

// ---- a played card ----
static std::mt19937_64 dice;
static std::atomic<int> usable;        // places with memory behind them now
static std::atomic<int> under_way{0};  // operations of any stream
constexpr int kAbsent = 9999;          // the table's word for "not there"
struct Moment { std::atomic<bool> passed{false}; };
struct Event { std::shared_ptr<Moment> last; std::mutex own; };
class Stream {
 public:
  explicit Stream(uint64_t seed) : rng_(seed), thread_([this] { run(); }) {}
  void push(std::function<void(std::mt19937_64&)> op) { under_way.fetch_add(1); { std::lock_guard l(own_); ops_.push_back(std::move(op)); } new_.notify_one(); }
 private:
  void run() { for (;;) { std::function<void(std::mt19937_64&)> op; { std::unique_lock l(own_); new_.wait(l, [&] { return !ops_.empty(); }); op = std::move(ops_.front()); ops_.pop_front(); } op(rng_); under_way.fetch_sub(1); } }
  std::mutex own_; std::condition_variable new_; std::deque<std::function<void(std::mt19937_64&)>> ops_; std::mt19937_64 rng_; std::thread thread_;
};
static void take_time(std::mt19937_64& rng, int most_us) { std::this_thread::sleep_for(std::chrono::microseconds(rng() % (most_us + 1))); }
static int places; static int my_card;  // the most places
static uint8_t* const kPool = reinterpret_cast<uint8_t*>(0x100000000000); static const uint8_t* const kStore = reinterpret_cast<const uint8_t*>(0x200000000000);  // only numbers: nothing lies there
static std::vector<std::atomic<int>> held(10000), readers(10000), writers(10000);
static std::vector<std::pair<int, size_t>> begun(10000);  // of a place: whose record is on its way there, how much of it has come. The stream's alone, and a borrower's after it
static size_t piece;
static int32_t on_card[kWords];
static int copy_us = 700;
static int fake_copy(void* to, const void* from, size_t bytes, int, void* stream) {
  auto* s = static_cast<Stream*>(stream); auto* at = static_cast<uint8_t*>(to);
  if (at >= kPool && at < kPool + size_t(places) * kRecord) {
    const size_t p = size_t(at - kPool) / kRecord, r = size_t(static_cast<const uint8_t*>(from) - kStore) / kRecord, into = size_t(at - kPool) % kRecord;
    if (into != size_t(static_cast<const uint8_t*>(from) - kStore) % kRecord || into + bytes > kRecord || (bytes != kRecord && (!piece || bytes > piece))) bad("a copy that is no record and no piece of one");
    const int layer = int(r / (kExperts * kCards)), card = int(r / kExperts % kCards), expert = int(r % kExperts);
    if (card != my_card || layer >= kLayers) bad("a record of another card");
    if (p >= size_t(usable.load())) bad("a copy into place " + std::to_string(p) + " of " + std::to_string(usable.load()));
    s->push([p, into, bytes, id = layer * kExperts + expert](std::mt19937_64& rng) {
      if (writers[p].fetch_add(1)) bad("two copies into one place at once");
      if (p >= size_t(usable.load())) bad("the memory of place " + std::to_string(p) + " went before a copy into it began");
      if (readers[p].load()) bad("a copy into a place that a round reads");
      if (into == 0) begun[p] = {id, 0};
      if (begun[p] != std::pair(id, into)) bad("a piece that does not follow the one before it");
      held[p] = -1; take_time(rng, int(copy_us * bytes / kRecord)); if (readers[p].load()) bad("a round began to read a place while it was written");
      if (p >= size_t(usable.load())) bad("the memory of place " + std::to_string(p) + " went while a copy wrote into it");
      if ((begun[p].second += bytes) == kRecord) held[p] = id;
      writers[p].fetch_sub(1);
    });
  } else {
    s->push([to, from, bytes](std::mt19937_64& rng) { take_time(rng, 30); std::memcpy(to, from, bytes); });  // read when the card gets there, as with page-locked memory
  }
  return 0;
}
static int fake_create(void** e, unsigned) { *e = new Event; return 0; }
static int fake_destroy(void* e) { delete static_cast<Event*>(e); return 0; }
static int fake_record(void* e, void* stream) { auto m = std::make_shared<Moment>(); { auto* x = static_cast<Event*>(e); std::lock_guard l(x->own); x->last = m; } static_cast<Stream*>(stream)->push([m](std::mt19937_64&) { m->passed = true; }); return 0; }
static int fake_query(void* e) { auto* x = static_cast<Event*>(e); std::lock_guard l(x->own); return !x->last || x->last->passed ? 0 : 600; }
static int fake_wait(void* stream, void* e, unsigned) { std::shared_ptr<Moment> m; { auto* x = static_cast<Event*>(e); std::lock_guard l(x->own); m = x->last; } if (m) static_cast<Stream*>(stream)->push([m](std::mt19937_64&) { while (!m->passed) std::this_thread::sleep_for(std::chrono::microseconds(20)); }); return 0; }
static int fake_device(int) { return 0; }

static void sure(int status) { if (status) bad(v41ram_mover_wrong()); }

struct Talk { uint32_t chats = 1, turn = 1; bool said = false, loans = true; };
static Talk talk;

// What each chat has used lately, as the test counts it: a use weighs a hundredth less with every round of the chat behind it.
struct Uses {
  std::vector<std::vector<double>> of; std::vector<int> rounds;
  explicit Uses(uint32_t chats) : of(chats, std::vector<double>(kAll)), rounds(chats) {}
  void round(uint32_t who, const uint16_t* ids, long rows_in_file, long at) {
    for (double& u : of[who]) u *= 0.99;
    for (int l = 0; l < kLayers; ++l) for (int i = 0; i < kRows * kTop; ++i) of[who][l * kExperts + ids[(size_t(l) * rows_in_file + at) * kTop + i]] += 1;
    ++rounds[who];
  }
  uint32_t nearest(const std::vector<double>& worth) const {  // whose uses the worth is most like, by the angle between them
    uint32_t best = 0; double most = -1;
    for (uint32_t c = 0; c < of.size(); ++c) { double both = 0, own = 1e-9; for (int i = 0; i < kAll; ++i) both += worth[i] * of[c][i], own += of[c][i] * of[c][i]; if (both / std::sqrt(own) > most) most = both / std::sqrt(own), best = c; }
    return best;
  }
};

// ---- a worker ----
static int worker(const char* dir, int card, uint64_t token, const uint16_t* ids, long rows_in_file, long first, uint32_t steps, uint64_t seed) {
  my_card = card; dice.seed(seed * 4 + card);
  for (auto& h : held) h = -2;
  const MoverCuda cuda{fake_copy, fake_create, fake_record, fake_query, fake_destroy, fake_wait, fake_device};
  Stream compute(seed + 100 + card), copies(seed + 200 + card), loan(seed + 300 + card);
  std::vector<int32_t> images(v41ram_mover_image_bytes() / 4);
  for (int32_t& w : on_card) w = kAbsent;
  std::mt19937_64 plan(seed);  // the same on all cards
  usable = places - int(plan() % 40);
  const std::string moves = std::string(dir) + "/moves";
  const Mapped map = [&] { const int fd = open((std::string(dir) + "/box").c_str(), O_RDWR); return Mapped(fd, sizeof(Box), true); }();
  Box& box = *reinterpret_cast<Box*>(map.data());
  const MoverPlace place{moves.c_str(), card, 0, usable.load(), kAbsent, token, kPool, kStore, on_card, images.data(), &copies, 60.0, &box, piece, 2 + int(seed % 2), double(seed % 3) * 50};
  const Mapped told_map = [&] { const int fd = open((std::string(dir) + "/chats").c_str(), O_RDWR); return Mapped(fd, sizeof(Chats), true); }();
  Chats& say = *reinterpret_cast<Chats*>(told_map.data());
  void* mover = nullptr; sure(v41ram_mover_open(&place, &cuda, &mover));
  std::vector<int32_t> table(kAll); std::vector<double> worth(kAll);
  void* mark = nullptr; fake_create(&mark, 0);
  std::vector<uint8_t> fixed(kAll); for (int l = 0; l < kLayers; ++l) for (int e = 0; e < places / kLayers; ++e) fixed[l * kExperts + e] = 1;
  int lent = 0; Uses uses(talk.chats);
  auto write_table = [&] { auto image = std::make_shared<std::vector<int32_t>>(kWords, kAbsent); for (int l = 0; l < kLayers; ++l) for (int e = 0; e < kExperts; ++e) (*image)[l * (kExperts + 1) + e] = table[l * kExperts + e];
    compute.push([image](std::mt19937_64&) { std::memcpy(on_card, image->data(), sizeof on_card); }); };
  for (uint32_t step = 1; step <= steps; ++step) {
    for (int c = 0; c < kCards; ++c) while (common->done[c].load() + 2 < step) { if (common->wrong) std::_Exit(7); std::this_thread::sleep_for(std::chrono::microseconds(50)); }
    const uint32_t turns = (step - 1) / talk.turn, who = turns % talk.chats;
    if (talk.said) say.now[card].word.store(uint64_t(step) << 32 | (who + 1), std::memory_order_release);
    if (talk.said && card == 0) say.round[seen_line(step)].store(uint64_t(step) << 32 | (who + 1), std::memory_order_release);
    sure(v41ram_mover_begin(mover, &compute));
    const uint64_t throw_ = plan();
    const bool prompt = talk.chats > 1 && (step - 1) % talk.turn == 0;  // a chat's turn begins with something to read
    if (!lent && talk.loans && (prompt || throw_ % 10 == 0)) {  // borrow for one to three steps
      lent = 1 + int(throw_ / 10 % 3);
      sure(v41ram_mover_ask(mover, &compute, table.data(), worth.data()));
      if (talk.said && talk.chats > 1 && uses.rounds[who] >= 50) if (const uint32_t of = uses.nearest(worth); of != who) bad("step " + std::to_string(step) + " of chat " + std::to_string(who + 1) + " is told what the experts are worth to chat " + std::to_string(of + 1));
    }
    if (lent) {  // some of the places nobody is shown in, and some whose expert gives way, take other experts
      std::vector<uint8_t> used(places); for (int32_t p : table) if (p != kAbsent) { if (p >= usable) bad("the pool is lent with an expert behind its end"); if (used[p]) bad("a place lent twice"); used[p] = 1; }
      for (int i = 0; i < 20; ++i) { const int id = int(plan() % kAll); if (table[id] != kAbsent) { used[table[id]] = 0; table[id] = kAbsent; } }
      fake_record(mark, &compute); fake_wait(&loan, mark, 0);
      std::vector<std::pair<int, int>> came;
      for (int p = 0; p < usable && came.size() < 25; ++p) if (!used[p]) { const int id = int(plan() % kAll); if (table[id] != kAbsent) continue; bool twice = false; for (auto& c : came) twice |= c.first == id; if (twice) continue; came.push_back({id, p}); }
      for (auto [id, p] : came) fake_copy(kPool + size_t(p) * kRecord, kStore + record_at(id / kExperts, card, id % kExperts), kRecord, 1, &loan);
      fake_record(mark, &loan); fake_wait(&compute, mark, 0);
      for (size_t i = 0; i < came.size(); ++i) if (i % 5) table[came[i].first] = came[i].second;  // one in five was fetched for nothing: its place holds what no table names
      write_table();
    }
    const long part = (rows_in_file - first) / talk.chats, round = long(turns / talk.chats) * talk.turn + (step - 1) % talk.turn;  // of this chat, from 0
    const long at = first + who * part + round * kRows;
    if ((round + 1) * kRows > part) bad("not enough rows for so many steps");
    if (talk.said && talk.chats > 1) uses.round(who, ids, rows_in_file, at);
    compute.push([&, step, at, card, seed](std::mt19937_64& rng) {
      std::vector<int> named; uint64_t hash = seed | 1;
      for (int l = 0; l < kLayers; ++l) for (int e = 0; e < kExperts; ++e) { const int p = on_card[l * (kExperts + 1) + e]; hash = (hash ^ uint64_t(p)) * 0x9e3779b97f4a7c15; hash ^= hash >> 31; if (p == kAbsent) continue; readers[p].fetch_add(1); if (held[p] != l * kExperts + e) bad("card " + std::to_string(card) + ", step " + std::to_string(step) + ": place " + std::to_string(p) + " holds " + std::to_string(held[p]) + ", its table says " + std::to_string(l * kExperts + e)); named.push_back(p); }
      uint64_t none = 0; if (!common->alike[step].compare_exchange_strong(none, hash) && none != hash) bad("step " + std::to_string(step) + ": card " + std::to_string(card) + " has another table");
      if (card == 0) {
        uint32_t missed = 0, still = 0;
        for (int l = 0; l < kLayers; ++l) { Seen& s = box.seen[seen_line(step)][l]; bool twice[kExperts] = {};
          for (int j = 0; j < kRows; ++j) for (int k = 0; k < kTop; ++k) { const int e = ids[(size_t(l) * rows_in_file + at + j) * kTop + k]; s.expert[j * kTop + k] = uint16_t(e); if (!twice[e]) { twice[e] = true; missed += on_card[l * (kExperts + 1) + e] == kAbsent; still += !fixed[l * kExperts + e]; } }
          s.rows = kRows; std::atomic_ref(s.round).store(step, std::memory_order_release); }
        common->missed[step] = missed; common->still[step] = still;
      }
      take_time(rng, 2000);
      std::atomic_ref(box.bell[card].turn).store(step);  // one ask: the last of the four that rings answers for the program
      bool all = true; for (Bell& b : box.bell) all &= std::atomic_ref(b.turn).load() == step;
      take_time(rng, 2000);
      if (all) std::atomic_ref(box.answer.turn).store(step);
      while (std::atomic_ref(box.answer.turn).load() != step) std::this_thread::sleep_for(std::chrono::microseconds(20));
      for (int l = 0; l < kLayers; ++l) for (int e = 0; e < kExperts; ++e) { const int p = on_card[l * (kExperts + 1) + e]; if (p != kAbsent && (held[p] != l * kExperts + e || p >= usable)) bad("a place changed or went under a round"); }
      for (int p : named) readers[p].fetch_sub(1);
      common->done[card] = step;
    });
    if (lent && --lent == 0) {
      for (int i = 0; i < 5; ++i) table[plan() % kAll] = kAbsent;
      const int now = places - int(plan() % 40);  // as when a chat takes pages from the pool's end or gives some back: nothing of the card's runs then
      for (int32_t& p : table) if (p != kAbsent && p >= now) p = kAbsent;
      while (under_way.load()) std::this_thread::sleep_for(std::chrono::microseconds(50));
      for (int p = now; p < usable; ++p) held[p] = -3;
      usable = now;
      write_table(); for (double& w : worth) w *= 0.99; sure(v41ram_mover_give_back(mover, &compute, table.data(), now, worth.data())); }
  }
  while (common->done[card].load() < steps) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  uint64_t told[4]; sure(v41ram_mover_tell(mover, told));
  if (card == 0) std::printf("  step %lu, %lu entries, %lu records brought by the mover, %lu experts shown\n", (unsigned long)told[0], (unsigned long)told[1], (unsigned long)told[2], (unsigned long)told[3]);
  std::fflush(stdout);
  sure(v41ram_mover_close(mover));
  std::_Exit(0);
}

static const Factors no_factors{};
int main(int argc, char** argv) {
  if (argc < 8) return 2;
  const long rows_in_file = atol(argv[2]), first = atol(argv[3]); const uint32_t steps = uint32_t(atol(argv[4])); places = atoi(argv[5]); const int kills = atoi(argv[6]); const uint64_t seed = strtoull(argv[7], nullptr, 10);
  if (steps >= 1 << 17) return 2;
  if (const char* kib = std::getenv("PIECE")) piece = size_t(atoi(kib)) << 10;
  const int fd = open(argv[1], O_RDONLY); const auto* ids = static_cast<const uint16_t*>(mmap(nullptr, size_t(kLayers) * rows_in_file * kTop * 2, PROT_READ, MAP_SHARED, fd, 0)); if (ids == MAP_FAILED) return 2;
  std::vector<std::string> words_of_keeper;
  for (int i = 8; i < argc; ++i) {
    const std::string word = argv[i];
    if (std::sscanf(argv[i], "chats=%u,%u", &talk.chats, &talk.turn) == 2) { if (!talk.chats || !talk.turn) return 2; talk.said = true; }
    else if (word == "silent") talk.said = false;  // behind chats=
    else if (word == "kept") talk.loans = false;
    else words_of_keeper.push_back(word);
  }
  common = new (mmap(nullptr, sizeof(Common), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0)) Common;
  char folder[] = "/dev/shm/moves-run-XXXXXX"; if (!mkdtemp(folder)) return 2;
  dice.seed(seed);
  std::vector<std::vector<pid_t>> servers;
  // The servers are made before the keeper's thread starts (a fork copies only one thread); each waits for its word.
  auto* go = static_cast<std::atomic<int>*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0));
  for (int s = 0; s <= kills; ++s) { servers.emplace_back(); for (int c = 0; c < kCards; ++c) { const pid_t pid = fork(); if (pid == 0) { while (go->load() < s + 1) usleep(1000); worker(folder, c, seed * 1000 + s + 1, ids, rows_in_file, first, steps, seed + s); } servers.back().push_back(pid); } }
  int failed = 0;
  {
    const Mapped map = new_shared(std::filesystem::path(folder) / "box", sizeof(Box)); Box& box = *reinterpret_cast<Box*>(map.data());
    Waiting waiting(box, 1); std::string words = std::string("state=") + folder + "/use.bin"; for (const std::string& word : words_of_keeper) words += " " + word;
    std::jthread keeper([&](std::stop_token stop) { try { run_keeper(Duty{folder, box, nullptr, no_factors, words, waiting, stop}); } catch (const std::exception& e) { bad(std::string("the keeper: ") + e.what()); } });
    while (std::atomic_ref(box.head.ready).load() == 0) usleep(1000);
    const Counting counts(folder);
    const auto counted = [&] { return std::atomic_ref(counts->cards.layers).load(); };  // forty a round that the keeper read while the pool was not lent
    uint64_t before = 0;
    for (int s = 0; s <= kills && !failed; ++s) {
      before = counted();
      for (auto& d : common->done) d = 0;
      for (auto& a : common->alike) a = 0;
      go->store(s + 1);
      std::vector<pid_t> living = servers[s];
      if (s < kills) { usleep(200000 + dice() % 3000000); for (pid_t p : living) { kill(p, SIGKILL); usleep(dice() % 3000); } }
      for (pid_t p : living) { int how = 0; waitpid(p, &how, 0); if (s == kills && how) failed = 1; }
      if (common->wrong) failed = 1;
      if (s < kills) std::printf("server %d killed at step %u\n", s + 1, common->done[0].load());
    }
    for (auto& s : servers) for (pid_t p : s) if (failed) kill(p, SIGKILL);
    if (common->wrong) { std::printf("WRONG: %s\n", common->words); failed = 1; }
    keeper.request_stop();
    keeper.join();
    const double read = double(counted() - before) / kLayers;
    if (!failed && read < steps / 2.0) { std::printf("WRONG: the keeper read %.1f of the last server's %u rounds\n", read, steps); failed = 1; }
    if (!failed) std::printf("the keeper read %.1f of the last server's %u rounds, and the others while the pool was lent\n", read, steps);
  }
  if (!failed) { double a = 0, b = 0, f = 0; const uint32_t tenth = std::max(1u, steps / 10); for (uint32_t i = 1; i <= tenth; ++i) a += common->missed[i], b += common->missed[steps + 1 - i], f += common->still[steps + 1 - i];
    double all = 0; const uint32_t begin = std::min(steps - 1, talk.chats * talk.turn); for (uint32_t i = begin + 1; i <= steps; ++i) all += common->missed[i];
    std::printf("RIGHT: %u steps, %d servers killed; missed a round: first tenth %.0f, last tenth %.0f, behind the first %u rounds %.1f; the first %d experts of every layer would miss %.0f there\n", steps, kills, a / tenth, b / tenth, begin, all / (steps - begin), places / kLayers, f / tenth); }
  std::error_code none; std::filesystem::remove_all(folder, none);
  return failed;
}
