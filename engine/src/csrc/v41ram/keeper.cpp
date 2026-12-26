// SPDX-License-Identifier: Apache-2.0
// See keeper.h.
#include "keeper.h"

#include <sched.h>
#include <sys/prctl.h>
#include <time.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "chats.h"
#include "counts.h"
#include "moves_file.h"
#include "rule.h"
#include "store.h"

namespace v41ram {
namespace {

using Clock = std::chrono::steady_clock;
using Core = moves::Keeper<MoveSizes, MovesFile>;
using Use = Rule<kLayers, kExperts>;
namespace fs = std::filesystem;

struct Options {
  Pace pace;
  float forget = Use::kForget;
  int core = -1;
  bool tell = false;
  std::optional<fs::path> state;
};

Options options(const std::string& words) {
  Options o;
  std::istringstream in(words);
  for (std::string word; in >> word;) {
    const size_t is = word.find('=');
    const std::string name = word.substr(0, is), value = is == std::string::npos ? "" : word.substr(is + 1);
    size_t used = 0;
    if (name == "state" && fs::path(value).is_absolute()) o.state = value, used = value.size();
    else if (name == "spare") o.pace.spare = std::stoi(value, &used);
    else if (name == "depth") o.pace.depth = std::stoi(value, &used);
    else if (name == "margin") o.pace.margin = std::stof(value, &used);
    else if (name == "hurry") o.pace.hurry = std::stof(value, &used);
    else if (name == "most") o.pace.most = std::stoi(value, &used);
    else if (name == "forget") o.forget = std::stof(value, &used);
    else if (name == "core") o.core = std::stoi(value, &used);
    else if (name == "tell") o.tell = std::stoi(value, &used) != 0;
    else throw std::runtime_error("no such option of the keeper: " + word);
    if (used != value.size()) throw std::runtime_error("not a value: " + word);
  }
  if (o.pace.spare < 1 || o.pace.depth < 1 || o.pace.depth > 64 || !(o.pace.margin >= 0) || !(o.forget > 0.9f && o.forget < 1))
    throw std::runtime_error("the keeper needs spare and depth of 1 or more (depth 64 at most), a margin of 0 or more and a speed of forgetting between 0.9 and 1");
  if (!(o.pace.hurry >= 0 && o.pace.hurry <= 1e6f) || o.pace.most < o.pace.spare) throw std::runtime_error("the keeper needs hurry= as a number of rows, 0 or more, and most= no smaller than spare=");
  return o;
}

// The user's own file: what was used how much over a long time.
struct StateFile {
  uint32_t magic = 0x55344d56, version = 1;
  Use::Long use;
};
Use::Long read_state(const std::optional<fs::path>& path) {
  if (!path || !fs::exists(*path)) return {};
  auto file = std::make_unique<StateFile>();
  std::ifstream in(*path, std::ios::binary);
  if (fs::file_size(*path) != sizeof(StateFile) || !in.read(reinterpret_cast<char*>(file.get()), sizeof(StateFile)) || file->magic != StateFile{}.magic || file->version != 1)
    throw std::runtime_error(path->string() + " is not a file of the keeper's: move it away to begin anew");
  return file->use;
}
void write_state(const std::optional<fs::path>& path, const Use::Long& use) {
  if (!path) return;
  fs::create_directories(path->parent_path());
  auto file = std::make_unique<StateFile>();
  file->use = use;
  const fs::path fresh = path->string() + ".new";
  std::ofstream out(fresh, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(file.get()), sizeof(StateFile));
  out.close();
  if (!out) throw std::runtime_error("cannot write " + fresh.string());
  fs::rename(fresh, *path);
}

struct Tally {  // of rounds
  long layers = 0, rows = 0, experts = 0, missed = 0, brought = 0, hurried = 0;  // `hurried`: of those brought.
  // `layers`: forty a round; `missed`: not on the cards, as far as the keeper knows
  void add(const Tally& o) { layers += o.layers, rows += o.rows, experts += o.experts, missed += o.missed, brought += o.brought, hurried += o.hurried; }
  std::string words() const {
    if (layers < kLayers) return "no round";
    const double rounds = double(layers) / kLayers;
    char text[240], hurry[40] = "";
    if (hurried) std::snprintf(hurry, sizeof hurry, ", %.1f of them in a hurry", double(hurried) / rounds);
    std::snprintf(text, sizeof text, "%.0f rounds, each %.2f rows, %.0f experts, %.1f of them not on the cards, %.1f brought%s", rounds, double(rows) / double(layers), double(experts) / rounds, double(missed) / rounds, double(brought) / rounds, hurry);
    return text;
  }
};

class Program {
 public:
  Program(const Duty& duty, MovesFile& file, Chats& chats, int fd, const Options& o) : box_(duty.box), file_(file), chats_(chats), counts_(duty.dir), fd_(fd), options_(o), core_(std::make_unique<Core>(file)), rule_(std::make_unique<Use>(read_state(o.state), o.forget)), mover_(o.pace) {}

  bool turn(Clock::time_point now) {  // one look at everything; whether there was anything to do
    bool did = false;
    if (now >= watch_) {
      watch_ = now + std::chrono::milliseconds(20);
      did = watch();
    }
    if (core_->closed()) return did;
    if (follow()) did = true;
    if (read_rounds()) did = true, wrote_ = now, spent_ = spent();
    if (answer_.layers && now - wrote_ > std::chrono::seconds(1)) pause();
    if (core_->hear_loan()) {
      read_rounds();
      follow();
      borrower_ = rule_->chat();
      core_->answer(Worth{*rule_});
      return true;
    }
    while (core_->read_back()) {
      did = true;
      if (!core_->keeping()) continue;
      rule_->set(borrower_, [&](int id) { return core_->worth_back(id); });
      mover_.changed(*core_, *rule_);
    }
    while (const auto shown = core_->show_landed()) mover_.changed(*core_, *rule_, shown->layer), did = true;
    while (core_->free_ended()) did = true;
    if (core_->keeping()) {
      const uint64_t before = mover_.hurried();
      const int begun = mover_.decide(*core_, *rule_);
      answer_.brought += begun, answer_.hurried += long(mover_.hurried() - before);
      more(counts_->cards.brought, uint64_t(begun));
      now_is(counts_->cards.places, uint64_t(core_->places()));  // a loan may have come back with another number
      did |= begun > 0;
    }
    if (core_->unpublished()) core_->publish();
    if (now >= save_) save(now);
    return did;
  }
  void end() {
    write_state(options_.state, rule_->known());
    if (!core_->closed()) over("stops while a server is served");
  }

 private:
  struct Worth {
    const Use& rule;
    float operator[](int id) const { return rule.worth(id); }
  };
  bool follow() {  // the chat that is written or read now
    if (!rule_->turn_to(chats_.newest())) return false;
    mover_.changed(*core_, *rule_);
    return true;
  }
  bool watch() {
    const auto holder = [this](int card) { return seat_holder(fd_, card); };
    if (core_->close_if_gone(holder)) {
      over("a worker is gone: the server is over");
      write_state(options_.state, rule_->known());
      now_is(counts_->cards.places, 0);
      return true;
    }
    if (!core_->closed()) return false;
    // The rounds of the last server must not be read as the new one's: cleared before its workers are let in.
    if (!cleared_) {
      std::memset(static_cast<void*>(box_.seen), 0, sizeof box_.seen);
      chats_.clear();
      next_.fill(1);
      cleared_ = true;
    }
    if (!core_->try_open(holder)) return false;
    cleared_ = false;
    rule_->forget_chats();
    mover_.changed(*core_, *rule_);
    answer_ = all_ = {};
    save_ = Clock::now() + kSaves;
    now_is(counts_->cards.places, uint64_t(core_->places()));
    char forgets[160];
    const int n = std::snprintf(forgets, sizeof forgets, "; a use counts %g a row later", double(options_.forget));
    if (options_.pace.hurry > 0) std::snprintf(forgets + n, sizeof forgets - size_t(n), "; a move worth one more use in %g rows does not stand still, up to %d places empty", double(options_.pace.hurry), options_.pace.most);
    say("serves four cards with " + std::to_string(core_->places()) + " places, " + std::to_string(options_.pace.spare) + " of them spare" + forgets);
    return true;
  }
  bool read_rounds() {  // card 0 writes every layer's routes of every round in passing (mailbox.h, Seen)
    bool did = false;
    for (int layer = 0; layer < kLayers; ++layer) {
      for (;;) {
        Seen& seen = box_.seen[seen_line(next_[layer])][layer];
        const uint32_t round = std::atomic_ref(seen.round).load(std::memory_order_acquire);
        if (round < next_[layer]) break;  // not yet
        uint16_t experts[kRoutes];
        std::memcpy(experts, seen.expert, sizeof experts);
        const uint32_t rows = seen.rows;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (round > next_[layer] || std::atomic_ref(seen.round).load(std::memory_order_relaxed) != round) {  // the ring has gone round while we slept: on with what it holds now
          next_[layer] = round > next_[layer] ? round : next_[layer] + 1;
          continue;
        }
        if (rows < 1 || rows > kRows) throw std::runtime_error("round " + std::to_string(round) + " of layer " + std::to_string(layer) + " says " + std::to_string(rows) + " rows");
        for (uint32_t i = 0; i < rows * kTop; ++i) if (experts[i] >= kExperts) throw std::runtime_error("no expert " + std::to_string(experts[i]) + " in layer " + std::to_string(layer));
        if (core_->keeping()) count(layer, experts, int(rows));  // while the pool is lent the keeper does not know who is there
        rule_->seen(chats_.of(round), layer, experts, int(rows), kTop);
        mover_.changed(*core_, *rule_, layer);
        ++next_[layer];
        did = true;
      }
    }
    return did;
  }
  void save(Clock::time_point now) {
    save_ = now + kSaves;
    write_state(options_.state, rule_->known());
  }
  void count(int layer, const uint16_t* experts, int rows) {
    if (answer_.layers == 0) before_ = spent();
    if (answer_.layers == 0) answer_.brought = answer_.hurried = 0;  // what came while nobody wrote belongs to no round
    std::array<bool, kExperts> twice{};
    const uint8_t* const stands = &core_->stands()[size_t(layer) * kExperts];
    Tally one{.layers = 1, .rows = rows};
    for (int i = 0; i < rows * kTop; ++i) {
      if (std::exchange(twice[experts[i]], true)) continue;
      ++one.experts;
      one.missed += stands[experts[i]] != Core::kHere;
    }
    answer_.add(one);
    more(counts_->cards.layers, 1), more(counts_->cards.experts, uint64_t(one.experts)), more(counts_->cards.missed, uint64_t(one.missed));
  }
  void pause() {  // an answer is written
    if (options_.tell) say(answer_.words() + link());
    all_.add(std::exchange(answer_, {}));
  }
  using Times = std::array<uint64_t, moves::kSpent>;
  Times spent() const {  // card 0's; the four do the same
    Times t{};
    for (int i = 0; i < moves::kSpent; ++i) t[size_t(i)] = file_.card[0].spent[i].load(moves::kRelaxed);
    return t;
  }
  std::string link() const {  // while the answer was written
    double t[moves::kSpent] = {}, all = 0;
    for (int i = 0; i < moves::kSpent; ++i) t[i] = double(spent_[size_t(i)] - before_[size_t(i)]);
    for (int i = 0; i < moves::kCalls; ++i) all += t[i];
    if (all <= 0) return "";
    char text[200];
    std::snprintf(text, sizeof text, "; card 0's copies: %.0f %% of the time under way, %.0f %% still for asks, %.0f %% lost, %.0f %% nothing to bring; %.0f %% in long calls", 100 * t[moves::kCopying] / all,
                  100 * t[moves::kStill] / all, 100 * t[moves::kLost] / all, 100 * t[moves::kNothing] / all, 100 * t[moves::kCalls] / all);
    return text;
  }
  void over(const std::string& why) {
    all_.add(std::exchange(answer_, {}));
    say(why + "; " + all_.words());
  }
  void say(const std::string& what) const {
    std::printf("v41ram keeper: %s\n", what.c_str());
    std::fflush(stdout);
  }

  static constexpr std::chrono::minutes kSaves{10};
  Box& box_;
  const MovesFile& file_;
  Chats& chats_;
  const Counting counts_;
  int fd_;
  Options options_;
  std::unique_ptr<Core> core_;
  std::unique_ptr<Use> rule_;
  Mover<MoveSizes, Core> mover_;
  uint32_t borrower_ = 0;  // the chat that the pool is lent to
  std::array<uint32_t, kLayers> next_{};  // round of each layer
  bool cleared_ = false;
  Clock::time_point watch_{}, save_{}, wrote_{};
  std::array<uint64_t, moves::kSpent> before_{}, spent_{};  // the mover's times when the answer began and at its last round
  Tally answer_, all_;  // since the last pause, and of the server's whole life
};

struct Descriptor {
  int fd;
  explicit Descriptor(const fs::path& path) : fd(open(path.c_str(), O_RDWR | O_CLOEXEC)) {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), path.string());
  }
  Descriptor(const Descriptor&) = delete;
  ~Descriptor() { close(fd); }
};

}  // namespace

void run_keeper(const Duty& duty) {
  const Options o = options(duty.words);
  if (o.core >= 0) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(o.core, &one);
    if (sched_setaffinity(0, sizeof one, &one)) throw std::system_error(errno, std::generic_category(), "core " + std::to_string(o.core));
  }
  prctl(PR_SET_TIMERSLACK, 1000);  // a nap of 100 us is one of 100 us
  const Mapped map = new_shared(duty.dir / "moves", sizeof(MovesFile));
  const Descriptor file(duty.dir / "moves");
  MovesFile& words = *reinterpret_cast<MovesFile*>(map.data());
  const Mapped told = new_shared(duty.dir / "chats", sizeof(Chats));
  Program program(duty, words, *reinterpret_cast<Chats*>(told.data()), file.fd, o);
  words.magic.at.store(moves::kMagic, std::memory_order_release);
  duty.waiting.count_down();

  Clock::time_point busy = Clock::now();
  while (!duty.stop.stop_requested()) {
    const Clock::time_point now = Clock::now();
    if (program.turn(now)) {
      busy = now;
      continue;
    }
    // While a chat is written something happens every few hundred microseconds; when nothing has for a while, nobody minds a millisecond.
    const timespec nap{0, now - busy < std::chrono::milliseconds(200) ? 100'000 : 1'000'000};
    nanosleep(&nap, nullptr);
  }
  program.end();
}

}  // namespace v41ram
