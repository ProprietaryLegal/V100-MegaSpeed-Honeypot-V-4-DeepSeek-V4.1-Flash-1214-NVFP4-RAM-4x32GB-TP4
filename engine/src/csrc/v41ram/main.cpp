// SPDX-License-Identifier: Apache-2.0
// v41ram: holds every routed expert in shared memory, once for all, and runs the processor's side of a four-card server. See kHelp.
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

#include "counts.h"
#include "part.h"
#include "store.h"
#if __has_include("lane.h")
#include "lane.h"
#define V41RAM_LANE 1
#endif
#if __has_include("keeper.h")
#include "keeper.h"
#define V41RAM_KEEPER 1
#endif

using namespace v41ram;
using std::string;

namespace {

constexpr const char* kHelp = R"(v41ram --dir DIR [--packs DIR] [--lane WORDS] [--keeper WORDS]
  Holds the 15,360 routed experts in shared memory and runs the processor's side of a four-card server. Ends on SIGTERM.
  DIR/store   the experts in the order the cards read them, 279 GB. Made from the packs when it is not there; it stays when the program
              ends, so the next start takes a moment; rm DIR/store frees the memory. It may be a link to another folder's.
  DIR/box     what the cards and this program say to each other, new at every start. The number at byte 8 becomes 1 when all is ready.
  One program a folder.
  --packs DIR         the experts as the converter wrote them (manifest.json and Lnn-rN-hot.bin, -cold.bin)
  --lane WORDS        compute the experts the cards do not hold; WORDS are the lane's own options, "" for none
  --keeper WORDS      decide which experts the cards hold; its own options
  --box-node 0        the memory node of the box: the one the cards hang on
making a store:
  --threads N         as many as the processor has when it is left out
  --layers 0,3,17-20  only these, for a test
  --nodes readers     the rule. With two memory nodes: what cards 0 and 1 hold in the first and 2 and 3 in the second, as --lane .../halves=2
                      reads it; what a node has no room for goes to the other, page by page. Else all nodes in turn
  --nodes readers=69,100  so many percent of each half in its own node, for a trial
  --nodes 0,1,1       runs of 2 MB on these nodes in turn, for a trial
  --fill-only         end when it stands
  --hold              then stay and keep it locked in RAM, without a box, until SIGTERM. What nobody touches Linux moves into its swap file;
                      while a server runs its workers hold the store themselves. Other programs may use the folder meanwhile
checking one:
  --digests           print the SHA-256 of every card's part of every layer
  --verify FILE       compare them with such a list; ends with 0 when all are equal
v41ram counts --dir DIR
                      what the program in this folder has done since it began, one line of JSON. Computed, in rounds of writing and (prompt_) in prompts:
                      turns, experts, routes, milliseconds. Seen by the keeper: layers of rounds, the experts they asked for, how many of them were not
                      on the cards, how many were brought, the places there are. shared_: how much of the missing experts the cards computed themselves,
                      in blocks of an eighteenth, how long they and the program took, how long the last card waited; the table it goes by. Sums only
v41ram one            a record of the pack on stdin, a record of the store and its two factors on stdout
v41ram --version
)";

struct Options {
  std::filesystem::path dir;
  std::optional<std::filesystem::path> packs;
  Making making;
  bool fill_only = false, hold = false, digests = false;
  std::optional<std::filesystem::path> verify;
  int box_node = 0;
  std::optional<string> lane, keeper;
};

int whole_number(const string& text, int least, int most) {
  size_t used = 0;
  const int n = std::stoi(text, &used);
  if (used != text.size() || n < least || n > most) throw std::runtime_error("not a number from " + std::to_string(least) + " to " + std::to_string(most) + ": " + text);
  return n;
}

std::vector<int> number_list(const string& text, int most) {  // 0,3,17-20
  std::vector<int> all;
  std::stringstream in(text);
  for (string item; std::getline(in, item, ',');) {
    const size_t dash = item.find('-');
    const int from = whole_number(item.substr(0, dash), 0, most);
    const int to = dash == string::npos ? from : whole_number(item.substr(dash + 1), from, most);
    for (int n = from; n <= to; ++n) all.push_back(n);
  }
  if (all.empty()) throw std::runtime_error("no numbers in: " + text);
  return all;
}

uint64_t layer_mask(const string& text) {
  uint64_t mask = 0;
  for (const int l : number_list(text, kLayers - 1)) mask |= uint64_t(1) << l;
  return mask;
}

decltype(Making::place) place(const string& text) {
  if (text == "readers") return ByRoom{};
  if (!text.starts_with("readers=")) return InTurn{number_list(text, 63)};
  const std::vector<int> percent = number_list(text.substr(8), 100);
  if (percent.size() != 2) throw std::runtime_error("two shares in percent, not " + text);
  return Shares{{percent[0], percent[1]}};
}

Options options(const std::vector<string>& args) {
  Options o;
  o.making.threads = std::max(1u, std::thread::hardware_concurrency());
  for (size_t i = 0; i < args.size(); ++i) {
    const string& name = args[i];
    if (bool* const word = name == "--fill-only" ? &o.fill_only : name == "--hold" ? &o.hold : name == "--digests" ? &o.digests : nullptr) {
      *word = true;
      continue;
    }
    if (++i == args.size()) throw std::runtime_error("no such option, or nothing behind it: " + name);
    const string& value = args[i];
    if (name == "--dir") o.dir = value;
    else if (name == "--packs") o.packs = value;
    else if (name == "--layers") o.making.layers = layer_mask(value);
    else if (name == "--nodes") o.making.place = place(value);
    else if (name == "--verify") o.verify = value;
    else if (name == "--threads") o.making.threads = whole_number(value, 1, 1024);
    else if (name == "--box-node") o.box_node = whole_number(value, 0, 63);
    else if (name == "--lane") o.lane = value;
    else if (name == "--keeper") o.keeper = value;
    else throw std::runtime_error("no such option: " + name + " " + value);
  }
  if (o.dir.empty()) throw std::runtime_error("--dir is needed");
#ifndef V41RAM_LANE
  if (o.lane) throw std::runtime_error("this program was built without lane.cpp");
#endif
#ifndef V41RAM_KEEPER
  if (o.keeper) throw std::runtime_error("this program was built without keeper.cpp");
#endif
  return o;
}

int version() {
#ifdef V41RAM_LANE
  constexpr const char* lane = "with";
#else
  constexpr const char* lane = "without";
#endif
#ifdef V41RAM_KEEPER
  constexpr const char* keeper = "with";
#else
  constexpr const char* keeper = "without";
#endif
  std::printf("v41ram: store of version %u, box of version %u, %s the lane, %s the keeper\n", kStoreVersion, kVersion, lane, keeper);
  return 0;
}

int one() {
  auto* raw = static_cast<uint8_t*>(std::aligned_alloc(kPage, (kRawRecord + kPage - 1) / kPage * kPage));
  auto* out = static_cast<uint8_t*>(std::aligned_alloc(kPage, (kRecord + kPage - 1) / kPage * kPage));
  float factors[2];
  while (const size_t n = std::fread(raw, 1, kRawRecord, stdin)) {
    if (n != kRawRecord) throw std::runtime_error("not a whole record");
    record(raw, out, factors);
    if (std::fwrite(out, 1, kRecord, stdout) != kRecord || std::fwrite(factors, 1, sizeof factors, stdout) != sizeof factors)
      throw std::runtime_error("cannot write");
  }
  return 0;
}

struct Descriptor {
  int fd;
  Descriptor(int fd, const string& name) : fd(fd) {
    if (fd < 0) throw std::system_error(errno, std::generic_category(), name);
  }
  Descriptor(const Descriptor&) = delete;
  ~Descriptor() { close(fd); }
};

int check(const Options& o, const Store& store) {
  const std::vector<string> found = digests(store, o.making.threads);
  if (o.digests)
    for (const string& line : found) std::puts(line.c_str());
  if (!o.verify) return 0;
  std::ifstream in(*o.verify);
  std::vector<string> wanted;
  for (string line; std::getline(in, line);)
    if (!line.empty() && line[0] != '#') wanted.push_back(line);
  if (wanted.empty()) throw std::runtime_error("no digests in " + o.verify->string());
  int wrong = 0;
  for (const string& line : wanted)
    if (std::ranges::find(found, line) == found.end()) ++wrong, std::fprintf(stderr, "v41ram: the store differs: %s\n", line.substr(0, line.rfind(' ')).c_str());
  std::printf("v41ram: %zu parts of the store compared, %d differ\n", wanted.size(), wrong);
  return wrong || found.size() != wanted.size() ? 1 : 0;
}

// Locks the store in RAM until SIGTERM. A process may lock only so much (ulimit -l), so as many as it takes share it.
int hold(const Store& store, int threads) {
  struct Piece {
    size_t at, bytes;
  };
  constexpr size_t kPiece = size_t(256) << 20, kMost = 16;
  std::vector<Piece> pieces;
  const auto add = [&](size_t from, size_t to) {
    for (size_t at = from; at < to; at += kPiece) pieces.push_back({at, std::min(kPiece, to - at)});
  };
  for (int l = 0; l < kLayers; ++l)
    if (store.seal().layers >> l & 1) add(record_at(l, 0, 0), record_at(l + 1, 0, 0));
  add(kStoreBytes, kStoreFile);
  rlimit limit;
  if (getrlimit(RLIMIT_MEMLOCK, &limit)) throw std::system_error(errno, std::generic_category(), "getrlimit");
  const size_t each = limit.rlim_cur / kPiece, processes = each ? (pieces.size() + each - 1) / each : kMost + 1;
  if (processes > kMost)
    throw std::runtime_error("a process may lock " + std::to_string(limit.rlim_cur >> 20) + " MiB of RAM, too little for the store; more for this shell: sudo prlimit --pid $$ --memlock=unlimited");

  sigset_t ends;
  sigemptyset(&ends);
  for (const int s : {SIGTERM, SIGINT, SIGHUP, SIGCHLD}) sigaddset(&ends, s);
  sigprocmask(SIG_BLOCK, &ends, nullptr);
  const auto began = std::chrono::steady_clock::now();
  int done[2];
  if (pipe(done)) throw std::system_error(errno, std::generic_category(), "pipe");
  std::vector<pid_t> pids;
  const pid_t parent = getpid();
  for (size_t i = 0; i < processes; ++i) {
    const pid_t pid = fork();
    if (pid < 0) throw std::system_error(errno, std::generic_category(), "fork");
    if (pid) {
      pids.push_back(pid);
      continue;
    }
    prctl(PR_SET_PDEATHSIG, SIGKILL);  // it goes when this program goes, however that ends
    if (getppid() != parent) _exit(1);
    sigprocmask(SIG_UNBLOCK, &ends, nullptr);
    std::atomic<size_t> next = i;  // the pieces i, i + processes, i + 2 processes ...
    std::atomic<int> wrong = 0;
    {
      std::vector<std::jthread> team;
      for (int t = 0; t < std::max(1, threads / int(processes)); ++t)
        team.emplace_back([&] {
          for (size_t n; !wrong && (n = next.fetch_add(processes)) < pieces.size();)
            if (mlock(store.records() + pieces[n].at, pieces[n].bytes)) wrong = errno;
        });
    }
    if (wrong) std::fprintf(stderr, "v41ram: mlock: %s\n", std::strerror(wrong)), _exit(1);
    if (write(done[1], "", 1) != 1) _exit(1);
    close(done[1]);
    for (;;) pause();
  }
  close(done[1]);
  size_t locked = 0;
  for (char byte; read(done[0], &byte, 1) == 1;) ++locked;  // until every process has written, or ended
  int got = SIGCHLD;
  if (locked == processes) {
    size_t bytes = 0;
    for (const Piece& piece : pieces) bytes += piece.bytes;
    std::printf("v41ram %d: %.1f GB of the store locked in RAM by %zu processes in %.1f s\n", int(getpid()), double(bytes) / 1e9, processes,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count());
    std::fflush(stdout);
    sigwait(&ends, &got);
  }
  for (const pid_t pid : pids) kill(pid, SIGKILL);
  for (const pid_t pid : pids) waitpid(pid, nullptr, 0);  // letting go of 90 GB takes seconds: when this program has ended, the memory is free
  if (got == SIGCHLD) throw std::runtime_error("a process that held a part of the store in RAM ended");
  return 0;
}

// What the program in this folder has done since it began, as one line of JSON.
int counts(const std::filesystem::path& dir) {
  if (!std::filesystem::exists(dir / "counts")) throw std::runtime_error("no program has counted anything in " + dir.string());
  const Counting all(dir);
  const auto ms = [](const Counts::Work& w) { return double(w.nanoseconds) / 1e6; };
  const auto n = [](uint64_t v) { return static_cast<unsigned long long>(v); };
  std::printf("{\"turns\": %llu, \"experts\": %llu, \"routes\": %llu, \"ms\": %.3f, \"prompt_turns\": %llu, \"prompt_experts\": %llu, \"prompt_routes\": %llu, "
              "\"prompt_ms\": %.3f, \"card_layers\": %llu, \"card_experts\": %llu, \"card_missed\": %llu, \"brought\": %llu, \"places\": %llu, "
              "\"shared_turns\": %llu, \"shared_blocks\": %llu, \"shared_cards_ms\": %.3f, \"shared_program_ms\": %.3f, \"shared_waited_ms\": %.3f, "
              "\"shared_program_first\": %llu, \"shared_quarters\": [",
              n(all->rounds.turns), n(all->rounds.experts), n(all->rounds.routes), ms(all->rounds), n(all->prompts.turns), n(all->prompts.experts), n(all->prompts.routes),
              ms(all->prompts), n(all->cards.layers), n(all->cards.experts), n(all->cards.missed), n(all->cards.brought), n(all->cards.places),
              n(all->divided.turns), n(all->divided.blocks), double(all->divided.cards) / 1e6, double(all->divided.program) / 1e6, double(all->divided.waited) / 1e6, n(all->divided.program_first));
  for (int k = 0; k < kKinds; ++k) std::printf("%s%d", k ? ", " : "", all->divided.quarters[k]);
  std::puts("]}");
  return 0;
}

int serve(const Options& o) {
  if (o.digests || o.verify) return check(o, open_store(o.dir / "store"));  // whoever else has the folder
  std::filesystem::create_directories(o.dir);
  std::optional<Descriptor> folder(std::in_place, open(o.dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC), o.dir.string());
  if (flock(folder->fd, LOCK_EX | LOCK_NB)) throw std::system_error(errno, std::generic_category(), "another v41ram has " + o.dir.string());
  std::optional<Pack> pack;
  if (o.packs) pack = read_pack(*o.packs);
  if (!std::filesystem::exists(o.dir / "store")) {
    if (!pack) throw std::runtime_error("no store in " + o.dir.string() + " and no --packs to make it from");
    make_store(o.dir, *pack, o.making);
  }
  const Store store = open_store(o.dir / "store");
  const string from(store.seal().pack, sizeof store.seal().pack);
  if (pack && pack->sha256 != from) throw std::runtime_error((o.dir / "store").string() + " was made from another pack");
  if (o.fill_only) return 0;
  if (o.hold) {
    folder.reset();
    return hold(store, o.making.threads);
  }

  const Mapped map = new_shared(o.dir / "box", sizeof(Box), o.box_node);
  Box& box = *reinterpret_cast<Box*>(map.data());
  box.head.magic = kMagic;
  box.head.version = kVersion;
  std::filesystem::remove(o.dir / "counts");  // the last program's

  // From here on SIGTERM is a word to main(), in every thread.
  sigset_t ends;
  sigemptyset(&ends);
  for (const int s : {SIGTERM, SIGINT, SIGHUP}) sigaddset(&ends, s);
  pthread_sigmask(SIG_BLOCK, &ends, nullptr);

  std::atomic<bool> failed = false;
  Waiting waiting(box, 1 + int(o.lane.has_value()) + int(o.keeper.has_value()));
  std::vector<std::jthread> parts;
  [[maybe_unused]] const auto start = [&](void (*run)(const Duty&), const char* name, uint32_t code, const string& words) {
    parts.emplace_back([&, run, name, code, words](std::stop_token stop) {
      try {
        run(Duty{o.dir, box, store.records(), store.factors(), words, waiting, stop});
        if (!stop.stop_requested()) throw std::runtime_error("ended by itself");
      } catch (const std::exception& e) {
        std::fprintf(stderr, "v41ram: %s: %s\n", name, e.what());
        uint32_t none = 0;
        std::atomic_ref(box.head.fault).compare_exchange_strong(none, code);
        failed = true;
        kill(getpid(), SIGTERM);
      }
    });
  };
#ifdef V41RAM_LANE
  if (o.lane) start(run_lane, "lane", 101, *o.lane);
#endif
#ifdef V41RAM_KEEPER
  if (o.keeper) start(run_keeper, "keeper", 102, *o.keeper);
#endif
  waiting.count_down();
  std::printf("v41ram %d: %s, layers %010llx, pack %.12s\n", int(getpid()), o.dir.c_str(), static_cast<unsigned long long>(store.seal().layers), from.c_str());
  std::fflush(stdout);
  int got = 0;
  sigwait(&ends, &got);
  std::atomic_ref(box.head.ready).store(0, std::memory_order_release);
  for (auto& part : parts) part.request_stop();
  parts.clear();
  return failed ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  const std::vector<string> args(argv + 1, argv + argc);
  if (args.empty() || args[0] == "--help" || args[0] == "-h") {
    std::fputs(kHelp, args.empty() ? stderr : stdout);
    return args.empty() ? 2 : 0;
  }
  if (args == std::vector<string>{"--version"}) return version();
  try {
    if (args.size() == 3 && args[0] == "counts" && args[1] == "--dir") return counts(args[2]);
    return args == std::vector<string>{"one"} ? one() : serve(options(args));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "v41ram: %s\n", e.what());
    return 1;
  }
}
