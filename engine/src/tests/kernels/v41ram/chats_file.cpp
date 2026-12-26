// SPDX-License-Identifier: Apache-2.0
// The keeper's side of the file `chats` for tests/models/test_v41_ram_chats.py: what chats.h reads where the worker has written.
//   chats_file FOLDER make                   the two files, as the program makes them
//   chats_file FOLDER round N [ROWS]         the cards have ended round N: its number in all 40 layers of the box
//   chats_file FOLDER read N...              the newest chat, then the chat of each of these rounds
#include <fcntl.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "../../../csrc/v41ram/chats.h"
#include "../../../csrc/v41ram/store.h"
using namespace v41ram;

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  const std::string folder = argv[1], what = argv[2];
  if (what == "make") {
    const Mapped box = new_shared(folder + "/box", sizeof(Box)), chats = new_shared(folder + "/chats", sizeof(Chats));
    return 0;
  }
  const auto open_as = [&](const char* name, size_t size) { const int fd = open((folder + "/" + name).c_str(), O_RDWR); if (fd < 0) std::exit(3); return Mapped(fd, size, true); };
  const Mapped box_map = open_as("box", sizeof(Box)), chats_map = open_as("chats", sizeof(Chats));
  Box& box = *reinterpret_cast<Box*>(box_map.data());
  const Chats& chats = *reinterpret_cast<const Chats*>(chats_map.data());
  if (what == "round") {
    const uint32_t n = uint32_t(std::atol(argv[3]));
    for (Seen& s : box.seen[seen_line(n)]) s.rows = 6, s.round = n;
    return 0;
  }
  std::printf("%u", chats.newest());
  for (int i = 3; i < argc; ++i) std::printf(" %u", chats.of(uint32_t(std::atol(argv[i]))));
  std::printf("\n");
}
