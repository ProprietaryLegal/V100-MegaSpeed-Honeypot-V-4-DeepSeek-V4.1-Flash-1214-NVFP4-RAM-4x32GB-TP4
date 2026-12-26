// SPDX-License-Identifier: Apache-2.0
// The file `store`: every routed expert in the order the card's kernels read (mailbox.h), made once from a packed576 pack.
// It gets its name only when it is whole and every file's SHA-256 was right, so whoever finds it may use it. It outlives the
// program that made it.
#pragma once
#include <array>
#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "mailbox.h"

namespace v41ram {

struct Seal {  // behind the Factors: what the store was made from
  uint32_t magic, version;
  uint64_t layers;  // bit l: layer l is in it. A test may do with a few; a server wants kAllLayers
  char pack[64];    // SHA-256 of the pack's manifest.json, hex
};
constexpr uint64_t kAllLayers = (uint64_t(1) << kLayers) - 1;
constexpr size_t kSealAt = kStoreBytes + sizeof(Factors), kStoreFile = kSealAt + sizeof(Seal);

// One file of the pack: records of one layer and card, the expert of each, and the digest of the whole file.
struct PackFile {
  std::string name;
  int layer, card;
  std::vector<int> experts;
  std::string sha256;
};
struct Pack {
  std::filesystem::path root;
  std::string sha256;  // of manifest.json
  std::vector<PackFile> files;
};
Pack read_pack(const std::filesystem::path& root);  // throws unless every layer and card has every expert once

// A record of the pack: gate codes [576][2560], scales [576][160], up the same, down codes [5120][288], scales [5120][18]; a byte a scale.
constexpr size_t kRawRecord = size_t(kInter * 2) * (kHidden / 2 + kHidden / 32) + size_t(kHidden) * (kInter / 2 + kInter / 32);
static_assert(kRawRecord == 4'700'160);
// As it lies in the store, and its two factors. Throws where a word cannot hold its twenty scales.
void record(const uint8_t* raw, uint8_t* out, float factors[2]);

// Where the store's pages lie. With two memory nodes each half of the lane's threads (lane.h, halves=2) computes what two of the cards hold
// of an expert, and finds it in its own node: cards 0 and 1 in the first, 2 and 3 in the second. Where a node has not the room for its half,
// the rest lies in the other one, spread page by page: every expert, and every thread's part of it, has the same share there.
constexpr size_t kPage = 4096, kHalfPages = kRecord * kExperts * kCards / 2 / kPage;  // what a half reads of a layer
static_assert(kHalfPages * kPage * 2 == kRecord * kExperts * kCards);
struct Halves {
  std::array<int, 2> node;
  std::array<size_t, 2> own = {kHalfPages, kHalfPages};  // so many pages of each half of a layer lie in its own node

  int of(size_t page) const {
    const size_t at = page % (2 * kHalfPages), half = at / kHalfPages, n = at % kHalfPages;
    const bool here = (n + 1) * own[half] / kHalfPages != n * own[half] / kHalfPages;
    return node[here ? half : 1 - half];
  }
};
// As much of each half in its own node as `room` (bytes of each) allows for so many layers. Throws when both together are too small.
Halves halves_for(std::array<int, 2> node, std::array<size_t, 2> room, int layers);

struct InTurn {  // runs of 2 MB take these nodes in turn; one may stand there more than once
  std::vector<int> nodes;
  int of(size_t page) const { return nodes[page / 512 % nodes.size()]; }
};

struct ByRoom {};                                // Halves with two memory nodes, as far as each has room; else all nodes in turn
struct Shares { std::array<int, 2> percent; };  // Halves with so much of each in its own node, for a trial
struct Making {
  uint64_t layers = kAllLayers;
  int threads = 24;
  std::variant<ByRoom, Shares, InTurn> place;
};
void make_store(const std::filesystem::path& dir, const Pack& pack, const Making& making);  // dir/store; says its times

// A file mapped whole and shared, at an address that lets 2 MB pages stay 2 MB pages.
class Mapped {
 public:
  Mapped(int fd, size_t bytes, bool writable);
  Mapped(Mapped&&) noexcept;
  Mapped& operator=(Mapped&&) = delete;
  ~Mapped();
  uint8_t* data() const { return at_; }
  size_t size() const { return bytes_; }

 private:
  void* reserved_;
  uint8_t* at_;
  size_t bytes_;
};

struct Store {
  Mapped file;
  const uint8_t* records() const { return file.data(); }
  const Factors& factors() const { return *reinterpret_cast<const Factors*>(file.data() + kStoreBytes); }
  const Seal& seal() const { return *reinterpret_cast<const Seal*>(file.data() + kSealAt); }
};
Store open_store(const std::filesystem::path& file);  // read only; throws unless it is a store of this version

// "layer card sha256" of every card's part of every layer that is in the store, then "factors - sha256". The order of the pack's files does
// not show in it, so two stores of one model have the same lines.
std::vector<std::string> digests(const Store& store, int threads);

// A new file for the programs to talk through, in place of an old one of that name: all zero, in the memory of `node`.
Mapped new_shared(const std::filesystem::path& file, size_t bytes, int node = 0);

}  // namespace v41ram
