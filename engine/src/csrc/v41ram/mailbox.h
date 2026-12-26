// SPDX-License-Identifier: Apache-2.0
// What the four cards and the processor's program say to each other. One header for g++ and nvcc (plain types only).
//
// The processor's program makes two files in shared memory: this one, and the store with every routed expert's weights.
// Each worker maps both and registers them with CUDA.
//
// One turn, for one expert layer of a round (1 to 6 rows) in which at least one route's expert is not on the cards:
//   1. every card writes its quarter of the rows' columns into ask.x[card]; card 0 also writes the routes;
//   2. after a system fence every card writes the turn's number into its own bell;
//   3. the program waits for four equal bells, computes the asked routes, less what the cards compute of them themselves, and writes the sums into answer.y;
//   4. it writes the turn's number into answer.turn; every card adds its quarter of the columns to its part of the sum.
// All four cards hold the same routes and the same table of places, so they decide alike whether a layer asks. A layer
// that asks nothing rings nothing and waits for nothing. A turn's number counts the askings, from 1, on every card alike.
// Whoever waits on a card gives up after a limit and writes Head.fault; the host reads it after the round and stops.
#pragma once
#include <cstddef>
#include <cstdint>

#include "share.h"

#ifdef __CUDACC__
#define V41RAM_BOTH __host__ __device__  // for a function that the cards call too
#else
#define V41RAM_BOTH
#endif

namespace v41ram {

constexpr int kLayers = 40, kExperts = 384, kTop = 6, kRows = 6, kHidden = 5120, kInter = 576, kCards = 4;
constexpr int kQuarter = kHidden / kCards;  // columns of a row that one card writes and adds
constexpr int kRoutes = kRows * kTop;
constexpr int kGuesses = 8;
static_assert(kInter == kParts * 32);
constexpr uint32_t kMagic = 0x34584d56, kVersion = 2;  // of the box: 1 had one share for a whole turn
constexpr uint32_t kStoreVersion = 3;                  // of the file store: 1 and 2 had a byte for every scale

struct alignas(64) Head {
  uint32_t magic, version;
  uint32_t ready;           // the program: the store is loaded and the threads wait
  uint32_t fault;           // 0, or who gave up: 1 + card, or 100 + a code of the program's
  uint32_t fault_turn, fault_layer;
  uint32_t most_share;      // the program: the most blocks of a record that it knows how to leave out (Ask.blocks)
};

struct alignas(64) Bell {
  uint32_t turn;  // written last, by its card alone
};

struct Ask {
  alignas(64) uint32_t layer;  // card 0 writes everything here but x, before its bell
  uint32_t rows;               // 1 to 6
  uint64_t routes;             // bit row * 6 + j: route j of that row is asked
  uint16_t expert[kRoutes];
  float weight[kRoutes];
  // Of an asked route's expert the cards compute the first so many of the record's kParts blocks themselves: leave them out. The same for all routes
  // of an expert; 0 for one that the guess before named first (Ahead): the program has probably read it, it is the program's alone.
  uint8_t blocks[kRoutes];
  uint32_t kind, divided;  // by which the cards divided the experts, and how many they divided, 0 blocks or more (share.h); kKinds: not by the table
  alignas(4096) uint16_t x[kCards][kRows][kQuarter];  // FP16, card c the columns c * 1280 to c * 1280 + 1279
};

struct Answer {
  alignas(4096) uint16_t y[kCards][kRows][kQuarter];  // FP16: per row the weighted sum of its asked routes
  alignas(64) uint32_t turn;                          // written last
  Table table;  // how the cards divide the next ask. The program writes it between the four bells and `turn`, never else: so all four cards, which read it
                // together with `turn`, have the same one
};
static_assert(offsetof(Answer, table) == offsetof(Answer, turn) + 4 && sizeof(Table) == 12);

// How long a card's own part of a turn took, from its bell until it began to wait for the answer. Written once a turn, in one piece, before the wait: so
// all four stand there when the next four bells have rung, and they still do when the program looks late, for the turn behind it has a line of its own.
struct alignas(64) Own {
  uint32_t turn, nanoseconds;
};

// Every layer's routes of every round, whether it asked or not, for whoever decides which experts stay on the cards.
// Card 0 writes them in passing; nobody waits for them.
struct alignas(64) Seen {
  uint16_t expert[kRoutes];  // of the rows that count, one behind the other
  uint32_t rows;             // so many
  uint32_t round;            // of this layer, from 1, written last
};
constexpr int kSeenRounds = 256;  // a ring
// Where a round lies in the ring. Whoever writes it and whoever reads it, tests too, ask here: until 2026-12-26 the cards wrote round n into line n - 1
// and the keeper looked for it in line n, so that it passed over every round of every server, each side right by its own test.
V41RAM_BOTH constexpr uint32_t seen_line(uint32_t round) { return (round - 1) % kSeenRounds; }

// What the next layer will probably ask: experts that have no place on the cards, the likeliest first. Card 0 writes this in every layer but
// the last, whether it asks or not, some microseconds behind its bell. The program reads these experts into its cache while the cards work. Nobody waits
// for it, and a wrong one changes no answer.
struct alignas(64) Ahead {
  uint16_t layer, experts;     // the layer it is for; how many of the eight count
  uint16_t expert[kGuesses];
  float above[kGuesses];       // by how much its score there passes the sixth of the row that wants it most; negative: it falls short
  uint32_t number;             // counts them from 1, written last
};
static_assert(sizeof(Ahead) == 64);

struct Box {
  Head head;
  alignas(4096) Bell bell[kCards];
  alignas(4096) Ask ask;
  alignas(4096) Answer answer;
  alignas(4096) Seen seen[kSeenRounds][kLayers];
  alignas(4096) Ahead ahead;
  alignas(4096) Own own[2][kCards];  // turn % 2
};

// The store: every expert of every layer, each card's quarter as one record in the order the card's kernels read
// (pack_ahead.permute, scales rebased by rebase_e8m0_for_fp16), so that a copy to a card needs no launch.
//   gate over up: codes [1152][2560], a column's 160 scales in eight words; down: codes [5120][288], a column's 18 scales in one (scale_word.h)
constexpr size_t kUpCodes = 1152 * 2560, kUpScales = 1152 * 8 * 8, kDownCodes = 5120 * 288, kDownScales = 5120 * 8;
constexpr size_t kUpCodesAt = 0, kUpScalesAt = kUpCodes, kDownCodesAt = kUpScalesAt + kUpScales, kDownScalesAt = kDownCodesAt + kDownCodes;
constexpr size_t kRecord = kDownScalesAt + kDownScales;
static_assert(kRecord == 4'538'368);
constexpr size_t record_at(int layer, int card, int expert) {  // byte offset in the store
  return kRecord * (size_t(kExperts) * (size_t(card) + size_t(kCards) * layer) + expert);
}
constexpr size_t kStoreBytes = kRecord * kExperts * kCards * kLayers;  // 278.8 GB; the two factors of every record behind it
struct Factors {  // float [kLayers][kCards][kExperts][2]: gate and up, down (rebase_e8m0_for_fp16's return)
  float at[kLayers][kCards][kExperts][2];
};

}  // namespace v41ram
