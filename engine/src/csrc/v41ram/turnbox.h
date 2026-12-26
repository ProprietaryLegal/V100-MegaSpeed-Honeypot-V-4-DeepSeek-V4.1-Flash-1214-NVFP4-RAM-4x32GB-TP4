// SPDX-License-Identifier: Apache-2.0
// The bigger box: a prompt step's experts with few rows each, computed by the processor while those with many come over PCIe.
//
// The hosts of the four workers write the list, for all four read the same routes and find the same split (v41ram/split.py); the
// cards' streams carry the rows, the sums and the words that tell of them, so no host waits for a copy. One turn, for one expert
// layer of a prompt step:
//   1. every card copies its quarter of the columns of rows into x[card], then writes here[card], which counts these copies. In a short
//      step these are all its rows, behind the router, in every layer, asked or not, before anybody knows the routes. In a long one, or for
//      several chunks at once, they are the asked rows alone, gathered on the card behind the list. A list's `row` is a row of x.
//   2. worker 0 writes the list (layer, experts, their rows and weights), then listed[0]; the other three write listed[1..3] with
//      the digest of the list they found themselves. At listed[0] the program may ask the RAM for the weights.
//   3. when here[] of all four has reached the list's `copy`, the program computes: per asked row, in the order of their numbers,
//      the weighted sum of its asked routes into y. When all four listed[] are there and equal it writes `done`.
//   4. every card's stream waits for `done`, takes its quarter of the columns of y and adds it to its part of the sum.
// `listed` and `done` hold the turn's number, which counts the lists from 1. The next step 1 may overwrite x only behind `done`.
// `took` tells how long the turn was; the workers divide the next layer by it. All four read the same figures: they read them before
// they list the next turn, and the program writes them only when all four have listed.
// Digests that differ are a fault (Head.fault 103, no `done`): the workers do not agree, and nothing that follows would be right.
// The steps of a prompt and the rounds of a chat never overlap, so this box and the small one are never in use at the same time.
#pragma once
#include "mailbox.h"

namespace v41ram {

constexpr int kTurnRows = 4096;    // of x and y
constexpr int kTurnRoutes = 4096;  // that one list asks
constexpr uint32_t kTurnFault = 103;

struct alignas(64) TurnWord {
  uint32_t at;
};
struct alignas(64) TurnListed {
  uint64_t at;  // the turn's number << 32 | CRC-32 of the list (kTurnHead)
};

struct alignas(64) TurnTook {    // microseconds of the last answered turn
  uint32_t rows, sums, digests;  // it waited for the cards' rows, computed, waited for the other hosts' digests
};

struct alignas(64) TurnBus {  // milliseconds, for the workers alone; the program does not look at them
  float ms[kCards];           // that an expert took each card over PCIe lately
  float between[kCards];      // from the last sums' arrival on the card to this list's rows
};                            // worker c writes [c] of bus[t % 2] before it lists turn t; all four read bus[t % 2] before they list t + 1

struct TurnList {
  uint32_t layer, copy;               // copy: here[] of all four cards when x holds this layer's rows
  uint32_t rows, experts, routes;     // rows: different ones, how many y will have
  uint16_t expert[kExperts];          // each once
  uint16_t first[kExperts + 1];       // the routes of expert[i]: first[i] to first[i + 1]
  uint16_t row[kTurnRoutes];          // a route's row in x
  float weight[kTurnRoutes];
};
constexpr size_t kTurnHead = offsetof(TurnList, row);  // the digest covers these bytes, then row[0 .. routes) and weight[0 .. routes)

struct TurnBox {
  alignas(4096) TurnListed listed[kCards];  // each worker's host
  TurnWord here[kCards];                    // each card's stream, behind its copy
  TurnWord done;                            // the program, as `took`, which it writes before `done`
  TurnTook took;
  TurnBus bus[2];
  alignas(4096) TurnList list;
  alignas(4096) uint16_t x[kCards][kTurnRows][kQuarter];  // FP16, card c the columns c * 1280 to c * 1280 + 1279
  alignas(4096) uint16_t y[kCards][kTurnRows][kQuarter];  // FP16
};

}  // namespace v41ram
