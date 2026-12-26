// SPDX-License-Identifier: Apache-2.0
// The keeper: one light thread of v41ram that decides which experts lie on the cards while chats are written (moves.h: how; rule.h: which).
// Its words, behind --keeper (each may be left out):
//   spare=24 depth=4 margin=0.2   rule.h, Pace
//   forget=0.998                  rule.h, kForget: what an expert's uses still count a row later
//   hurry=0 most=96               rule.h, Pace: a move worth one more use within so many rows does not stand still beside an ask, and up to so many places are empty
//                                 while there are such moves; 0: none is
//   core=N                        the processor it stays on
//   tell=1                        a line behind every answer (a second in which nobody writes): its rounds, their rows and experts, how many of them were not on
//                                 the cards, how many were brought. Without it one line when a server ends
//   state=FILE                    what it has learned about the use of this machine: read at the start, written when a server ends and every ten minutes. It is the
//                                 user's own and holds counts of experts, no text. Without it every start begins with nothing
#pragma once
#include "part.h"

namespace v41ram {
void run_keeper(const Duty& duty);
}
