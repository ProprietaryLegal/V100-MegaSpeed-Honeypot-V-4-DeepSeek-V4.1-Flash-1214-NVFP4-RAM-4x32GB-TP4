// SPDX-License-Identifier: Apache-2.0
// The processor's part of a prompt step (turnbox.h): the lane's threads compute a list's experts between two rounds of a chat.
#pragma once
#include <memory>

#include "../v41_wait.h"
#include "lane.h"
#include "part.h"

namespace v41ram {

// Makes duty.dir/turnbox and has the lane take as many rows and routes as a list can ask. `patience`: seconds that a turn may wait for what
// the four workers still owe it (a card's rows, a host's digest); then it throws.
std::unique_ptr<Asker> turn_desk(const Duty& duty, LaneOptions& options, double patience = v41_wait::seconds());

}  // namespace v41ram
