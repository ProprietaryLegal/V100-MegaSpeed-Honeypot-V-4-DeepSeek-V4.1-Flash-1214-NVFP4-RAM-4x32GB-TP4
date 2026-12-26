// SPDX-License-Identifier: Apache-2.0
// The CPU stand-in of csrc/v41five, and what copies.cu needs beside it.
#pragma once
#include "../../v41five/on_cpu/card.h"

template <typename T> inline T atomicMax(T* p, T v) {
  T seen = __atomic_load_n(p, __ATOMIC_RELAXED);
  while (seen < v && !__atomic_compare_exchange_n(p, &seen, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
  return seen;
}
