#!/usr/bin/env bash
# build.sh [OUT]: v41ram from what lies here; lane.cpp (with turn.cpp) and keeper.cpp when they are there. AVX2, FMA and F16C are needed; what a processor has
# beyond that is looked for at the start. Static: it runs on another machine as it is.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out=${1:-build/v41ram}
mkdir -p "$(dirname "$out")"
parts=()
for f in lane.cpp turn.cpp keeper.cpp; do [ ! -e "$f" ] || parts+=("$f"); done
"${CXX:-g++}" -std=c++20 -O3 -march=x86-64-v3 -mtune=znver2 -Wall -Wextra -static -pthread -o "$out" main.cpp store.cpp "${parts[@]}"
sha256sum "$out"
