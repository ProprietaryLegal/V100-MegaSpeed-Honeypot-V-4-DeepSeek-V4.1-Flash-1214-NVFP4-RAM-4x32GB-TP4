#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# v41ram_answers.sh V41RAM MINI [OLD]: the program with its lane on a small store of real experts, asked as the cards ask, against the official
# weights in FP64. A store of version 1 (a byte for every scale) is refused; one that says it is of this version is seen by its answers. OLD, a
# program that reads version 1: the same the other way round. MINI: see ask_program.cpp. LANE=0,1/halves=1. Exit 0 PASS.
set -uo pipefail
cd "$(dirname "$(realpath "$0")")" || exit 2
P=$(realpath "$1") MINI=$(realpath "$2") OLD=${3:+$(realpath "$3")} LANE=${LANE:-0,1/halves=1} D=$(mktemp -d "${FOLDER:-/dev/shm}/v41ram-answers-XXXXXX") p=""
trap '[ -z "$p" ] || kill -TERM "$p" 2>/dev/null; rm -rf "$D"' EXIT
wrong() { echo "FAIL: $*"; exit 1; }
"${CXX:-g++}" -std=c++20 -O2 -march=x86-64-v3 -Wall -Wextra -pthread -I ../../../csrc/v41ram -o "$D/ask" ask_program.cpp || exit 2
lay() { rm -f "$D/store" "$D/box"; "$D/ask" store "$MINI" "$D" "$1" "$2" || exit 2; }
answers() {  # PROGRAM TURNS: starts it, asks it, ends it; says what ask_program found
  "$1" --dir "$D" --lane "$LANE" > "$D/said" 2>&1 & p=$!
  until [ -s "$D/box" ]; do kill -0 $p 2>/dev/null || { p=""; cat "$D/said"; return 3; }; sleep 0.05; done
  "$D/ask" ask "$MINI" "$D" "$2"; local found=$?
  kill -TERM $p; wait $p; local rc=$?; p=""
  [ $rc = 0 ] || { echo "the program ended with $rc: $(cat "$D/said")"; return 4; }
  return $found
}
expect() { local want=$1 rc; shift; answers "$@"; rc=$?; [ $rc = "$want" ] || wrong "$rc instead of $want"; }
lay words words; expect 0 "$P" "${TURNS:-300}"
lay bytes bytes; expect 3 "$P" 1
lay words bytes; expect 1 "$P" 20
if [ -n "$OLD" ]; then
  lay bytes bytes; expect 0 "$OLD" 50
  lay words words; expect 3 "$OLD" 1
  lay bytes words; expect 1 "$OLD" 20
fi
echo PASS
