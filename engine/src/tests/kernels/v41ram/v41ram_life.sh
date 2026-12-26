#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# v41ram_life.sh V41RAM STORE FOLDER: start, a second start in the same folder refused, end, start again, on a store that stands. FOLDER is new
# and removed again. Exit 0 PASS.
set -uo pipefail
P=$1 S=$2 D=$3
[ ! -e "$D" ] || { echo "$D is there already"; exit 2; }
wrong() { echo "FAIL: $*"; exit 1; }
word() { od -An -tu4 -j "$1" -N 4 "$D/box" | tr -d ' '; }  # Head: magic version ready fault
mkdir "$D"; ln -s "$S" "$D/store"
t0=$(date +%s%N)
"$P" --dir "$D" > "$D/said" 2>&1 & p=$!
until [ -e "$D/box" ] && [ "$(word 8)" = 1 ]; do kill -0 $p || wrong "it ended: $(cat "$D/said")"; sleep 0.01; done
echo "ready after $(( ($(date +%s%N) - t0) / 1000000 )) ms: $(cat "$D/said")"
[ "$(stat -c %s "$D/box")" = 1449984 ] || wrong "box has $(stat -c %s "$D/box") bytes"
"$P" --dir "$D" > "$D/second" 2>&1 && wrong "a second program was let in"
echo "second: $(cat "$D/second")"
[ "$(word 8)" = 1 ] || wrong "the second one touched the box"
kill -TERM $p; wait $p; rc=$?; [ $rc = 0 ] || wrong "ended with $rc"
[ "$(word 8)" = 0 ] || wrong "still ready after its end"
printf 'x' | dd of="$D/box" bs=1 seek=5000 conv=notrunc status=none
"$P" --dir "$D" > "$D/said" 2>&1 & p=$!
until [ "$(word 8)" = 1 ]; do kill -0 $p || wrong "it ended: $(cat "$D/said")"; sleep 0.01; done
[ "$(od -An -tu1 -j 5000 -N 1 "$D/box" | tr -d ' ')" = 0 ] || wrong "the box of the last program was taken over"
kill -TERM $p; wait $p || wrong "ended with $?"
"$P" --dir "$D" --lane "" > "$D/said" 2>&1 && wrong "--lane without a lane was accepted"
echo "without lane.cpp: $(cat "$D/said")"
rm "$D/store"; truncate -s 1000 "$D/store"
"$P" --dir "$D" > "$D/said" 2>&1 && wrong "a file of 1000 bytes was taken for a store"
echo "short store: $(cat "$D/said")"
rm -rf "$D"; mkdir "$D"
"$P" --dir "$D" > "$D/said" 2>&1 && wrong "no store and no pack was accepted"
echo "nothing there: $(cat "$D/said")"
"$P" --help | grep -q -- '--packs DIR' || wrong "no --help"
rm -rf "$D"
echo PASS
