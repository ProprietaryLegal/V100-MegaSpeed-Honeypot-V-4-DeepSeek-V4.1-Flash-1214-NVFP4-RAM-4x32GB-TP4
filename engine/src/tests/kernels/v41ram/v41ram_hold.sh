#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# v41ram_hold.sh V41RAM PACKS FOLDER: --hold on a store of one layer (7 GB): locked whole by as many processes as `ulimit -l` asks for, the folder
# free for another program meanwhile, all of them gone when the program has ended at SIGTERM, an end with 1 when one of them is lost, a sentence
# when the limit is too small. FOLDER is new and removed again. Exit 0 PASS.
set -uo pipefail
P=$(realpath "$1") PACKS=$2 D=$3
[ ! -e "$D" ] || { echo "$D is there already"; exit 2; }
mkdir -p "$D"; LOG=$D/said; p=""
trap '[ -z "$p" ] || kill -TERM "$p" 2>/dev/null; rm -rf "$D"' EXIT
wrong() { echo "FAIL: $*"; exit 1; }
until_said() { for _ in $(seq 300); do grep -q "$1" "$LOG" && return 0; kill -0 "$p" 2>/dev/null || return 1; sleep 0.1; done; return 1; }
locked() { cat $(pgrep -P "$p" | sed 's|.*|/proc/&/status|') | awk '/^VmLck/ {n += $2} END {printf "%.2f GB", n * 1024 / 1e9}'; }
none_left() { local c; for c in $1; do kill -0 "$c" 2>/dev/null && wrong "process $c is still there"; done; }
ulimit -l 3000000 || wrong "no such limit"
"$P" --dir "$D" --packs "$PACKS" --layers 13 --hold > "$LOG" 2>&1 & p=$!
until_said "locked in RAM" || wrong "$(cat "$LOG")"
grep -v "are in memory" "$LOG"; echo "seen: $(locked) in $(pgrep -P "$p" | wc -l) processes"
[ "$(locked)" = "6.97 GB" ] || wrong "not the whole layer"
"$P" --dir "$D" > "$D/other" 2>&1 & q=$!; sleep 1; cat "$D/other"
kill -0 $q || wrong "another program was not let into the folder"; kill -TERM $q; wait $q || wrong "the other program ended with $?"
children=$(pgrep -P "$p"); kill -TERM "$p"; wait "$p"; rc=$?; none_left "$children"; [ $rc = 0 ] || wrong "ended with $rc at SIGTERM"
"$P" --dir "$D" --hold > "$LOG" 2>&1 & p=$!; until_said "locked in RAM" || wrong "$(cat "$LOG")"
children=$(pgrep -P "$p"); kill -KILL $(echo $children | cut -d' ' -f1); wait "$p"; rc=$?; none_left "$children"; [ $rc = 1 ] || wrong "ended with $rc when a process was lost"
tail -n 1 "$LOG"; p=""
(ulimit -l 100000; "$P" --dir "$D" --hold) && wrong "held with a limit of 100 MB"
echo PASS
