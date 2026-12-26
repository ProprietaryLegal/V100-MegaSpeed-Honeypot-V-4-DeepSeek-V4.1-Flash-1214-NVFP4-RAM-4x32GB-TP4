#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# lane_right.sh MINI SMALL OUT: the processor's lane against FP64 on official experts and real rows: every case in many settings, thousands of random
# turns, threads that fall asleep, another process that plays the cards, address and undefined-behaviour checks; then builds broken on purpose, which
# must not pass. MINI, SMALL: stores of mini_pack.py (142 and 54 experts; SMALL for the long runs). Threads on the first four processors it may use, 12 GB,
# about 40 minutes, files on a disk of the machine's own. ONLY=broken: only the last part. Exit 0: every line is ok.
set -uo pipefail
S=$(realpath "$(dirname "$0")/../../../csrc/v41ram") M=$(realpath "$1") N=$(realpath "$2") O=$(realpath -m "$3"); mkdir -p "$O"; bad=0
say() { echo "$(date -u +%T) $*"; }
must() { local want=$1 name=$2; shift 2; nice -n 10 timeout ${LIMIT:-300} "$@" > "$O/$name.out" 2>&1; local rc=$?; if [ "$rc" = "$want" ] || { [ "$want" = never ] && [ $rc = 124 -o $rc = 1 ]; }; then say "ok   $name (exit $rc): $(tail -n 4 "$O/$name.out" | tr '\n' '|' | cut -c1-380)"; else say "BAD  $name: exit $rc, not $want: $(tail -n 4 "$O/$name.out")"; bad=1; fi; }
F="-std=c++20 -O3 -march=x86-64-v3 -mtune=znver2 -Wall -Wextra -pthread"
CPUS=$(taskset -pc $$ | sed 's/.*: //' | python3 -c "
import sys
out=[]
for part in sys.stdin.read().strip().split(','):
    a,_,b=part.partition('-'); out+=range(int(a),int(b or a)+1)
print(','.join(map(str,out[:4])))")
A=${CPUS%%,*} Q=${CPUS##*,} L=${CPUS%,*}
say "threads on $CPUS"
build() { local d=$1 out=$2; shift 2; g++ $F -w "$@" -I "$d" "$d/lane_check.cpp" "$d/lane.cpp" "$d/store.cpp" "$d/turn.cpp" -o "$out"; }
( build "$S" "$O/lane_check" & build "$S" "$O/lane_asan" -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined & g++ $F -w -I "$S" "$S/lane_play.cpp" "$S/lane.cpp" "$S/store.cpp" "$S/turn.cpp" -o "$O/lane_play" & wait )
if [ "${ONLY:-}" != broken ]; then
for s in "" /share=1 /share=6 /share=17 /share=mixed /near=0 /near=512/share=4 /passing=1 /halves=1 /wait=0 /asleep=40 /asleep=20/share=5 /wide=1 /wide=1/asleep=60; do must 0 "right$(echo "$s" | tr -d '/=')" "$O/lane_check" "$M" right "$CPUS$s"; done
must 0 rightfive "$O/lane_check" "$M" right "$CPUS,$A/halves=1"
must 0 rightten "$O/lane_check" "$M" right "$CPUS,$CPUS,${CPUS%,*,*}/share=5"
must 0 rightone "$O/lane_check" "$M" right "${CPUS%%,*}/halves=1/wide=1"
H=${CPUS%,*,*}
LIMIT=900 must 0 many "$O/lane_check" "$N" many "$CPUS/wide=1" 3000
LIMIT=900 must 0 manyalso "$O/lane_check" "$N" many "$H/also=${CPUS#*,*,}/wide=1" 2000
LIMIT=900 must 0 manyasleep "$O/lane_check" "$N" many "$CPUS/wide=1/asleep=200" 1500
LIMIT=900 must 0 manyshare "$O/lane_check" "$N" many "$CPUS,$CPUS/wide=1/share=mixed" 1500
LIMIT=900 must 0 asan "$O/lane_asan" "$N" right "$CPUS/asleep=30/wide=1"
LIMIT=900 must 0 asanmany "$O/lane_asan" "$N" many "$H/also=${CPUS#*,*,}/wide=1" 200
P="$O/lane_play $M/routes.bin $M ${FOLDER:-/dev/shm}";
must 0 play $P "$L/halves=1/rest=0" "$Q" 1000 200
must 0 playguess $P "$L/halves=1" "$Q" 1000 200 guess
must 0 playasleep $P "$L/halves=1/asleep=50" "$Q" 1500 100 guess
must 0 playshare $P "$L/halves=1/asleep=80" "$Q" 500 100 share=5
must 0 playmixed $P "$L/halves=1/asleep=80" "$Q" 1500 100 share=mixed
must 0 playmany $P "$L,$L,$L/halves=1" "$Q" 3000 20 share=mixed
must 0 playbreak $P "$L/halves=1" "$Q" 500 0 break
fi
rm -f "$O/lane_asan"
broken() {  # wrong|never NAME FILE FROM TO SETTING [TURNS]. wrong: the check must say so; never: or get no answer at all. TURNS: by the test of many turns; SETTING play: by the player
  local want=1; [ "$1" = never ] && want=never; shift
  local d="$O/broken-$1"; rm -rf "$d"; cp -r "$S" "$d"
  FROM=$3 TO=$4 python3 - "$d/$2" <<'PY' || { bad=1; return; }
import os, sys
from pathlib import Path
p = Path(sys.argv[1]); t = p.read_text(); a = os.environ["FROM"]
assert t.count(a) == 1, (t.count(a), a)
p.write_text(t.replace(a, os.environ["TO"]))
PY
  if [ "$5" = play ]; then
    g++ $F -w -I "$d" "$d/lane_play.cpp" "$d/lane.cpp" "$d/store.cpp" "$d/turn.cpp" -o "$d/lane_play" || { say "BAD  broken-$1 does not build"; bad=1; return; }
    LIMIT=240 must $want "broken-$1" "$d/lane_play" $M/routes.bin $M "${FOLDER:-/dev/shm}" "$L,$L/halves=1" "$Q" 1000 20 guess
    grep -q '^turn ' "$O/broken-$1.out" || { say "BAD  broken-$1: not the player's finding"; bad=1; }  # it says so itself, for no answer after a minute
    rm -r "$d"; return
  fi
  build "$d" "$d/lane_check" || { say "BAD  broken-$1 does not build"; bad=1; return; }
  if [ -n "${6:-}" ]; then LIMIT=400 must $want "broken-$1" "$d/lane_check" "$N" many "$CPUS$5" "$6"; else LIMIT=150 must $want "broken-$1" "$d/lane_check" "$N" right "$CPUS$5"; fi
  rm -r "$d"
}
broken wrong scale-one-on lane_kernel.h "int j = first % kStretch;" "int j = first % kStretch + 1;" /share=6
broken wrong words-not-moved lane_kernel.h "if (j == kStretch) j = 0, words += kWords, open();" "if (j == kStretch) j = 0;" ""
broken wrong shift lane_kernel.h "field[j].shift[i] = 7 - bit % 8;" "field[j].shift[i] = 6 - bit % 8;" ""
broken wrong share-unknown lane.cpp "down_words(r, t), share, blocks," "down_words(r, t), 0, blocks," /share=6
broken wrong one-row-input lane_kernel.h 'V41_INPUTS("32", "40", "48", "56")' 'V41_INPUTS("32", "40", "56", "48")' ""
broken wrong one-row-step lane_kernel.h "_mm256_storeu_ps(reinterpret_cast<float*>(block + steps_at(1)), _mm256_set1_ps(step))" "std::memcpy(block + steps_at(1), &step, 4)" ""
broken wrong rows-low-nibble lane_kernel.h "vpandn %[codes], %[low], %[b]" "vpand %[codes], %[low], %[b]" ""
broken never last-unit lane.cpp "own ? first : end - 1)" "own ? first : end)" ""
broken never cut-uneven lane.cpp "begin = cut(place, n, p), count" "begin = cut(place, n, 0), count" ",$A/halves=1"
broken never handed-twice lane.cpp " || !say_first(handed[chunk], started, turn, 0)" "" "" 300
broken never late-taken lane.cpp "while (turn_of(was) != turn && started.load(std::memory_order_acquire) == turn)" "while (turn_of(was) != turn)" /asleep=100/wide=1 1500
broken wrong no-second lane.cpp "took == Took::unit || find_late(i, turn, u)" "took == Took::unit" /asleep=40
broken wrong silent-row lane.cpp "batches == 1 && s.begin[1] == s.rows" "batches == 1" "" 300
broken wrong other-row lane.cpp "desk.at ? desk.at[plan.row[n]] : plan.row[n]" "plan.row[n]" /wide=1
broken wrong old-part lane.cpp "room.x_of == word(turn, p + 1)" "value_of(room.x_of) == uint32_t(p + 1)" "" 300
broken wrong old-inner lane.cpp "if (kept.of != word(turn, p + 1)) kept" "if (value_of(kept.of) != uint32_t(p + 1)) kept" "" 300
broken wrong other-parts-inner lane.cpp "kept = {word(turn, p + 1), 0};" "kept.of = word(turn, p + 1);" "" 300
broken never two-begin lane.cpp "return !taken.load(std::memory_order_relaxed) && !taken.exchange(true, std::memory_order_acquire);" "return true;" play
broken never never-over lane.cpp "    turn_.fetch_add(1, std::memory_order_relaxed);
" "" play
broken never no-second-look lane.cpp "    if (!rung()) {" "    if (!call()) {" play
broken never not-left lane.cpp "finished.store(turn, std::memory_order_release), leave();  // the next" "finished.store(turn, std::memory_order_release);  // the next" play
rm -f "$O/lane_play"
say "end, bad=$bad"; exit $bad
