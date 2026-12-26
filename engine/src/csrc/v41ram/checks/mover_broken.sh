#!/usr/bin/env bash
# mover_broken.sh WORKDIR: mover_check.cpp passes with mover.cpp as it is and catches every build here, each with one thing turned wrong.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out=${1:?a folder for the builds}; mkdir -p "$out"
missed=0
run() {  # NAME, mover.cpp; a build that does not compile ends everything
  g++ -std=c++20 -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all -pthread -I"$PWD" -I"$PWD/.." "-DMOVER_CPP=\"$2\"" mover_check.cpp -o "$out/check-$1" || exit 2
  "$out/check-$1" > "$out/check-$1.out" 2>&1
}
run as-it-is ../mover.cpp && cat "$out/check-as-it-is.out" || { echo "as it is: $(tail -3 "$out/check-as-it-is.out")"; missed=1; }
turn() {  # NAME, the text as it stands, the text turned wrong: must match exactly once
  FROM=$2 TO=$3 python3 - "$out/mover-$1.cpp" <<'PY'
import os, sys
text, a, b = open("../mover.cpp").read(), os.environ["FROM"], os.environ["TO"]
assert text.count(a) == 1, f"{text.count(a)} times in mover.cpp: {a}"
open(sys.argv[1], "w").write(text.replace(a, b))
PY
  if run "$1" "$out/mover-$1.cpp"; then echo "MISSED  $1"; missed=1; else echo "caught  $1: $(grep -m1 -E 'FAIL|ERROR|error' "$out/check-$1.out")"; fi
}
turn an-ask-is-not-seen ' || stands_still()) return false;' ') return false;'
turn a-mark-is-not-seen ' || waiting_.front().at <= hurry_.load(moves::kRelaxed)' ''
turn a-mark-lets-everything-go 'waiting_.front().at <= hurry_.load(moves::kRelaxed)' 'hurry_.load(moves::kRelaxed)'
turn no-grace '.count() >= place_.grace' '.count() >= 0'
turn an-endless-grace '.count() >= place_.grace' '.count() < 0'
turn an-ask-is-as-old-as-the-look 'heard_ = looked_;' 'heard_ = now;'
turn the-neighbours-bell 'bell[place_.card].turn' 'bell[(place_.card + 1) % kCards].turn'
turn all-pieces-at-once 'copies_.left() >= size_t(place_.pieces) || ' ''
turn told-of-at-the-first-piece 'if (!r.bytes) whole_ = r.at;' 'whole_ = r.at;'
turn always-the-first-piece 'r.to += bytes, r.from += bytes, r.bytes -= bytes;' 'r.to += bytes, r.bytes -= bytes;'
turn a-piece-too-long 'const size_t bytes = std::min(most, r.bytes);' 'const size_t bytes = most;'
turn a-loan-forgets-nothing '    waiting_.clear();  // the keeper forgets what has not landed: nobody will be shown there
' ''
turn a-loan-waits-for-nothing '    copies_.hold(compute);
  }' '  }'
exit $missed
