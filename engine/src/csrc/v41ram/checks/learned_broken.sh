#!/usr/bin/env bash
# learned_check must pass, and must catch each of these builds with one thing turned wrong. learned_broken.sh WORKDIR
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out=${1:?a folder for the builds}; mkdir -p "$out"
flags="-std=c++20 -O2 -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all"
g++ $flags -I.. learned_check.cpp -o "$out/check"; "$out/check"
missed=0
turn() {  # NAME, the header, the text as it stands, the text turned wrong: must match exactly once
  local name=$1 file=$2; mkdir -p "$out/$name"; cp ../share.h ../learned.h "$out/$name/"
  FROM=$3 TO=$4 python3 - "$out/$name/$file" <<'PY'
import os, sys
text, a, b = open(sys.argv[1]).read(), os.environ["FROM"], os.environ["TO"]
assert text.count(a) == 1, f"{text.count(a)} times: {a}"
open(sys.argv[1], "w").write(text.replace(a, b))
PY
  g++ $flags -I"$out/$name" learned_check.cpp -o "$out/$name/check"
  local rc=0; "$out/$name/check" > "$out/$name/said" 2>&1 || rc=$?
  if [ $rc = 1 ] && grep -q ^FAIL "$out/$name/said"; then echo "caught  $name: $(grep ^FAIL "$out/$name/said")"; else echo "MISSED  $name (exit $rc)"; missed=1; fi
}
turn the-wrong-way learned.h 'program + kAnswer - cards;' 'cards - program - kAnswer;'
turn never-learns learned.h 'kPace = 1.0 / 16' 'kPace = 0'
turn jumps learned.h 'kPace = 1.0 / 16' 'kPace = 1'
turn no-limit-to-a-step learned.h 'std::clamp(wanted, -kFarthest, kFarthest)' 'wanted'
turn no-end learned.h '0.0, 4.0 * kParts)' '-1000.0, 1000.0)'
turn one-kind-for-all-rows share.h '(routes > experts ? kSizes : 0)' '(routes > 36 ? kSizes : 0)'
turn a-block-lost share.h 'all - before * kParts' 'all - before * (kParts + 1)'
turn always-up share.h '(quarters * experts + 1) / 4' '(quarters * experts + 3) / 4'
exit $missed
