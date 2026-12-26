#!/usr/bin/env bash
# hurry_broken.sh WORKDIR (a fresh folder): rule_check.cpp passes with rule.h as it is and catches every build here, each with one thing about the moves in a hurry turned wrong.
set -euo pipefail
here=$(dirname "$(dirname "$(realpath "$0")")"); out=${1:?a fresh folder for the builds}; missed=0
run() { g++ -O2 -std=c++20 -w "$1/checks/rule_check.cpp" -o "$1/run" || exit 2; "$1/run" > "$1/said" 2>&1; }
mkdir "$out/as-it-is"; cp -r "$here/." "$out/as-it-is/"
if run "$out/as-it-is"; then echo "right   as it is: $(tail -1 "$out/as-it-is/said")"; else echo "MISSED  as it is: $(tail -1 "$out/as-it-is/said")"; missed=1; fi
turn() {  # NAME, the text of rule.h as it stands, the text turned wrong: must match exactly once
  mkdir "$out/$1"; cp -r "$here/." "$out/$1/"
  FROM=$2 TO=$3 python3 - "$out/$1/rule.h" <<'PY'
import os, sys
text, a, b = open(sys.argv[1]).read(), os.environ["FROM"], os.environ["TO"]
assert text.count(a) == 1, f"{text.count(a)} times in rule.h: {a}"
open(sys.argv[1], "w").write(text.replace(a, b))
PY
  if run "$out/$1"; then echo "MISSED  $1"; missed=1; else echo "caught  $1: $(tail -1 "$out/$1/said")"; fi
}
turn no-place-is-emptied-ahead '    make_room(keeper, rule);
' ''
turn as-many-as-wait 'std::min(pace_.most, pace_.spare + waiting)' 'pace_.spare + waiting'
turn nothing-is-marked 'if (now) keeper.hurry(), ++hurried_;' 'if (now) ++hurried_;'
turn everything-is-marked 'if (now) keeper.hurry(), ++hurried_;' 'keeper.hurry(); if (now) ++hurried_;'
turn the-rows-of-all-chats-are-left-out '1 / (uses / kRoutes + kGeneral)' '1 / (uses / kRoutes)'
turn the-leaver-does-not-count '(rule.a_row(in) - (out < 0 ? 0 : rule.a_row(out)))' '(rule.a_row(in) + 1 - (out < 0 ? 0 : rule.a_row(out)))'
exit $missed
