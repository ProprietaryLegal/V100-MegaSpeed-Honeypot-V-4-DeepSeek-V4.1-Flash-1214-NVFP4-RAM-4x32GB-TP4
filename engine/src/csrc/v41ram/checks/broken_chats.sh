#!/usr/bin/env bash
# rule_check.cpp and moves_run.cpp must catch every one of these builds, each with one thing about the chats turned wrong.
#   broken_chats.sh WORKDIR ROUTES.ids ROWS_IN_FILE        the routes of three texts of the same length, one behind the other
set -euo pipefail
here=$(dirname "$(dirname "$(realpath "$0")")")
out=${1:?a folder for the builds} routes=$2 rows=$3; mkdir -p "$out"; missed=0
turn() {  # NAME, the test, the file, the line as it stands, the line turned wrong: must match exactly once
  local name=$1 test=$2 file=$3 d=$out/$1; rm -rf "$d"; cp -r "$here" "$d"
  FROM=$4 TO=$5 python3 - "$d/$file" <<'PY'
import os, sys
text, a, b = open(sys.argv[1]).read(), os.environ["FROM"], os.environ["TO"]
assert text.count(a) == 1, f"{text.count(a)} times in {sys.argv[1]}: {a}"
open(sys.argv[1], "w").write(text.replace(a, b))
PY
  run "$name" "$test" "$d"
}
run() {  # NAME TEST TREE
  local rc=0
  case $2 in
    rule) g++ -O2 -std=c++20 -w "$3/checks/rule_check.cpp" -o "$out/run-$1"; "$out/run-$1" > "$out/$1.out" 2>&1 || rc=$? ;;
    moves) (cd "$3/checks" && g++ -O2 -std=c++20 -w -march=x86-64-v3 -pthread -o "$out/run-$1" moves_run.cpp ../keeper.cpp ../mover.cpp ../store.cpp); timeout 100 "$out/run-$1" "$routes" "$rows" 0 2400 4000 0 3 chats=3,50 > "$out/$1.out" 2>&1 || rc=$? ;;
  esac
  echo "$rc $1: $(grep -aE "WRONG|RIGHT" "$out/$1.out" | head -n 1 | cut -c1-200)" > "$out/$1.said"
}
run as-it-is-rule rule "$here" & run as-it-is-moves moves "$here" &
turn all-uses-are-the-writers rule rule.h 'float* const use = &of(chat).at[size_t(layer) * Experts];' 'float* const use = &now_->at[size_t(layer) * Experts]; (void)chat;' &
turn every-round-ages-all rule rule.h 'for (int e = 0; e < Experts; ++e) use[e] *= forget, all[e] *= slowly;' 'for (int e = 0; e < Experts; ++e) { all[e] *= slowly; for (Uses& u : uses_) u.at[size_t(layer) * Experts + e] *= forget; }' &
turn what-comes-back-is-the-writers rule rule.h 'Uses& to = of(chat);' 'Uses& to = *now_; (void)chat;' &
turn another-chat-and-the-old-values rule rule.h '    now_ = to;
    for (int l = 0; l < Layers; ++l) value(l);' '    now_ = to;' &
turn a-new-chat-inherits rule rule.h '    oldest->at.fill(0);' '' &
turn the-latest-makes-room rule rule.h 'if (&u != now_ && (!oldest || u.looked < oldest->looked)) oldest = &u;' 'if (&u != now_ && (!oldest || !oldest->looked || u.looked > oldest->looked)) oldest = &u;' &
wait
# The chat is named and the pool is asked for between two looks of the keeper: rare, so the keeper sleeps there, once as it is and once without its second look.
late='    { const timespec nap{0, 3000000}; nanosleep(&nap, nullptr); }
    if (core_->hear_loan()) {
      read_rounds();'
turn as-it-is-late moves keeper.cpp '    if (core_->hear_loan()) {
      read_rounds();' "$late" &
turn the-loan-is-the-last-chats moves keeper.cpp '    if (core_->hear_loan()) {
      read_rounds();
      follow();' "$late" &
turn nobody-follows moves keeper.cpp 'if (!rule_->turn_to(chats_.newest())) return false;' 'return false;' &
turn rounds-of-nobody moves keeper.cpp 'rule_->seen(chats_.of(round), layer' 'rule_->seen(0, layer' &
turn the-line-behind moves chats.h 'round[seen_line(number)]' 'round[number % kSeenRounds]' &
wait
for f in "$out"/*.said; do
  read -r rc rest < "$f"; case $(basename "$f") in as-it-is-*) want=0 ;; *) want=1 ;; esac
  if [ $want = 0 ] && [ "$rc" = 0 ]; then echo "right   $rest"; elif [ $want = 1 ] && [ "$rc" != 0 ] && [ "$rc" != 124 ]; then echo "caught  $rest"; else echo "MISSED  exit $rc $rest"; missed=1; fi
done
exit $missed
