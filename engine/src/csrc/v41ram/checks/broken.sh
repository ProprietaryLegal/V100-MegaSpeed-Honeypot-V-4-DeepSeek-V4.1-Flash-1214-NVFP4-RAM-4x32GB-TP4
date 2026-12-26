#!/usr/bin/env bash
# The protocol's checker must catch every one of these builds, each with one thing turned wrong. broken.sh WORKDIR
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
out=${1:?a folder for the builds}; mkdir -p "$out"
missed=0
build_and_run() {  # NAME, the header, more flags
  local name=$1 header=$2; shift 2
  g++ -O2 -std=c++20 -w -I"$PWD/.." "-DMOVES_H=\"$header\"" "$@" moves_check.cpp -o "$out/check-$name"
  local rc=0; "$out/check-$name" 20000000 broken > "$out/check-$name.out" 2>&1 || rc=$?
  if [ $rc -eq 1 ]; then echo "caught  $name: $(grep WRONG "$out/check-$name.out" | head -n 1)"; else echo "MISSED  $name (exit $rc)"; missed=1; fi
}
turn() {  # NAME, the line as it stands, the line turned wrong: must match exactly once
  local name=$1 from=$2 to=$3
  FROM=$from TO=$to python3 - "$out/moves-$name.h" <<'PY'
import os, sys
text, a, b = open("../moves.h").read(), os.environ["FROM"], os.environ["TO"]
assert text.count(a) == 1, f"{text.count(a)} times in moves.h: {a}"
open(sys.argv[1], "w").write(text.replace(a, b))
PY
  build_and_run "$name" "$out/moves-$name.h"
}
turn one-card-has-it 'if ((s_->card[c].*word).at.load(kAcquire) < n) return false;
    return true;' 'if ((s_->card[c].*word).at.load(kAcquire) >= n) return true;
    return false;'
turn own-number 'agreed_ = word_ & kPositionMask;' 'agreed_ = std::max(word_ & kPositionMask, s_->head.at.load(kAcquire));'
turn old-entries-count 'if (e.loan != loan_) continue;' ''
turn old-brings-count 'bring && e.loan == loan_' 'bring'
turn free-after-the-loan 'state_[p] = Leaving{mark}; leave_.push(Place(p));' 'make_free(Place(p)); (void)mark;'
turn free-at-the-hide '    leave_.push(p);
  }' '    make_free(p);
  }'
turn ring-of-the-last-server 'for (auto& line : s_->step) line.at.store(0, kRelaxed);' ''
turn words-of-the-last-server '{&s_->card[c].landed, &s_->card[c].ended, &s_->card[c].loan, &s_->card[c].back}' '{&s_->card[c].loan, &s_->card[c].back}'
turn the-number-is-not-looked-at 'places_ = int(places);' '(void)places;'
turn more-places-than-the-new-server-has 'for (int p = places; p-- > 0;) make_free(Place(p));' 'for (int p = std::max(places, places_ = S::kMaxPlaces); p-- > 0;) make_free(Place(p));'
turn one-word-for-join-and-loan 'const uint64_t places = card.left.at.load(kRelaxed);' 'const uint64_t places = card.places.at.load(kRelaxed);'
turn no-word-of-the-number 'card.left.at.store(uint64_t(places), kRelaxed);' ''
build_and_run ended-at-the-launch ../moves.h -DBREAK=1
build_and_run lend-without-the-copies ../moves.h -DBREAK=2
build_and_run lend-without-the-rounds ../moves.h -DBREAK=3
build_and_run back-without-the-loan ../moves.h -DBREAK=4
build_and_run memory-goes-at-once ../moves.h -DBREAK=5
build_and_run another-number-on-one-card ../moves.h -DBREAK=6
exit $missed
