#!/usr/bin/env bash
# bench.sh [WORDS of tools/bench.py]: measure the running server as the published figures were measured; about 35 minutes. One file a run in STATE_DIR/bench,
# numbers only. A quick look: scripts/bench.sh --few. Only the speed of writing: scripts/bench.sh --parts kinds
source "$(dirname "$0")/common.sh"
at=$HOST; [ "$at" != 0.0.0.0 ] || at=127.0.0.1
[ -s "$BUILD_DIR/run/cards" ] || die "no server was started from here; run scripts/start.sh first"
mkdir -p -m 700 "$STATE_DIR"
exec python3.12 -I "$ROOT/tools/bench.py" --url "http://$at:$PORT" --out "$STATE_DIR/bench/$(date -u +%Y%m%dT%H%M%SZ).jsonl" \
  --program "$BUILD_DIR/bin/v41ram" --ram-dir "$RAM_DIR" --cards "$(cat "$BUILD_DIR/run/cards")" "$@"
