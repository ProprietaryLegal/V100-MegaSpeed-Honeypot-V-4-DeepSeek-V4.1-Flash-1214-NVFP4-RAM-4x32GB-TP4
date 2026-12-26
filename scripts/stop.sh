#!/usr/bin/env bash
# stop.sh [--all]: end the server that scripts/start.sh started, and wait until its cards are free. The experts stay in RAM (260 GiB), so that
# the next start is quick; with --all they go too.
source "$(dirname "$0")/common.sh"
case "${1:-}" in '') all= ;; --all) all=1 ;; *) die "unknown word $1; the only one is --all" ;; esac
if pid=$(server); then
  kill -TERM -- "-$pid"
  for _ in $(seq 120); do pgrep -g "$pid" > /dev/null || break; sleep 1; done
  if pgrep -g "$pid" > /dev/null; then die "it has not ended after two minutes: process group $pid. To end it by force: kill -KILL -- -$pid"; fi
  say "the server is stopped"
else say "no server of this folder is running"; fi
rm -f "$BUILD_DIR/run/server.pid"
# After the server: a card that waits for the program's answer gives up by itself, but only after a while.
if [ -n "$all" ]; then bash "$ROOT/scripts/ram.sh" free; else bash "$ROOT/scripts/ram.sh" end; bash "$ROOT/scripts/ram.sh" status; fi
