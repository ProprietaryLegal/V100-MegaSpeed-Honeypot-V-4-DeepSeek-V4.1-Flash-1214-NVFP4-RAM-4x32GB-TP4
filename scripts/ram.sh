#!/usr/bin/env bash
# ram.sh load | check | begin [CARDS] | end | free | status: the routed experts in RAM and the program v41ram that computes those the cards do not hold.
#   load    read all experts into RAM (260 GiB) unless they are there. They stay until `free` or a reboot, whatever the server does
#   check   does this processor compute them rightly, and how fast? Takes a minute, needs no card, and no server may run
#   begin   start the program, a new one for every server (both count their turns from one); scripts/start.sh does it
#   end     end the program; scripts/stop.sh does it
#   free    end it and give the memory back
source "$(dirname "$0")/common.sh"
program=$BUILD_DIR/bin/v41ram pidfile=$BUILD_DIR/run/v41ram.pid log=$BUILD_DIR/run/v41ram.log
box=$RAM_DIR/box store=$RAM_DIR/store

running() { [ -f "$pidfile" ] && tr '\0' ' ' 2> /dev/null < "/proc/$(cat "$pidfile")/cmdline" | grep -qF -- "$program --dir $RAM_DIR "; }
ready() { [ -s "$box" ] && [ "$(od -An -tu4 -j8 -N4 "$box" | tr -d ' ')" = 1 ]; }  # mailbox.h, Head.ready

# follow GOAL WORDS...: runs the program with these words in the background until the function GOAL says that it is where it should be.
follow() {
  local goal=$1; shift
  [ -f "$log" ] && mv "$log" "$log.before"
  setsid "$program" --dir "$RAM_DIR" --packs "$MODEL_DIR/experts" "$@" > "$log" 2>&1 < /dev/null &
  local pid=$! from=$SECONDS said=0
  echo "$pid" > "$pidfile"
  until "$goal"; do
    if ! kill -0 "$pid" 2> /dev/null; then "$goal" && break; rm -f "$pidfile"; echo "ram.sh: the program ended. What it said last:" >&2; tail -3 "$log" >&2; die "the whole log: $log"; fi
    if [ $((SECONDS - from)) -ge $((said + 30)) ]; then said=$((SECONDS - from)); say "$said s"; fi
    sleep 0.5
  done
}
loaded() { [ -e "$store" ]; }  # it gets its name only when it is whole and every checksum was right

end() {
  if running; then
    local pid held=none now since=$SECONDS; pid=$(cat "$pidfile"); kill -TERM "$pid"
    # Linux takes the experts' 279 GB out of the program page by page: seconds on a free processor, longer beside other work. That is awaited however long
    # it takes: what the program holds shrinks, or reads 0 when Linux has the rest in hand. The pages stay in RAM_DIR/store.
    while [[ $(sed 's/.*) //' "/proc/$pid/stat" 2> /dev/null) == [!Z]* ]]; do  # Z: ended, only its number is left
      now=$(cut -d' ' -f2 "/proc/$pid/statm" 2> /dev/null) || now=0
      if [ "$now" != "$held" ]; then held=$now since=$SECONDS
      elif [ "$now" != 0 ] && [ $((SECONDS - since)) -ge 30 ]; then die "it does not end: process $pid still holds $((held / 256)) MiB, for half a minute now. To end it by force: kill -KILL $pid"; fi
      sleep 0.2
    done
  fi
  rm -f "$pidfile" "$RAM_DIR"/{box,turnbox,moves,counts,chats}  # what the program made for its server; the experts stay
}

setting() { sed -n "s/^VLLM_V41_RAM_$1=//p" "$ROOT/config/engine.env"; }  # what the server's workers are told, so that the program is told the same

begin() {  # [CARDS]
  loaded || die "the experts are not in RAM; run scripts/ram.sh load first"
  end
  mkdir -p -m 700 "$STATE_DIR"
  local words; words=$("$PY" -I "$ROOT/scripts/cores.py" "$RAM_THREADS" "$@") || exit 1
  eval "$words"
  if [ "$(setting TURNS)" = 1 ]; then LANE+=/turns=1; fi  # the cards will hand it a part of every prompt
  local keeper=() forget hurry most; forget=$(setting FORGET); IFS=, read -r hurry most <<< "$(setting HURRY)"  # ROWS[,PLACES]
  if [ "$(setting KEEPER)" = 1 ]; then
    # state: what the keeper has learned about the use of this machine; its owner's, read at the start and written at the end.
    keeper=(--keeper "${KEEPER_CPU:+core=$KEEPER_CPU }state=$STATE_DIR/experts.state${forget:+ forget=$forget}${hurry:+ hurry=$hurry}${most:+ most=$most}")
  elif [ -n "$hurry" ]; then
    die "config/engine.env: VLLM_V41_RAM_HURRY is about the keeper's copies; it needs VLLM_V41_RAM_KEEPER=1"
  fi
  # The processor must use the same step limit as the workers (engine_env.sh).
  unset VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
  local timeout
  timeout=$(sed -n 's/^VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=//p' "$ROOT/config/engine.env")
  if [ -n "$timeout" ]; then export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=$timeout; fi
  follow ready --box-node "$BOX_NODE" --lane "$LANE" "${keeper[@]}"
}

[ -x "$program" ] || die "the program is not built; run scripts/build.sh first"
mkdir -p "$BUILD_DIR/run"
case "${1:-}" in
  load)
    [ $# = 1 ] || die "load takes no words"
    if loaded; then say "the experts are in RAM: $store"; exit 0; fi
    [ -f "$MODEL_DIR/complete" ] || die "there is no converted model in $MODEL_DIR; run scripts/model.sh first"
    running && die "the program is loading already (process $(cat "$pidfile"))"
    mkdir -p "$RAM_DIR"
    [ "$(stat -fc %T "$RAM_DIR")" = tmpfs ] || die "$RAM_DIR is not in RAM (no tmpfs); name a folder below /dev/shm as RAM_DIR in config/settings.env"
    room=$(df -B1073741824 --output=avail "$RAM_DIR" | tail -1 | tr -d ' ') all=$(df -B1073741824 --output=size "$RAM_DIR" | tail -1 | tr -d ' ')
    [ "$room" -ge "$RAM_STORE_GIB" ] || die "the experts need $RAM_STORE_GIB GiB in $RAM_DIR, $room of $all are free. Linux gives /dev/shm half of the RAM; to give it more until the
  next boot: sudo mount -o remount,size=$((RAM_STORE_GIB + all - room + 2))G /dev/shm    (for good: a line in /etc/fstab, RUNNING.md, What you need)"
    free=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
    [ "$free" -ge $((RAM_STORE_GIB + 8)) ] || die "the experts need $RAM_STORE_GIB GiB of free memory, there are $free; end other programs first"
    say "reading 289 GB of experts into RAM and checking them; done once, they stay until scripts/ram.sh free or a reboot"
    follow loaded --fill-only
    rm -f "$pidfile"
    say "the experts are in RAM: $(tail -1 "$log")" ;;
  check)
    [ $# = 1 ] || die "check takes no words"
    running && die "a server is using the program (process $(cat "$pidfile")); stop it first with scripts/stop.sh"
    begin
    said=0; "$BUILD_DIR/bin/check_processor" "$MODEL_DIR/experts" "$box" "${SERVER_CPUS%%,*}" || said=$?
    end
    [ "$said" = 0 ] || die "this processor or its memory does not compute what it should; nothing was changed" ;;
  begin)
    [[ $# = 1 || ($# = 2 && $2 =~ ^[0-9]+(,[0-9]+){3}$) ]] || die "begin takes the four cards of scripts/cards.py"
    begin "${@:2}"
    say "the program that computes experts is ready: process $(cat "$pidfile"), cores ${LANE%%/*}" ;;
  end) end ;;
  free)
    end
    rm -f "$store"; [ -d "$RAM_DIR" ] && rmdir --ignore-fail-on-non-empty "$RAM_DIR"
    say "the experts are out of RAM" ;;
  status)
    if loaded; then say "the experts are in RAM: $store ($(du -B1073741824 "$store" | cut -f1) GiB)"; else say "the experts are not in RAM"; fi
    if running; then ready && say "the program that computes experts runs (process $(cat "$pidfile"))" || say "the program is at work (process $(cat "$pidfile"))"; fi ;;
  *) die "say load, check, begin [CARDS], end, free or status" ;;
esac
