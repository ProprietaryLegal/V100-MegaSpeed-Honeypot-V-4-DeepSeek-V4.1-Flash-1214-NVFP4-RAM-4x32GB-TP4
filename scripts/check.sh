#!/usr/bin/env bash
# check.sh [--quick] [--convert]: does this machine have what the build needs? Prints one line a point and changes nothing. Without the engine or
# with --quick the cards are only listed; otherwise they also send each other data and read from RAM (a few seconds, 1 GB on each card). --convert
# counts the drive space for the original checkpoint too.
source "$(dirname "$0")/common.sh"
quick= convert=
for word in "$@"; do case "$word" in --quick) quick=1 ;; --convert) convert=1 ;; *) die "unknown word $word; there are --quick and --convert" ;; esac; done
bad=0
ok() { echo "ok       $*"; }
no() { echo "MISSING  $*"; bad=1; }

[ "$(uname -sm)" = "Linux x86_64" ] && ok "Linux on x86_64" || no "Linux on x86_64; this is $(uname -sm)"
system=$(. /etc/os-release 2> /dev/null; echo "${PRETTY_NAME:-unknown}")
case "$system" in "Ubuntu 24.04"*) ok "$system" ;; *) echo "note     this is $system; the build was tried on Ubuntu 24.04" ;; esac

lost=(); for c in curl tar xz sha256sum git python3.12 gcc-14 g++-14 gcc-13 g++-13 patch objdump ss setsid taskset; do command -v "$c" > /dev/null || lost+=("$c"); done
[ "${#lost[@]}" = 0 ] && ok "programs for the build" || no "programs: ${lost[*]}. On Ubuntu 24.04: sudo apt-get install -y \$(cat config/apt-packages.txt)"

if driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2> /dev/null | sed -n 1p) && [[ $driver == [0-9]* ]]; then
  major=${driver%%.*}
  if [ "$major" -ge 550 ] && [ "$major" -le 580 ]; then ok "NVIDIA driver $driver (this build was run on 580.159.03)"
  else no "an NVIDIA driver from 550 to 580: 580 is the last series that knows the V100. Here is $driver"; fi
else no "the NVIDIA driver: nvidia-smi names no card. Install the 580 series with its proprietary kernel modules (Ubuntu: nvidia-driver-580); the open ones (nvidia-driver-580-open) do not know the V100"; fi

if cards=$("$(command -v python3.12 || command -v python3)" -I "$ROOT/scripts/cards.py" "$CARDS" 2>&1); then ok "four V100 on one NVLink board: $cards"; else no "$cards"; cards=; fi

# The processor computes the experts that are not on the cards.
flags=$(sed -n '/^flags/{s/.*: //p;q}' /proc/cpuinfo) lost=()
for f in avx2 fma f16c; do [[ " $flags " == *" $f "* ]] || lost+=("$f"); done
model=$(sed -n '/^model name/{s/.*: //p;q}' /proc/cpuinfo)
[ "${#lost[@]}" = 0 ] && ok "$model: AVX2, FMA and F16C" || no "a processor with AVX2, FMA and F16C; $model lacks ${lost[*]}"
cores=$(cat /sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list | sort -u | wc -l)
if [ "$cores" -ge 12 ]; then ok "$cores processor cores"
elif [ "$cores" -ge 8 ]; then ok "$cores processor cores; the published speeds were measured with 12, fewer write more slowly (docs/other-machines.md)"
else no "eight processor cores: four drive the cards, the others compute the experts that are not on them. Here are $cores"; fi

ram=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$ram" -ge $((RAM_STORE_GIB + 103 + 48)) ]; then ok "$ram GiB of memory"
elif [ "$ram" -ge $((RAM_STORE_GIB + 48)) ]; then ok "$ram GiB of memory; with $((RAM_STORE_GIB + 103 + 48)) the Engram table (103 GiB) would fit too, now a part of it is read from the drive while the server answers"
else no "$((RAM_STORE_GIB + 48)) GiB of memory: $RAM_STORE_GIB for the experts and about 48 for the server; $((RAM_STORE_GIB + 103 + 48)) is better, for the Engram table. Here are $ram"; fi

at=$RAM_DIR; while ! [ -d "$at" ]; do at=$(dirname "$at"); done
shm=$(($(df -B1073741824 --output=avail "$at" | tail -1) + $([ -d "$RAM_DIR" ] && du -DsB1073741824 "$RAM_DIR" | cut -f1 || echo 0)))
[ "$shm" -ge "$RAM_STORE_GIB" ] && ok "room for the experts: $shm GiB in $RAM_DIR" \
  || no "$RAM_STORE_GIB GiB for the experts in $RAM_DIR, there are $shm. Linux gives /dev/shm half of the memory; more: RUNNING.md, What you need"

declare -A free=() want=() whose=()
room() {  # FOLDER GB WHAT: what the folder still needs, added up for each drive; the folder may not be there yet
  local at=$1 drive have=0; while ! [ -d "$at" ]; do at=$(dirname "$at"); done
  [ "$at" != "$1" ] || have=$(holds "$1")
  drive=$(stat -Lc %d "$at"); free[$drive]=$(($(df -B1000000000 --output=avail "$at" | tail -1)))
  want[$drive]=$((${want[$drive]:-0} + ($2 > have ? $2 - have : 0))); whose[$drive]+="${whose[$drive]:+, }$3 in $1"
}
[ -e "$BUILD_DIR/kernels/source" ] || room "$BUILD_DIR" 30 "the build"
[ -f "$MODEL_DIR/complete" ] || { [ -z "$convert" ] || room "$CHECKPOINT_DIR" 432 "the checkpoint"; room "$MODEL_DIR" 424 "the converted model"; }
for drive in "${!want[@]}"; do
  if [ "${free[$drive]}" -ge "${want[$drive]}" ]; then ok "${free[$drive]} GB free, ${want[$drive]} still needed (${whose[$drive]})"
  else no "${want[$drive]} GB of free space for ${whose[$drive]}; there are ${free[$drive]}. Name folders on other drives in config/settings.env"; fi
done

# A prompt asks for thousands of single rows of the Engram tables at once. A hard drive gives a few hundred a second, and the cards wait only seconds for each other.
# Linux takes the virtio disk of a virtual machine for a hard drive too, and some SSDs behind a RAID controller: MODEL_ON_SSD=1 goes on.
at=$MODEL_DIR/engram.bin; while ! [ -e "$at" ]; do at=$(dirname "$at"); done
if [ -z "${MODEL_ON_SSD:-}" ] && [ "$(lsblk -ndo ROTA "$(df --output=source "$at" | tail -1)" 2> /dev/null | tr -d ' ')" = 1 ]; then
  no "an SSD, best an NVMe, for the model: Linux takes the drive of $at for a hard drive. From one our server answered short questions and ended at the first long prompt. Name another folder as MODEL_DIR in config/settings.env. If it is an SSD all the same (in a virtual machine or behind a RAID controller Linux cannot always tell): MODEL_ON_SSD=1 scripts/install.sh"
fi

if [ -n "$cards" ] && [ -x "$PY" ] && [ -e "$VENV/.packages" ] && [ -z "$quick" ]; then
  "$PY" -I -c 'import torch' 2> /dev/null || true  # once before the clock starts: read from a slow drive that alone takes a minute or two
  busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$cards" | wc -l)
  if [ "$busy" != 0 ]; then echo "note     the cards are in use by $busy programs; whether they reach each other was not tried"
  elif said=$(env -u LD_LIBRARY_PATH CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$cards" timeout 120 "$PY" -I "$ROOT/scripts/links.py" 2>&1); then
    speed=$(tail -1 <<< "$said")
    ok "the cards hand each other data undamaged; RAM reaches the four of them with $speed GB/s together"
    [ "${speed%.*}" -ge 20 ] || echo "note     the published speeds were measured with 26.5 GB/s; long prompts are read more slowly here (docs/other-machines.md)"
  else
    status=$?; last=$(grep -E '^([0-9]+:[0-9]+|ram)$' <<< "$said" | tail -1); IFS=, read -ra list <<< "$cards"
    how=$([ "$status" = 124 ] && echo "the copy never ended" || { grep -qx damaged <<< "$said" && echo "the data arrived damaged" || tail -1 <<< "$said"; })
    if [ "$last" = ram ]; then no "copies from RAM to the cards: $how"; else no "card ${list[${last%:*}]:-?} hands data to card ${list[${last#*:}]:-?} over NVLink: $how"; fi
  fi
fi
[ "$bad" = 0 ] || die "something is missing, see above"
say "this machine has what the build needs"
