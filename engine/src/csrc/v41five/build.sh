#!/usr/bin/env bash
# build.sh OUT [-DBREAK_...]: v41five.so for the V100 with its digest (CUDA 12.x's nvcc; no card needed; nothing may spill).
# build.sh OUT cpu [-DBREAK_...]: the same text as a CPU library.
set -euo pipefail
here=$(dirname "$(realpath "$0")"); mkdir -p "$1"; out=$(realpath "$1"); what=${2:-}
if [ "$what" = cpu ]; then
  python3 - "$here/five.cu" "$out/five.cpp" <<'PY'
import re, sys
text, n = re.subn(r"(\w+)<<<(.*?), (\w+), 0, stream>>>\((.*?)\);", r"cpu::launch(\2, \3, [&] { \1(\4); });", open(sys.argv[1]).read())
if n != 3: raise SystemExit(f"{n} launches, not 3")
open(sys.argv[2], "w").write(text)
PY
  exec g++ -O2 -march=native -ffp-contract=off -std=c++20 -pthread -fPIC -shared -Wno-attributes -Wno-unknown-pragmas "${@:3}" -I "$here/on_cpu" "$out/five.cpp" -o "$out/v41five_cpu.so"
fi
nvcc --version | grep 'release 12\.' > /dev/null
flags=(-O3 -std=c++17 -gencode "arch=compute_70,code=sm_70" -I "$here")
nvcc "${flags[@]}" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v "${@:2}" -shared "$here/five.cu" -o "$out/v41five.so" 2> "$out/build.log" || { cat "$out/build.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = 3 ] && [ "$(grep -c "Compiling entry function" "$out/build.log")" = 3 ]
sha256sum "$out/v41five.so" | cut -d' ' -f1 > "$out/v41five.sha256"
