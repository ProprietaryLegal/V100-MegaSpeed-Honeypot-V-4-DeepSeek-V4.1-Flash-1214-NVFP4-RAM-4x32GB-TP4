#!/usr/bin/env bash
# build.sh OUT [-DBREAK_...]: v41copies.so for the V100 with its digest (CUDA 12.x's nvcc; no card needed; nothing may spill).
# build.sh OUT cpu [-DBREAK_...]: the same text as a CPU library, for its logic.
set -euo pipefail
here=$(dirname "$(realpath "$0")"); mkdir -p "$1"; out=$(realpath "$1"); what=${2:-}
if [ "$what" = cpu ]; then
  python3 - "$here/copies.cu" "$out/copies.cpp" <<'PY'
import re, sys
text, n = re.subn(r"(\w+)<<<(.*?), (\w+), 0, stream>>>\((.*?)\);", r"cpu::launch(\2, \3, [&] { \1(\4); });", open(sys.argv[1]).read())
if n != 3: raise SystemExit(f"{n} launches, not 3")
open(sys.argv[2], "w").write(text)
PY
  exec g++ -O2 -std=c++20 -pthread -fPIC -shared -Wno-attributes -Wno-unknown-pragmas "${@:3}" -I "$here/on_cpu" "$out/copies.cpp" -o "$out/v41copies_cpu.so"
fi
nvcc --version | grep 'release 12\.' > /dev/null
nvcc -O3 -std=c++17 -gencode "arch=compute_70,code=sm_70" -I "$here" -Xcompiler=-fPIC,-fvisibility=default -Xptxas=-v "${@:2}" -shared "$here/copies.cu" \
  -o "$out/v41copies.so" 2> "$out/build.log" || { cat "$out/build.log" >&2; exit 1; }
[ "$(grep -c "0 bytes spill stores, 0 bytes spill loads" "$out/build.log")" = 3 ] && [ "$(grep -c "Compiling entry function" "$out/build.log")" = 3 ]
sha256sum "$out/v41copies.so" | cut -d' ' -f1 > "$out/v41copies.sha256"
