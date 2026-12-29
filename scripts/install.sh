#!/usr/bin/env bash
# install.sh [--convert]: everything from a fresh clone to an answering server, one step after the other. Stop it at any time; started again it goes on.
# --convert: download the original checkpoint and make the model files from it, instead of downloading them ready. The files are the same.
cd "$(dirname "$0")"
case "$*" in '') model=model.sh ;; --convert) model="weights.sh convert.sh" ;; *) echo "install.sh: unknown word $*; the only one is --convert" >&2; exit 1 ;; esac
run() { echo; echo "==== scripts/$*"; bash "./$@" || { echo "install.sh: stopped at scripts/$*" >&2; exit 1; }; }
run check.sh "$@"; run toolchain.sh; run build.sh; run check.sh "$@"
for step in $model; do run $step; done
run ram.sh load
if bash ./ram.sh status | grep -q "(process"; then echo; echo "==== scripts/ram.sh check"; echo "left out: a server is using the processor's program"; else run ram.sh check; fi
run start.sh; run smoke.sh
