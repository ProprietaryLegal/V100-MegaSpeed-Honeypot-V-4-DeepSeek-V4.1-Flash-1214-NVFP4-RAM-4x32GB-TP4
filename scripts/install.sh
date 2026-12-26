#!/usr/bin/env bash
# install.sh: everything from a fresh clone to an answering server, one step after the other. Stop it at any time; started again it goes on.
cd "$(dirname "$0")"
for step in check.sh toolchain.sh build.sh check.sh weights.sh convert.sh "ram.sh load" "ram.sh check" start.sh smoke.sh; do
  echo; echo "==== scripts/$step"
  if [ "$step" = "ram.sh check" ] && bash ./ram.sh status | grep -q "(process"; then echo "left out: a server is using the processor's program"; continue; fi
  bash ./$step || { echo "install.sh: stopped at scripts/$step" >&2; exit 1; }
done
