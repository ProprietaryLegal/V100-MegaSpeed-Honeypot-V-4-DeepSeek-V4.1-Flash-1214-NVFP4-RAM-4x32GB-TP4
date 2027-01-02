#!/usr/bin/env bash
# model.sh: download the converted model, 422 GB, into MODEL_DIR and check every file against config/model.txt. These are the files that
# weights.sh and convert.sh make from the checkpoint, byte for byte; what convert.sh has made already is checked and kept. Start it again after a break.
source "$(dirname "$0")/common.sh"
need_commands curl sha256sum stat xargs flock
if ! [ -f "$MODEL_DIR/complete" ] || [ -n "$(lacking)" ]; then
  ! compgen -G "$CHECKPOINT_DIR/*.safetensors.ok" > /dev/null || say "note: there are files of the original checkpoint in $CHECKPOINT_DIR; scripts/install.sh --convert makes the model from them instead"
  fetch_list "$ROOT/config/model.txt" "$MODEL_DIR" "the model"
  # The format has a second file of experts for each layer and card, those of a build that sorts them. Here it is empty.
  for layer in $(seq -w 0 39); do for card in 0 1 2 3; do cold=$MODEL_DIR/experts/L$layer-r$card-cold.bin; [ -e "$cold" ] || : > "$cold"; done; done
  touch "$MODEL_DIR/complete"
fi
say "the model is ready: $MODEL_DIR. Next: scripts/start.sh"
