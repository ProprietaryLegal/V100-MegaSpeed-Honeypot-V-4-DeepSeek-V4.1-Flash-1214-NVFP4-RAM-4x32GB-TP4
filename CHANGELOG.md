# Changes

## 2026-12-27: the converted model, ready to download

`scripts/install.sh` now downloads the 421 GB the server reads from our Hugging Face page and checks every file, so an install needs neither the 429 GB checkpoint nor the
conversion. `scripts/install.sh --convert` makes the same files from the checkpoint, as before. A model that is converted already stays as it is.

## 2026-12-27: the conversion works again

`scripts/convert.sh` read 6 MB of names, shapes and tables from a model page whose publisher replaced the files on December 27, so a new install stopped there.
They are now in this repository. The converted files are the same, byte for byte. Reported by u/Realistic_Gap_5871.

## First release

DeepSeek-V4.1-Flash-1214 on four V100-SXM2 32 GB: every routed expert in host memory at DeepSeek's own 4 bits, two fifths of them on the cards too, the rest computed by the processor;
the six large dense matrices of every layer in DeepSeek's own 8 bits.
