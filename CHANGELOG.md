# Changes

## 2026-12-28: new name

This build is now the **V100 Mega Speed Honeypot V-4**; the number is the number of cards. It was called Volta 4X AmPLIfy. GitHub leads old links and old clones to the new address; the code and the settings are the same,
and its page on Hugging Face keeps the old name.

## 2026-12-27: the conversion works again

`scripts/convert.sh` read 6 MB of names, shapes and tables from a model page whose publisher replaced the files on December 27, so a new install stopped there.
They are now in this repository. The converted files are the same, byte for byte. Reported by u/Realistic_Gap_5871.

## First release

DeepSeek-V4.1-Flash-1214 on four V100-SXM2 32 GB: every routed expert in host memory at DeepSeek's own 4 bits, two fifths of them on the cards too, the rest computed by the processor;
the six large dense matrices of every layer in DeepSeek's own 8 bits.
