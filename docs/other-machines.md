# On another machine

Everything on the cards is the same everywhere: four V100-SXM2 32 GB on one NVLink board. The host decides the rest. Our figures come from a Threadripper PRO 3945WX: 12 cores with AVX2, in two
halves with a link of their own to memory, and eight channels of DDR4 at 2933 MT/s. What is marked MEASURED was measured there; the rest of this page is arithmetic from it.

## Memory speed decides the speed of writing

An expert that is not on the cards is 18.2 MB, and a round of writing waits while it is read. So the first question to a host is not how many cores it has, but how many GB/s its memory gives them:

| Memory reaches the cores with | Reading one expert | Reading 40, what a round misses on the mean |
|---|---:|---:|
| 78 GB/s (ours, MEASURED) | 0.23 ms | 9.3 ms |
| 100 GB/s | 0.18 ms | 7.3 ms |
| 150 GB/s | 0.12 ms | 4.8 ms |

The arithmetic runs beside the reading and adds less than a tenth to it.

- **Fill all channels**, one module each. Eight channels with four modules give half the speed.
- **Count the groups of cores, not the cores.** In an AMD EPYC or Threadripper every group of cores has a link of its own to memory; one of ours carries 39 GB/s (MEASURED), whatever its cores do. A processor with four or eight groups reads faster than one with two.
- **Two sockets, or several memory nodes in one**: `scripts/cores.py` sees them. The first half of the threads works in the first half of the nodes, the second in the second, and the
  experts are laid so that each half finds there what it reads (MEASURED with eight threads: 74 GB/s, against 70 with the nodes in turn and 61 with everything in one).

## Cores

The server gets four cores with both their threads, for its four workers and the rest of it; the others compute experts, with both their threads as long as that is not more than 24 threads. `scripts/cores.py` divides them from the machine's
layout: the four are the last cores of four groups, two in each half of the processor, so that the computing threads find the same share of every cache and of the way to memory. Eight cores are the least.
Twelve suffice for our 78 GB/s. The program hands its work out in small pieces, and a thread that has none left takes some of another's: with sixteen threads on eight cores two missing experts took 0.49 ms, with eight
threads 0.52 (MEASURED with nothing else running). Faster memory wants more cores, about one for every 10 GB/s. `RAM_THREADS` in `config/settings.env` sets another number of threads.
The threads of the server's cores, all but the one that chooses the experts for the cards, help with the long lists of a prompt, at the lowest priority the system has, as long as that makes no more than 24 threads in all.

**AVX-512** is not used and not needed.

## Memory size

| Memory | What happens |
|---|---|
| 256 GB | does not work: the experts alone are 260 GiB |
| 384 GB | experts and server fit, with more for `/dev/shm` than its usual half; the Engram table (103 GiB) is partly read from the drive, which should be an NVMe |
| 512 GB | everything fits; `/dev/shm` must be allowed more than its usual half ([RUNNING.md](../RUNNING.md#what-you-need)) |
| 768 GB and more | everything fits, nothing to set |

## PCIe

Long prompts, and the experts that follow the chat, come over the board's link. Ours reaches the four cards together with 26.5 GB/s (MEASURED; x8 Gen3 a card, one x16 Gen4 link above the board). Behind an x16 Gen3 link expect half of that: long prompts are
read more slowly, and the set of experts follows a change of subject later. `scripts/check.sh` measures yours.

## Cards

Attention and the experts on the cards wait for card memory most of the time, so a higher memory clock helps more than a higher power limit. How ours is set, on cards that pass its tests:
[v100-memory-clock](https://github.com/ProprietaryLegal/v100-memory-clock).

If you run it somewhere else, the file of `scripts/bench.sh` in an issue is worth more than any estimate here.
