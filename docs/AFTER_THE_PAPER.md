# After the paper: one text per lane

Work of December 2026 and January 2027. Nothing on this page is in the paper, and no number of the paper changes.

## The question

In the paper a Triton program follows one text. It has four warps, the default, and all their 128
threads repeat the same scalar work. A CUDA program follows one text per thread. The 6 to 8 times
between the two is what a user pays who writes the natural scalar program. It leaves open how much
of it Triton could give back with another program.

The other program is this: one warp, a tile of 32 texts, one per lane. Every loop becomes
`while tl.max(active)`, with a mask for the lanes that still have work. That is the same algorithm
and, on paper, the same work per thread as CUDA.

One difference stays. Triton gives such a loop one exit for the whole warp: the lanes vote in
every iteration, and leave together. The compiler pass
[triton-perlane-retire](https://github.com/alepot55/triton-perlane-retire) gives each lane its own
exit.

## The kernels

| Technique | Texts per warp | Algorithm | Loops |
| --- | --- | --- | --- |
| `multistream_1warp`, `worklist_1warp`, `gather_1warp` | 1 | those of the paper, same kernels | scalar |
| `lanes` (NFA, DFA) | 32 | `bitpacked.cu`, `dfa.cu` | one exit per warp |
| `worklist_lanes` | 32 | `worklist_register.cu` | one exit per warp |
| `gluon_text` | 1 | `bitpacked.cu` | scalar |
| `gluon_lanes` | 32 | `bitpacked.cu` | one exit per warp |
| the last four with 32 texts, `_retire` | 32 | the same | one exit per lane |

The NFA kernels hold at most 64 states, the sizes of the main comparison of the paper. The Gluon
kernels are new and are not the one of the paper.

They are off by default. The drivers of the paper measure every technique they find, and must find
the ones of the paper.

## What is known without a GPU

`pytest tests/test_lanes.py` compiles the kernels with Triton 3.9.0 for an RTX 40 card and executes
the PTX on the CPU, one warp at a time. On random automata and texts of different lengths, all the
verdicts are those of `gpufsm.reference`, with the lanes together or in random order, with the pass
and without.

In the PTX the pass removes every vote:

| Kernel | `redux.sync` | With the pass |
| --- | --- | --- |
| DFA `lanes` | 1 | 0 |
| NFA `lanes`, 8 states | 25 | 0 |
| NFA `worklist_lanes` | 9 | 0 |

## Times

Median time relative to CUDA on the same card, over the automata of each row. Measured on 1 January
2027 with Triton 3.9.0, on rented cards. Every kernel passed the check against the CPU reference on
both cards before it was timed.

**2,048 texts, the batch of the paper**

| | Paper's kernel | On one warp | One text per lane | With the pass | Warp |
| --- | --- | --- | --- | --- | --- |
| NFA, scan, L4 | 6.2 to 6.7 | 2.5 to 2.7 | 1.9 | 1.5 | 0.9 |
| NFA, scan, A100 | 2.6 to 3.0 | 1.1 to 1.3 | 1.6 to 1.9 | 1.2 to 1.4 | 0.7 to 0.9 |
| NFA, worklist, L4 | 5.5 to 5.9 | 3.4 to 4.2 | 3.4 | 3.2 to 3.3 | |
| NFA, worklist, A100 | 3.2 | 1.9 | 2.5 | 1.8 to 1.9 | |
| DFA, L4 | 2.2 to 3.2 | 1.3 to 2.1 | 1.2 to 2.0 | 1.1 to 2.0 | 1.5 to 2.8 |
| DFA, A100 | 1.4 to 1.9 | 0.7 to 1.4 | 1.0 to 1.6 | 0.9 to 1.4 | 1.2 to 1.8 |

**16,384 texts**

| | Paper's kernel | On one warp | One text per lane | With the pass | Warp |
| --- | --- | --- | --- | --- | --- |
| NFA, scan, L4 | 38 to 43 | 13 to 14 | 1.7 | 1.3 | 1.0 |
| NFA, scan, A100 | 19 to 21 | 6.6 to 7.0 | 1.9 | 1.5 | 0.9 |
| NFA, worklist, L4 | 19 to 20 | 7.4 to 8.1 | 3.4 | 3.3 | |
| NFA, worklist, A100 | 15 | 5.7 to 6.1 | 3.1 to 4.1 | 2.8 to 3.1 | |
| DFA, L4 | 6.5 to 12 | 2.9 to 4.9 | 1.1 to 2.0 | 1.1 to 1.8 | 1.3 to 2.4 |
| DFA, A100 | 5.8 to 8.1 | 2.5 to 4.2 | 1.2 to 1.7 | 1.0 to 1.5 | 1.4 to 2.0 |

All the rows: [`l4.csv`](after-the-paper/l4.csv), [`a100.csv`](after-the-paper/a100.csv).

## What they say

- **The paper's ratio is there again.** On the L4, the generation of the RTX 4070, its kernels are 6.2
  to 6.7 times slower than CUDA. The paper has 6 to 8 on the RTX 4070.
- **Most of it is the way the kernel is written.** With one text per lane the scan costs 1.6 to 1.9
  times CUDA, with the same algorithm in the same language. So the 6 to 8 is what the
  scalar program costs, one text for 128 threads, and not what Triton costs at best.
- **Two causes can be told apart.** On the L4, one warp instead of four takes the scan from about 6.5
  to 2.6, and filling the lanes takes it to 1.9.
- **The shared exit costs about a quarter.** The pass takes the scan from 1.9 to 1.5 on the L4.
- **The batch of the paper is small.** With 8 times as many texts, CUDA's scan takes 1.2 times as
  long on the L4, and no longer on the A100. A kernel that gives a text to 128 threads fills the card
  first, so its ratio grows with the batch: 38 to 43 at 16,384 texts.
- **The worklist keeps a gap.** With one text per lane it is still 2.5 to 4.1 times CUDA, and the pass
  does not close it. The cause was not looked for. These kernels take 0.04 to 0.25 milliseconds, so the
  launch is part of the time.
- **Gluon gives the time of Triton** when both have one text per lane, within 1 percent.

The distance that is left, 1.3 to 1.5 times with the pass, is the part that this page cannot give to
the way the kernel is written. What the paper says about which languages have a read by a single
thread inside a tile does not depend on these times.

**Not done:** the RTX 4070, the card of the paper, and automata above 64 states.

## Run it

```bash
export GPUFSM_AFTER_PAPER=1
export GPUFSM_PERLANE=1 PERLANE_RETIRE_LIB=<build>/libPerLaneLoopRetirement.so  # for `_retire`
python scripts/oracle_gate.py --require cuda,triton,warp
python scripts/after_paper.py
```

The driver puts the versions of one algorithm next to each other, on the automata of the paper's
sweep, and writes to `results/`, never to `paper/data/`.
