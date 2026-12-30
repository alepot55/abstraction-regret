# After the paper: one text per lane

Work of December 2026. Nothing on this page is in the paper, and no number of the paper changes.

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

## What is not known yet

**The times.** They need a GPU, and there are none here. The result can go either way: the tile may
close most of the distance from CUDA, which would make the 6 to 8 times a price of how the program
is written, or the votes and the masks may eat what it gains.

```bash
export GPUFSM_AFTER_PAPER=1
export GPUFSM_PERLANE=1 PERLANE_RETIRE_LIB=<build>/libPerLaneLoopRetirement.so  # for `_retire`
python scripts/oracle_gate.py --require cuda,triton,warp
python scripts/after_paper.py
```

The driver puts the versions of one algorithm next to each other, on the automata of the paper's
sweep, and writes to `results/`, never to `paper/data/`.
