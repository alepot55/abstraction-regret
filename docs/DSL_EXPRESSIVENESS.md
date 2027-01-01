# DSL Expressiveness on Irregular Automata — the Abstraction Spectrum

Generated: 2026-06-25 (session 2). Hardware: RTX 4070 (sm_89). Triton 3.5.1, Warp 1.14.0,
CUDA toolkit 13.3 / driver 580 (max CUDA 13.0).

This note records *which GPU programming models can express* the irregular NFA
kernel, and at what cost — the empirical backbone of the "abstraction regret" thesis:
**for irregular automata the binding constraint is the data-dependent control flow a DSL
lets you express, not only the memory layout.** Each row is backed by a real attempt
in this repo, except the 2.7 of Gluon, which is from the paper.

## The kernel's irreducible needs

An NFA step over CSR transitions requires, per active state `s`:
1. a **scalar** membership test on the active-set bitmask,
2. a **data-dependent inner loop** `for k in range(row_ptr[s], row_ptr[s+1])` whose bounds
   are *loaded values*, and
3. a **scatter** `next |= 1 << target[k]` into the next-state bitmask.

This is scalar, branch-heavy, scatter-heavy work — the opposite of dense tile/tensor algebra.

## Results (this repo, validated against the `reference.py` oracle)

| Model | Abstraction | Expresses the NFA kernel? | Evidence | Verdict |
|---|---|---|---|---|
| **CUDA** | low (C++ SIMT) | **Yes**, fully | `dense`, `bitpacked`, `multistream`, `multistream_shared`, `multistream_async` all pass | Full control: scalar branches, dynamic loops, register/shared/global, bit ops, streams |
| **NVIDIA Warp** | high (Python, **thread-SIMT**) | **Yes** | `warp/multistream` passes (≤64 states, register `uint64`) | Python productivity *and* a thread model that expresses per-state control flow + bit ops |
| **Triton** | high (Python, **tile/SPMD**) | **Partially** — only as a single unrolled program | `dense`, `bitpacked`, `multistream` pass, but: `return` forbidden in loops (needs a `done`-latch rewrite); int literals truncate to int32 (bit masks must be `int64` scalars); cannot place CSR in shared memory (compiler-owned) | Works but fights the model; no explicit memory-layout control |
| **Gluon** (Triton experimental low-level) | low (tile + **explicit layouts/shared mem**) | **Yes**, as one scalar program per text | the paper, Table II, and the probe below | 2.7x CUDA. A loop with loaded bounds compiles; a loop of its own for each lane of a tile does not |
| **Tensor-only DSLs** (cuTile/Tile IR, CUTLASS CuTe DSL, ThunderKittens, JAX/Pallas, TileLang) | high (tile/tensor) | **No** | not attempted — dense-tile/tensor-core model; automata scatter/branch must be faked as masked dense ops | Off-axis for irregular automata; discuss in related work, do not benchmark |

Update (work-efficient worklist): Triton **can** express the work-efficient active-set
kernel too — `libdevice.ffs` + a data-dependent `while` loop iterate set bits — and it is
validated against the oracle. But it still pays **~6.5× regret vs CUDA** on that kernel
(CUDA worklist 164–170 Gbps vs Triton worklist 24–25 Gbps at ≤64 states), essentially the
same as the 6–8× on the full-scan kernel. So for Triton **expressibility ≠ efficiency**: even when it expresses
the right algorithm, the tile/SPMD model imposes a large constant penalty on scalar,
data-dependent automata work.

## Gluon: what it expresses and what it does not

**Corrected in December 2026.** This page used to say that Gluon cannot express the kernel,
because `gl.load` always returns a tile. That was wrong. `gl.load` of a scalar pointer returns a
scalar, and the scalar can drive a loop. The paper has the kernel in Gluon at 2.7 times the time
of CUDA (Table II). The error came from the first version of the probe: the compiler refused the
kernel for its last line, a tile stored through a scalar pointer, and the refusal was read as a
verdict on the loop.

`scripts/gluon_probe.py` now compiles three kernels and says which ones pass. It needs the Triton
wheel and no GPU:

```
$ python scripts/gluon_probe.py
Triton 3.9.0
scalar-loop  compiled  as listed
tile-store   refused   as listed
             Value argument cannot be block type if pointer argument is not a block
lane-loop    refused   as listed
             TypeError("For lower bound must be a scalar, got <['32'], int32, ...
```

| Kernel | What it asks | Triton 3.5.1 and 3.9.0 |
|---|---|---|
| `scalar-loop` | a loop whose bounds are loaded from memory, one text per program | compiles |
| `tile-store` | the old probe: the same loop, then a tile stored through a scalar pointer | refused, for the store |
| `lane-loop` | each lane of a tile loops between the bounds it has read | refused |

So the limit is narrower than this page claimed. A Gluon program can follow the automaton as one
scalar program. It cannot give each lane of a tile its own loop, which is what a CUDA or Warp
thread does. CI runs the probe on the version of the paper, 3.5.1.

What it can do, tried on Triton 3.9.0, is one loop for the tile that goes on while any lane has work,
`while gl.max(active) > 0`, with a mask. `gluon_lanes` is written that way. The lanes leave it together
([`AFTER_THE_PAPER.md`](AFTER_THE_PAPER.md)).

The kernel behind the 2.7 and its CSV are not in this repository.

## What follows

- **Thread models** (CUDA, Warp) express the kernel as it is, one text per thread. Warp is a
  high-level Python DSL and still stays near CUDA.
- **Tile models** (Triton, Gluon) express it as one scalar program per text. Both pay for it:
  6 to 8 times CUDA in Triton, 2.7 in Gluon.
- **Tensor-only models** (cuTile, CuTe DSL, ThunderKittens, Pallas, TileLang) were not tried.

The ratio does not follow how high-level a language looks: Warp and Triton are both high-level
Python, and sit at the two ends. Part of the distance between Triton and Gluon is the number of
warps, 4 by default in Triton (see the limits in the README).

## Reproduce

`python scripts/gluon_probe.py` needs no GPU. The Warp kernel is `backends/warp/nfa.py`, and the
CUDA, Triton and Warp kernels are checked by `python scripts/oracle_gate.py` on a GPU.
