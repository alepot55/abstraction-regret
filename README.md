# abstraction-regret

The same finite automata, with the same algorithm, in four GPU languages, timed against CUDA.

<p><picture>
  <source media="(min-width: 1012px) and (prefers-color-scheme: dark)" srcset=".github/readme/languages-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/languages-narrow-dark.svg">
  <source media="(min-width: 1012px)" srcset=".github/readme/languages-wide-light.svg">
  <img src=".github/readme/languages-narrow-light.svg" alt="Time relative to CUDA: NVIDIA Warp 0.85 to 0.9, CUDA 1, Gluon 2.7, Triton 6 to 8. Warp and CUDA code is for a thread, Gluon and Triton code for a tile.">
</picture></p>

One square is the time CUDA takes on an RTX 4070, and grey is the range. A tile is a block of data that a
group of threads works through together. Triton runs at its default settings. The paper calls this ratio
abstraction regret.

This is the artifact of
[The Two Faces of Abstraction Regret: Control-Flow and Memory-Layout Limits of GPU DSLs on Irregular Automata](https://doi.org/10.1109/HPEC72120.2026.11802060),
by Alessandro Potenza, IEEE HPEC 2026. It has the kernels, the CPU reference they are checked against,
the measurement scripts and the measured data. The Python package is called `gpufsm`.

## Try it without a GPU

You need Python 3.10 or later and a C++ compiler.

```bash
git clone https://github.com/alepot55/abstraction-regret
cd abstraction-regret
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,paper]"

# 1428 passed, 25 deselected
pytest -m "not gpu" -q

# draws six figures from the CSVs
python paper/figures.py
```

## What runs

<p><picture>
  <source media="(min-width: 1012px) and (prefers-color-scheme: dark)" srcset=".github/readme/automaton-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/automaton-narrow-dark.svg">
  <source media="(min-width: 1012px)" srcset=".github/readme/automaton-wide-light.svg">
  <img src=".github/readme/automaton-narrow-light.svg" alt="The text: a car at the arc, a cart. Ten rows, one for each letter of cat, cart and art. Squares turn black while the text spells the start of a word, and at the last character cart and art are found.">
</picture></p>

An example, computed with `gpufsm`: it looks for cat, cart and art at once. A row is a state, a column a
character. Black is an active state, green a word found.

- **NFA**, the automaton above. Several states can be active, so the work depends on the text.
- **DFA**, the other kind. One state is active, and each character is one read from a table, which in the
  measurements takes from 1 to 128 MB.

Every language gets the same automaton in the same arrays and runs the same algorithm. A kernel is timed
only after its answers and match lengths agree with the CPU reference.

## Results

Median time relative to CUDA. Under 1 is faster than CUDA, and an empty cell was not measured.

| | Warp | Gluon | Triton |
| --- | --- | --- | --- |
| NFA, RTX 4070 | 0.85 to 0.9 | 2.7 | 6 to 8 |
| NFA, A100 | 0.80 to 0.83 | | 3.2 |
| DFA, RTX 4070, as in the paper | 1.4 to 2.3 | | 5 to 13 |
| DFA, A100, all reading the same bytes | 1.2 to 1.5 | | 1.3 to 1.5 |

Sources, by row: [`sweep_techniques.csv`](paper/data/sweep_techniques.csv) and
[`regret_multiseed_rtx4070.csv`](paper/data/regret_multiseed_rtx4070.csv),
[`regret_a100.csv`](paper/data/regret_a100.csv),
[`dfa_regret_rtx4070.csv`](paper/data/dfa_regret_rtx4070.csv),
[`dfa_latch_a100.csv`](paper/data/cross_arch/dfa_latch_a100.csv). Gluon is from table 2 of the paper.

**The paper's reading.** Warp and Triton are both high-level Python, CUDA and Gluon both low-level. On the NFA
the cost follows what the code is written for, a thread or a tile. What the paper finds missing in the tile
languages is a read by a single thread inside a tile, at an address that depends on the data.

**Gluon** is Triton's lower-level frontend. Its kernel and its CSV are not in this repository, so its number
cannot be measured again from here. `python scripts/gluon_probe.py` shows without a GPU which loops
Gluon compiles: one with bounds read from memory does, one of its own for each lane of a tile does not.

**With a faster algorithm** the gap stays. A worklist visits only the active states: at 32 and 64 states CUDA
reaches 164 to 170 gigabits per second and Triton 24 to 25, about 7 times less.

### On the DFA, most of Triton's gap is reading past the match

<p><picture>
  <source media="(min-width: 1012px) and (prefers-color-scheme: dark)" srcset=".github/readme/control-wide-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset=".github/readme/control-narrow-dark.svg">
  <source media="(min-width: 1012px)" srcset=".github/readme/control-wide-light.svg">
  <img src=".github/readme/control-narrow-light.svg" alt="Time relative to CUDA on an A100, for tables of 1, 4, 16 and 64 MB. Texts that match early: Triton 3.65, 3.31, 3.15 and 2.04, Warp 2.05, 2.09, 2.01 and 1.63. Texts that never match: Triton 1.45, 1.46, 1.36 and 1.33, Warp 1.30, 1.46, 1.44 and 1.18.">
</picture></p>

Time relative to CUDA on an A100, by size of the table. One block is the time CUDA takes.

The paper reports 5 to 13 for Triton here. In that measurement every text matched after about 50 of its 1,024
bytes, where CUDA and Warp stop and the Triton kernel does not. When no text matches, Triton and Warp are
within 13 percent of each other, so the DFA is no evidence that writing for a tile costs time. The NFA is. This
control ran after the paper, on an A100 and not yet on the RTX 4070.

### After the paper: most of the NFA gap is one text for 128 threads

A Triton kernel of the paper gives one text to a program, and its 128 threads repeat the same work. A CUDA
thread has a text of its own. Written with one text per lane, the same algorithm comes much closer:

| NFA scan, 2,048 texts | NVIDIA L4 | A100 |
| --- | --- | --- |
| Triton, the kernel of the paper | 6.2 to 6.7 | 2.6 to 3.0 |
| the same on one warp | 2.5 to 2.7 | 1.1 to 1.3 |
| Triton, one text per lane | 1.9 | 1.6 to 1.9 |
| the same, each lane with its own exit | 1.5 | 1.2 to 1.4 |

Time relative to CUDA, with 32 and 64 states. The last row needs a compiler pass,
[triton-perlane-retire](https://github.com/alepot55/triton-perlane-retire). So the 6 to 8 of the paper is the
price of the scalar program, which is the natural one to write, and not the best Triton can do. With
16,384 texts the kernel of the paper is 38 to 43 times slower than CUDA on the L4, and one text per lane 1.7.
The worklist closes less, to 2.5 to 4.1.

Measured in January 2027, not yet on the RTX 4070. All the numbers, the DFA and Gluon are in
[`docs/AFTER_THE_PAPER.md`](docs/AFTER_THE_PAPER.md). The data and the kernels of the paper are as they were.

## Limits

- **Triton's defaults.** A Triton program gets 4 warps, and in the kernels of the paper all four repeat the work
  of one text. The section above measures what that costs.
- **Small automata.** On the NFA, Warp and Gluon were compared at up to 64 states and Triton at up to 500.
- **Not a fast engine.** On six real automata from ANMLZoo, with up to 48,005 states, the best kernel does
  0.003 to 4.5 gigabits per second. The study measures a ratio at a fixed algorithm.
- **Measured, not derived.** The ratio needs the CUDA kernel, written by hand, as its reference.

<details>
<summary>All the threats to validity, with their status</summary>

[`docs/THREATS.md`](docs/THREATS.md) has the evidence, with file and line.

1. **The Triton kernels do not leave the input loop early.** CUDA and Warp do. On the DFA it explains most of
   the gap, as the figure above shows. On the NFA the texts are read almost whole (202 to 254 of 256 bytes),
   and the effect is 1.0 to 1.3 times. Measured on an A100, still to run on the RTX 4070.
2. **The L2 cache of the RTX 4070 was assumed to be 6 MB. It is 36.** Fixed: the code reads it from the device,
   and the paper does not attribute the peak of CUDA's DFA curve to the cache.
3. **Triton keeps the active states in global memory, CUDA and Warp in registers.** Answered: Triton's worklist
   keeps them in a register, and the ratio is the same (7.0 and 6.5 at 32 and 64 states, against 6.9 and 6.3).
4. **Two scripts were fixed after their CSV was measured.** Both need a new run.
   `regret_multiseed_rtx4070.csv` used one repeated text, so all threads took the same path, and 4 of its 15
   automata accept before reading a byte. That is where its 3.34 for Warp comes from, so use its medians. Open.
   `scalar_ablation_rtx4070.csv` compares kernels that differ in arithmetic too: its 16 times is an upper bound. Open.
5. **The shared-memory test stops at 1,536 states.** There it changes nothing (0.99 to 1.10 times). Larger
   automata are untested. Open.
6. **`run_batch` builds a new executor at every call.** No effect on the published times, which cover the
   kernel only.
7. **`multistream_async` is timed end to end,** the others on the kernel only. The bias, about 6 percent, is
   against it. Open.
8. **Warp is timed with the host clock,** the others with CUDA events. About 0.1 percent of the shortest
   measurement.
9. **A green `pytest -m gpu` can mean that nothing ran,** because a missing backend is skipped. Fixed:
   `scripts/oracle_gate.py` fails instead, and every script that times an automaton first checks it against the
   CPU reference.
10. **Throughput is far from the state of the art.** By design: the algorithm is simple enough to write in four
    languages.
11. **Four CSVs were condensed by hand** from the output of a script or of the profiler.
    [`paper/data/README.md`](paper/data/README.md) says which, and what the hand did.
12. **Triton runs with its default of 4 warps,** and every warp repeats the work of one text. Measured after the
    paper on an L4 and an A100, still to run on the RTX 4070.
13. **The Gluon kernel and its CSV are missing here.** Open.

</details>

## Measure it again

You need an NVIDIA GPU and the CUDA toolkit.

```bash
pip install -e ".[dev,triton,warp]" --config-settings=cmake.define.GPUFSM_BUILD_CUDA=ON

# what was built, and why the rest was not
gpufsm env

# every kernel against the CPU reference
python scripts/oracle_gate.py --require cuda,triton,warp

# the NFA on your GPU
python scripts/sweep_techniques.py --out sweep.csv
```

Without a CUDA compiler the install still succeeds and leaves the CUDA kernels out. Run the gate first: it
fails when a language is missing, while `pytest -m gpu` skips it and passes. Its last full run, on an A100,
checked 18 kernels.

The RTX 4070 numbers were taken with Triton 3.5.1, Warp 1.14, PyTorch 2.9 and CUDA toolkit 13. `pip` installs
newer versions. On another GPU expect the same order, with other ratios (Triton takes 3.2 times as long as CUDA
on an A100) and another throughput.

<details>
<summary>Every claim, its command and its data</summary>

Run from the root of the repository. The CSVs are in `paper/data/`. A script refuses to overwrite a CSV
measured on another GPU: give it `--out`.

| Claim | Command | Data |
| --- | --- | --- |
| Throughput by kernel and size, NFA | `python scripts/sweep_techniques.py` | `sweep_techniques.csv` |
| The ratio over 5 seeds and 3 sizes | `python scripts/regret_multiseed.py` | `regret_multiseed_rtx4070.csv` (needs a new run) |
| Throughput by table size, DFA | `python scripts/sweep_dfa.py` | `dfa_regret_rtx4070.csv` |
| DFA when every kernel reads the same bytes | `python scripts/dfa_latch_control.py` | `cross_arch/dfa_latch_a100.csv` |
| NFA ratio and DFA curve on an A100 | `python scripts/second_gpu.py --profile rich` | `regret_a100.csv`, `dfa_knee_a100.csv`, `dfa_knee_rich_a100.csv` |
| Tile against scalar code inside Triton | `python scripts/ablate_scalar_control.py` | `scalar_ablation_rtx4070.csv` |
| One warp per text against one thread | `python scripts/bench_worklist_warp.py` | `worklist_warp_rtx4070.csv`, `worklist_warp_batch_rtx4070.csv` |
| Shared memory changes nothing | `python scripts/bench_worklist_shared.py` | `worklist_shared_rtx4070.csv` |
| Six real automata from ANMLZoo | `python scripts/run_anmlzoo.py` | `real_automata_throughput_rtx4070.csv` |
| Cost model, fit | `python scripts/calibrate_costmodel.py` | `costmodel_rtx4070.csv` |
| Cost model, prediction (no GPU) | `python scripts/validate_costmodel.py` | printed |
| What Gluon compiles (no GPU) | `python scripts/gluon_probe.py` | printed |
| Profiler counters | `ncu` on `scripts/profile_target.py`, see [`docs/PROFILING.md`](docs/PROFILING.md) | `nsight_rtx4070.csv` |
| The six figures (no GPU) | `python paper/figures.py` | `paper/figures/` |

Three things that go wrong:

- `GPUFSM_BUILD_CUDA=ON` as an environment variable does nothing. Use the `--config-settings` above.
- A CUDA toolkit newer than the driver rejects embedded PTX, so the build targets fixed architectures (Turing
  to Ada). For another GPU set `CMAKE_CUDA_ARCHITECTURES` with the `-real` suffix.
- Warp sometimes fails at start with CUDA error 716, which spoils the whole process. Run the script again.

[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md) has the long version, and
[`docs/ARTIFACT_APPENDIX.md`](docs/ARTIFACT_APPENDIX.md) the check-list for artifact evaluation.

</details>

## Use the package

```python
from gpufsm import Backend, NFABuilder, random_dfa, run, run_batch

b = NFABuilder()
s0, s1 = b.add_state(), b.add_state(accept=True)
b.set_start(s0)
b.add_transition(s0, "a", s1)

r = run(b.build(), b"a")        # on the CPU reference
print(r.accepted, r.match_len)  # True 1

# a table of 4 MB; the backend can be CUDA, TRITON or WARP
dfa = random_dfa(4096, seed=0)
run_batch(dfa, [b"abc", b"xyz"], backend=Backend.CPU)
```

```bash
# every kernel available here, by language
gpufsm list

# the NFA kernels against the CPU reference
gpufsm verify

# time one kernel, or all of them
gpufsm bench --backend cpu --size 4096 --repeats 10
gpufsm sweep --out sweep.csv
```

<details>
<summary>The kernels, and how to add one</summary>

| | NFA | DFA |
| --- | --- | --- |
| CPU | `reference`, `bitmap` | `reference` |
| CUDA | `dense`, `bitpacked`, `multistream`, `multistream_shared`, `multistream_async`, `worklist`, `worklist_global`, `worklist_warp`, `worklist_shared`, `worklist_compact` | `gather` |
| Triton | `dense`, `bitpacked`, `multistream`, `worklist` | `gather` |
| Warp | `multistream` | `gather` |

The numbers above compare `multistream`, which scans every state, and `gather`. Pass a name as `technique=`.

A new kernel is one module with one `@register(Kind, Backend, "name")` line. It must return the same
`(accepted, match_len)` as `gpufsm.reference`. See [`CONTRIBUTING.md`](CONTRIBUTING.md).

</details>

<details>
<summary>Where things are</summary>

| Path | What |
| --- | --- |
| `src/gpufsm/core/` | automata, arrays, bit packing, registry, result types |
| `src/gpufsm/reference.py` | the CPU reference: `simulate` and `simulate_dfa` |
| `src/gpufsm/api.py` | `run`, `run_batch`, `benchmark` |
| `src/gpufsm/backends/` | the kernels: `cpu.py`, `cuda/`, `triton/`, `warp/` |
| `src/gpufsm/bench/` | random automata, timing, the check against the reference, CSV files |
| `src/gpufsm/io/` | the ANML parser and the ANMLZoo download |
| `scripts/` | one script per measurement |
| `paper/data/` | the measured CSVs, and [where each comes from](paper/data/README.md) |
| `paper/figures.py` | draws the six figures |
| `tests/` | the CPU suite, and the tests marked `gpu` |
| `docs/` | [architecture](docs/ARCHITECTURE.md), [method](docs/METHODOLOGY.md), [threats](docs/THREATS.md), [reproducibility](docs/REPRODUCIBILITY.md), [cost model](docs/RESULTS_COSTMODEL.md), [kernel experiments](docs/KERNEL_EXPERIMENTS.md) |

</details>

Later work, outside the paper: Triton and Gluon kernels that follow one text per lane, as a CUDA thread does
([`docs/AFTER_THE_PAPER.md`](docs/AFTER_THE_PAPER.md)), and
[triton-perlane-retire](https://github.com/alepot55/triton-perlane-retire), a compiler pass that lets each lane
leave a loop on its own.

## Cite

```bibtex
@inproceedings{potenza2026abstractionregret,
  author    = {Potenza, Alessandro},
  title     = {The Two Faces of Abstraction Regret: Control-Flow and Memory-Layout
               Limits of {GPU} {DSLs} on Irregular Automata},
  booktitle = {2026 IEEE High Performance Extreme Computing Conference (HPEC)},
  year      = {2026},
  pages     = {1--7},
  doi       = {10.1109/HPEC72120.2026.11802060}
}
```

To cite the software, use [`CITATION.cff`](CITATION.cff) or its DOI on Zenodo,
[10.5281/zenodo.25731467](https://doi.org/10.5281/zenodo.25731467), which leads to the latest version.
The text of the paper is on IEEE Xplore, not here.

## Origin

The work began in 2025 as a course project for Advanced Computer Architectures at Politecnico di Milano. Davide
Conficconi and Filippo Del Nero (NECST Laboratory, DEIB) proposed the research idea, supervised the project
and guided the drafts that followed it. Alessandro Potenza carried it out with Francesco Poloni, starting from
automata code shared by Filippo Del Nero. The code in this repository was written for the HPEC study.

## Licence

[MIT](LICENSE). The ANMLZoo automata are not included: they are downloaded from
[jackwadden/ANMLZoo](https://github.com/jackwadden/ANMLZoo) when a script needs them, and each file is checked
by SHA-256.
