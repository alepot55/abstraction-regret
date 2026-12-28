# Artifact Appendix

Artifact-evaluation appendix for *The Two Faces of Abstraction Regret: Control-Flow and
Memory-Layout Limits of GPU DSLs on Irregular Automata* (IEEE HPEC 2026). Companion to
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) (the full claim-to-command map),
[`METHODOLOGY.md`](METHODOLOGY.md) and [`THREATS.md`](THREATS.md).

## Abstract

The artifact is this repository: a registry-based framework with a CPU reference oracle, GPU
backends (CUDA, Triton, NVIDIA Warp), a Gluon compile probe, the versioned result CSVs
and the figure generator. It regenerates every figure from committed data with one command and
no GPU, validates every registered kernel bit-for-bit against the oracle, and compiles the
Gluon probe. The GPU portion runs on any CUDA device; results in the paper
are from an RTX 4070 (sm_89), cross-validated on an A100-80GB.

## Check-list

- **Algorithm:** NFA simulation (active set + epsilon closure) and DFA dense-table walk; a
  work-efficient worklist and a warp-per-string variant.
- **Program:** Python 3.10+ package `gpufsm`; CUDA C++ kernels via pybind11; Triton and Warp kernels.
- **Compilation:** CMake >= 3.18 through scikit-build-core (CUDA, opt-in); Triton and Warp are wheels.
- **Run-time environment:** Linux; CUDA toolkit for the GPU backends. **No admin rights needed** —
  Nsight counters are optional and no claim depends on them.
- **Hardware:** any CUDA GPU for the GPU claims; CPU-only suffices for correctness, the cost
  model and every figure.
- **Metrics:** throughput (Gbit/s), median with percentile-bootstrap CI95; predicted-vs-measured fit error.
- **Output:** CSVs in `paper/data/`, figures in `paper/figures/`, pass/fail from `pytest` and
  `scripts/oracle_gate.py`.
- **Disk / time:** < 100 MB checked out; CPU suite ~2 s; the GPU sweeps a few minutes on one GPU.
- **Public:** yes, MIT. **Archived DOI:** [10.5281/zenodo.25731468](https://doi.org/10.5281/zenodo.25731468) for v1.0.0,
  [10.5281/zenodo.25731467](https://doi.org/10.5281/zenodo.25731467) for the latest release.

## Installation

```bash
# CPU-only: correctness, cost model, every figure. No GPU.
python -m pip install -e ".[dev,paper]"

# GPU backends, on a CUDA box:
pip install -e ".[dev,triton,warp]" --config-settings=cmake.define.GPUFSM_BUILD_CUDA=ON
gpufsm env      # records python / backend availability + versions; check the backends are there
```

## Workflow

```bash
pytest -m "not gpu" -q                   # the CPU suite, no GPU
python paper/figures.py                  # every figure, from the committed CSVs, no GPU

python scripts/oracle_gate.py --require cuda,triton,warp   # correctness, strictly
python scripts/sweep_techniques.py       # throughput sweep        -> sweep_techniques.csv
python scripts/calibrate_costmodel.py    # cost-model fit          -> costmodel_rtx4070.csv
python scripts/validate_costmodel.py     # holdout + leave-one-out (printed)
python scripts/sweep_dfa.py              # DFA table-size sweep    -> dfa_regret_rtx4070.csv
python scripts/bench_worklist_warp.py    # warp-per-string speedup -> worklist_warp*.csv
python scripts/bench_worklist_shared.py  # shared-memory ablation  -> worklist_shared_*.csv
python scripts/ablate_scalar_control.py  # the causal tile-vs-scalar cliff
python scripts/regret_multiseed.py       # multi-seed robustness
python scripts/run_anmlzoo.py            # six real automata, oracle-gated
python scripts/second_gpu.py --profile rich   # cross-architecture re-run
python scripts/gluon_probe.py            # no GPU: 0 as listed, 1 different, 3 skipped
python scripts/dfa_latch_control.py      # the DFA latch control (docs/THREATS.md); run on an A100
```

## Expected results

| Experiment | Expected |
|---|---|
| `pytest -m "not gpu"` | all pass; the gpu-marked tests are deselected |
| `oracle_gate.py` | every available triple `ok`; a required-but-absent backend fails the run |
| `figures.py` | six figures rewritten; `git diff` shows only re-render noise |
| technique sweep | Triton 6-8x slower than CUDA at equal algorithm; Warp near parity |
| DFA sweep | CUDA and Warp rise then fall with table size; Triton flat at 29-32 Gbps |
| cost model | per-backend fit: <1% error at n=256, 20-60% at n=32/64 (launch overhead); predictive for CUDA, not for Triton |
| `gluon_probe.py` | exit 0: `scalar-loop` compiles, `tile-store` and `lane-loop` are refused |

## Evaluating this artifact honestly

[`THREATS.md`](THREATS.md) lists what an evaluator should attack, with an explicit status on
every entry. Two were found by auditing the code after the paper was written, and both have
since been measured rather than argued. The Triton kernels do not exit the input loop early
where CUDA and Warp do: immaterial on the NFA face, and on the DFA face worth most of the
reported regret -- `dfa_latch_control.py` puts the controlled number at 1.3-1.5x instead of
2.0-3.7x, and shows Warp and Triton level once the arms read the same bytes. The RTX 4070's L2
capacity was asserted (6 MB, the Ampere figure) rather than measured (36 MB); the code now reads
it from the device, and the cross-architecture cache-capacity argument that depended on the
wrong number has been withdrawn. Both are reproducible from this repository.
