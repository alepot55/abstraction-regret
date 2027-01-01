"""How much of the distance from CUDA closes with one text per lane? Written after the paper.

The Triton kernels of the paper give one text to a program of four warps, while CUDA gives one
text to a thread. This driver takes that apart, on the automata and the texts of the sweep of the
paper (`sweep_techniques.py`), and on the DFAs of its control (`dfa_latch_control.py`) with
random bytes:

  paper        the kernel of the paper, on the four warps that Triton takes by itself
  1warp        the same kernel on one warp
  lanes        32 texts per warp, one per lane; the warp leaves a loop all together
  retire       the same, with a compiler pass that lets each lane leave on its own
  gluon_*      Gluon, one text per warp and one per lane
  cuda, warp   the thread kernels of the paper

Every row agrees with the CPU reference before it is timed. The batch of the paper is small, and
the time of a short kernel has the launch from Python in it, so each point is also measured with
8 times as many texts.

    GPUFSM_AFTER_PAPER=1 GPUFSM_PERLANE=1 PERLANE_RETIRE_LIB=<lib> python scripts/after_paper.py

Without the last two variables the `retire` rows are left out. The output never goes to
`paper/data/`.
"""

from __future__ import annotations

import os
import statistics
import sys

from gpufsm.api import run_batch
from gpufsm.bench import random_batch, random_nfa
from gpufsm.bench.csvio import driver_out, environment, gpu_slug, guard_device, write_rows
from gpufsm.bench.generators import random_byte_batch
from gpufsm.bench.oracle import require
from gpufsm.core.dfa import random_dfa
from gpufsm.core.registry import Backend, Kind, available_backends, list_techniques

FIELDS = [
    "kind",
    "algorithm",
    "version",
    "num_states",
    "accept_prob",
    "n_strings",
    "slen",
    "median_ms",
    "min_ms",
    "max_ms",
    "samples",
    "times_cuda",
    "gpu",
    "torch",
    "triton",
]
SAMPLES, WARMUP = 9, 3
BATCHES = (2048, 16384)

# Version: backend and technique, for each algorithm.
SCAN = {
    "cuda": ("cuda", "multistream"),
    "warp": ("warp", "multistream"),
    "paper": ("triton", "multistream"),
    "1warp": ("triton", "multistream_1warp"),
    "lanes": ("triton", "lanes"),
    "lanes_retire": ("triton", "lanes_retire"),
    "gluon_text": ("triton", "gluon_text"),
    "gluon_lanes": ("triton", "gluon_lanes"),
    "gluon_lanes_retire": ("triton", "gluon_lanes_retire"),
}
WORKLIST = {
    "cuda": ("cuda", "worklist"),
    "paper": ("triton", "worklist"),
    "1warp": ("triton", "worklist_1warp"),
    "lanes": ("triton", "worklist_lanes"),
    "lanes_retire": ("triton", "worklist_lanes_retire"),
}
GATHER = {
    "cuda": ("cuda", "gather"),
    "warp": ("warp", "gather"),
    "paper": ("triton", "gather"),
    "1warp": ("triton", "gather_1warp"),
    "lanes": ("triton", "lanes"),
    "lanes_retire": ("triton", "lanes_retire"),
}


def cases():
    """(kind, algorithm, versions, automaton, states, accept_prob, length of a text, texts)"""
    for n in (32, 64):
        nfa = random_nfa(n, seed=1000 + n)
        for algorithm, versions in (("scan", SCAN), ("worklist", WORKLIST)):
            yield Kind.NFA, algorithm, versions, nfa, n, "", 256
    for accept_prob in (0.0, 0.02):
        for n in (1024, 16384):
            dfa = random_dfa(n, accept_prob=accept_prob, seed=n)
            yield Kind.DFA, "gather", GATHER, dfa, n, accept_prob, 1024


def times(automaton, batch: list[bytes], backend: str, technique: str) -> list[float]:
    require(automaton, batch, backend=backend, technique=technique)
    for _ in range(WARMUP):
        run_batch(automaton, batch, backend=backend, technique=technique)
    return [
        run_batch(automaton, batch, backend=backend, technique=technique)[0].kernel_ms
        for _ in range(SAMPLES)
    ]


def main() -> int:
    out = driver_out(f"results/after_paper_{gpu_slug()}.csv", (__doc__ or "").split("\n\n")[0])
    guard_device(out)
    env = environment()
    if env["gpu"] == "(none)":
        print("SKIP: no CUDA device. tests/test_lanes.py runs the new kernels on the CPU")
        return 0
    if os.environ.get("GPUFSM_AFTER_PAPER") != "1":
        print("set GPUFSM_AFTER_PAPER=1: without it the new kernels are not registered")
        return 2
    here = {b.value for b in available_backends()}
    for wanted in ("cuda", "warp", "triton"):
        if wanted not in here:
            print(f"without {wanted}: `gpufsm env` says why")
    print(f"{env['gpu']}, Triton {env.get('triton')}, median of {SAMPLES}, milliseconds")
    rows: list[dict[str, object]] = []
    for kind, algorithm, versions, automaton, states, accept_prob, slen in cases():
        for count in BATCHES:
            draw = random_batch if kind is Kind.NFA else random_byte_batch
            batch, _ = draw(count, slen)
            title = f"{kind.value} {algorithm}, {states} states, {count} texts of {slen}"
            print(f"\n{title}" + (f", accept {accept_prob}" if accept_prob != "" else ""))
            cuda = None
            for version, (backend, technique) in versions.items():
                if backend not in here or technique not in list_techniques(Backend(backend), kind):
                    continue
                ms = times(automaton, batch, backend, technique)
                median = statistics.median(ms)
                cuda = median if version == "cuda" else cuda
                ratio = round(median / cuda, 3) if cuda else ""
                print(f"  {version:20}{median:10.4f}   {ratio or '':>8} times CUDA", flush=True)
                rows.append(
                    {
                        "kind": kind.value,
                        "algorithm": algorithm,
                        "version": version,
                        "num_states": states,
                        "accept_prob": accept_prob,
                        "n_strings": count,
                        "slen": slen,
                        "median_ms": round(median, 5),
                        "min_ms": round(min(ms), 5),
                        "max_ms": round(max(ms), 5),
                        "samples": len(ms),
                        "times_cuda": ratio,
                        "gpu": env["gpu"],
                        "torch": env.get("torch", ""),
                        "triton": env.get("triton", ""),
                    }
                )
    print(f"\nwrote {write_rows(out, rows, FIELDS)} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
