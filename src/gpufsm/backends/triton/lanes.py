"""One text per lane: Triton kernels written after the paper.

**No number of the paper comes from this file.** Its Triton kernels give one text to one
program, four warps that all repeat the same scalar work, while CUDA and Warp give one text to
one thread. Here a program is one warp and its tile is 32 texts, so a lane does what a CUDA
thread does. The algorithms are those of the paper:

- ``lanes``: the full scan of ``bitpacked.cu`` on at most 64 states, or the DFA walk
- ``worklist_lanes``: the active set of ``worklist_register.cu``

``multistream_1warp``, ``worklist_1warp`` and, for the DFA, ``gather_1warp`` are the kernels of
the paper, unchanged, on one warp instead of the four that Triton takes by itself. The Gluon
kernels are in ``gluon.py``.

Every ``while tl.max(...)`` below is one exit for the whole warp, because that is how Triton
lowers it. ``GPUFSM_PERLANE=1`` loads https://github.com/alepot55/triton-perlane-retire, a
compiler pass that gives each lane its own exit, and registers the same kernels again with
``_retire`` at the end of the name. The verdicts are the same with and without it.

What this measures, and how to run it, is in ``docs/AFTER_THE_PAPER.md``.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ...core.dfa import DFA
from ...core.nfa import ANY_SYMBOL, NFA
from ...core.packing import WORD_BITS, accept_bitmask
from ...core.registry import Automaton, Backend, Kind, register
from ...core.result import Result, batch_results
from ._common import DeviceCSR, stage_batch, timed_launch
from .dfa import TritonDFAExecutor
from .gluon import gluon_lanes_kernel, gluon_text_kernel
from .multistream import TritonMultistreamExecutor
from .worklist import TritonWorklistExecutor

LANES = 32
"""Lanes of a warp, and texts of a program."""


@triton.jit
def scan_closure(states, eps_row_ptr, eps_targets, NUM_STATES: tl.constexpr):
    """Epsilon closure by NUM_STATES passes over all the states, as in ``bitpacked.cu``."""
    for _ in range(NUM_STATES):
        for s in range(NUM_STATES):
            on = ((states >> s) & 1) != 0
            k = tl.where(on, tl.load(eps_row_ptr + s), 0)
            end = tl.where(on, tl.load(eps_row_ptr + s + 1), 0)
            while tl.max((k < end).to(tl.int32)) > 0:
                more = k < end
                target = tl.load(eps_targets + k, mask=more, other=0).to(tl.int64)
                states |= tl.where(more, 1 << target, 0)
                k += 1
    return states


@triton.jit
def lanes_nfa_kernel(
    sym_row_ptr,
    sym_targets,
    sym_symbols,
    eps_row_ptr,
    eps_targets,
    accept_word,
    input_data,
    input_offsets,
    num_strings,
    out_flags,
    out_lens,
    start_state,
    NUM_STATES: tl.constexpr,
    ANY_ID: tl.constexpr,
    USES_ANY: tl.constexpr,
    LANES: tl.constexpr,
):
    i = tl.program_id(0) * LANES + tl.arange(0, LANES)
    valid = i < num_strings
    lo = tl.load(input_offsets + i, mask=valid, other=0)
    hi = tl.load(input_offsets + i + 1, mask=valid, other=0)
    cur = tl.zeros((LANES,), tl.int64) + (tl.full((), 1, tl.int64) << start_state)
    cur = scan_closure(cur, eps_row_ptr, eps_targets, NUM_STATES)
    found = (cur & accept_word) != 0
    pos = lo
    while tl.max(((pos < hi) & ~found).to(tl.int32)) > 0:
        active = (pos < hi) & ~found
        sym = tl.load(input_data + pos, mask=active, other=0)
        nxt = tl.zeros((LANES,), tl.int64)
        for s in range(NUM_STATES):
            on = active & (((cur >> s) & 1) != 0)
            k = tl.where(on, tl.load(sym_row_ptr + s), 0)
            end = tl.where(on, tl.load(sym_row_ptr + s + 1), 0)
            while tl.max((k < end).to(tl.int32)) > 0:
                more = k < end
                label = tl.load(sym_symbols + k, mask=more, other=-1)
                hit = label == sym
                if USES_ANY:
                    hit = hit | (label == ANY_ID)
                hit = hit & more
                target = tl.load(sym_targets + k, mask=hit, other=0).to(tl.int64)
                nxt |= tl.where(hit, 1 << target, 0)
                k += 1
        nxt = scan_closure(nxt, eps_row_ptr, eps_targets, NUM_STATES)
        cur = tl.where(active, nxt, cur)
        found = found | (active & ((cur & accept_word) != 0))
        pos = tl.where(active, pos + 1, pos)
    tl.store(out_flags + i, found.to(tl.int32), mask=valid)
    tl.store(out_lens + i, tl.where(found, pos - lo, 0), mask=valid)


@triton.jit
def worklist_closure(states, eps_row_ptr, eps_targets, LANES: tl.constexpr):
    """Epsilon closure by frontiers, as in ``worklist_register.cu``."""
    frontier = states
    while tl.max((frontier != 0).to(tl.int32)) > 0:
        some = frontier != 0
        new = tl.zeros((LANES,), tl.int64)
        bits = frontier
        while tl.max((bits != 0).to(tl.int32)) > 0:
            left = bits != 0
            s = tl.where(left, libdevice.ffs(bits) - 1, 0)
            bits = bits & (bits - 1)
            k = tl.load(eps_row_ptr + s, mask=left, other=0)
            end = tl.load(eps_row_ptr + s + 1, mask=left, other=0)
            while tl.max((k < end).to(tl.int32)) > 0:
                more = k < end
                target = tl.load(eps_targets + k, mask=more, other=0).to(tl.int64)
                new |= tl.where(more, 1 << target, 0)
                k += 1
        new = tl.where(some, new & ~states, 0)
        states |= new
        frontier = new
    return states


@triton.jit
def worklist_lanes_kernel(
    sym_row_ptr,
    sym_targets,
    sym_symbols,
    eps_row_ptr,
    eps_targets,
    accept_word,
    input_data,
    input_offsets,
    num_strings,
    out_flags,
    out_lens,
    start_state,
    ANY_ID: tl.constexpr,
    USES_ANY: tl.constexpr,
    LANES: tl.constexpr,
):
    i = tl.program_id(0) * LANES + tl.arange(0, LANES)
    valid = i < num_strings
    lo = tl.load(input_offsets + i, mask=valid, other=0)
    hi = tl.load(input_offsets + i + 1, mask=valid, other=0)
    cur = tl.zeros((LANES,), tl.int64) + (tl.full((), 1, tl.int64) << start_state)
    cur = worklist_closure(cur, eps_row_ptr, eps_targets, LANES)
    found = (cur & accept_word) != 0
    pos = lo
    while tl.max(((pos < hi) & ~found).to(tl.int32)) > 0:
        active = (pos < hi) & ~found
        sym = tl.load(input_data + pos, mask=active, other=0)
        nxt = tl.zeros((LANES,), tl.int64)
        bits = tl.where(active, cur, 0)
        while tl.max((bits != 0).to(tl.int32)) > 0:
            some = bits != 0
            s = tl.where(some, libdevice.ffs(bits) - 1, 0)
            bits = bits & (bits - 1)
            k = tl.load(sym_row_ptr + s, mask=some, other=0)
            end = tl.load(sym_row_ptr + s + 1, mask=some, other=0)
            while tl.max((k < end).to(tl.int32)) > 0:
                more = k < end
                label = tl.load(sym_symbols + k, mask=more, other=-1)
                hit = label == sym
                if USES_ANY:
                    hit = hit | (label == ANY_ID)
                hit = hit & more
                target = tl.load(sym_targets + k, mask=hit, other=0).to(tl.int64)
                nxt |= tl.where(hit, 1 << target, 0)
                k += 1
        nxt = worklist_closure(nxt, eps_row_ptr, eps_targets, LANES)
        cur = tl.where(active, nxt, cur)
        found = found | (active & ((cur & accept_word) != 0))
        pos = tl.where(active, pos + 1, pos)
    tl.store(out_flags + i, found.to(tl.int32), mask=valid)
    tl.store(out_lens + i, tl.where(found, pos - lo, 0), mask=valid)


@triton.jit
def lanes_dfa_kernel(
    trans,
    accept,
    input_data,
    input_offsets,
    num_strings,
    start_state,
    out_flags,
    out_lens,
    LANES: tl.constexpr,
):
    i = tl.program_id(0) * LANES + tl.arange(0, LANES)
    valid = i < num_strings
    lo = tl.load(input_offsets + i, mask=valid, other=0)
    hi = tl.load(input_offsets + i + 1, mask=valid, other=0)
    cur = tl.zeros((LANES,), tl.int32) + start_state
    found = tl.load(accept + cur) != 0
    pos = lo
    while tl.max(((pos < hi) & ~found).to(tl.int32)) > 0:
        active = (pos < hi) & ~found
        sym = tl.load(input_data + pos, mask=active, other=0)
        nxt = tl.load(trans + cur * 256 + sym, mask=active, other=0)
        cur = tl.where(active, nxt, cur)
        found = found | (active & (tl.load(accept + cur, mask=active, other=0) != 0))
        pos = tl.where(active, pos + 1, pos)
    tl.store(out_flags + i, found.to(tl.int32), mask=valid)
    tl.store(out_lens + i, tl.where(found, pos - lo, 0), mask=valid)


NFA_KERNELS: dict[str, tuple[Any, int]] = {
    "lanes": (lanes_nfa_kernel, LANES),
    "worklist_lanes": (worklist_lanes_kernel, LANES),
    "gluon_lanes": (gluon_lanes_kernel, LANES),
    "gluon_text": (gluon_text_kernel, 1),
}
"""Technique: the kernel, and how many texts one program takes."""


def nfa_constexprs(nfa: NFA, name: str) -> dict[str, Any]:
    """The compile-time arguments of a kernel of :data:`NFA_KERNELS`."""
    out: dict[str, Any] = {"ANY_ID": int(ANY_SYMBOL), "USES_ANY": bool(nfa.uses_any_symbol)}
    if NFA_KERNELS[name][1] == LANES:
        out["LANES"] = LANES
    if name != "worklist_lanes":
        out["NUM_STATES"] = int(nfa.num_states)
    return out


def accept_int64(nfa: NFA) -> int:
    """The accept set as the signed integer that an int64 parameter takes."""
    return int(np.uint64(accept_bitmask(nfa)).astype(np.int64))


def load_pass() -> Any | None:
    """The module of the per-lane exit pass, or None if it is not asked for."""
    if os.environ.get("GPUFSM_PERLANE") != "1":
        return None
    import perlane_retire

    return perlane_retire


def with_pass(retire: Any | None, launch: Any) -> float:
    """Time ``launch``, compiled with the pass if there is one."""
    if retire is None:
        return timed_launch(launch)
    retire.enable()  # before the first event: it reads a file
    try:
        return timed_launch(launch)
    finally:
        retire.disable()


class TritonLanesNFAExecutor:
    """At most 64 states, the active set in an int64, one warp per program."""

    def __init__(self, nfa: NFA, technique: str, name: str, retire: Any | None = None) -> None:
        if nfa.num_states > WORD_BITS:
            raise ValueError(
                f"triton/{technique} supports <={WORD_BITS} states (got {nfa.num_states})"
            )
        self.nfa = nfa
        self.technique = technique
        self._retire = retire
        self._kernel, self._texts = NFA_KERNELS[name]
        self._constexprs = nfa_constexprs(nfa, name)
        self._dev = torch.device("cuda")
        self._csr = DeviceCSR(nfa, self._dev)
        self._accept_word = accept_int64(nfa)

    def run(self, input_bytes: bytes) -> Result:
        return self.run_batch([input_bytes])[0]

    def run_batch(self, inputs: list[bytes]) -> list[Result]:
        if not inputs:
            return []
        n = len(inputs)
        data, offsets, transfer_ms = stage_batch(inputs, self._dev)
        flags = torch.zeros(n, dtype=torch.int32, device=self._dev)
        lens = torch.zeros(n, dtype=torch.int32, device=self._dev)
        kernel_ms = with_pass(
            self._retire,
            lambda: self._kernel[(triton.cdiv(n, self._texts),)](
                *self._csr.args,
                self._accept_word,
                data,
                offsets,
                n,
                flags,
                lens,
                int(self.nfa.start_state),
                **self._constexprs,
                num_warps=1,
            ),
        )
        return batch_results(flags.cpu().numpy(), lens.cpu().numpy(), kernel_ms, transfer_ms)


class TritonLanesDFAExecutor:
    """32 texts in a program, one per lane, on the dense table of the paper."""

    def __init__(self, dfa: DFA, technique: str, retire: Any | None = None) -> None:
        self.dfa = dfa
        self.technique = technique
        self._retire = retire
        self._dev = torch.device("cuda")
        self._trans = torch.as_tensor(dfa.trans, device=self._dev)
        self._accept = torch.as_tensor(dfa.accept.astype(np.int32), device=self._dev)

    def run(self, input_bytes: bytes) -> Result:
        return self.run_batch([input_bytes])[0]

    def run_batch(self, inputs: list[bytes]) -> list[Result]:
        if not inputs:
            return []
        n = len(inputs)
        data, offsets, transfer_ms = stage_batch(inputs, self._dev)
        flags = torch.zeros(n, dtype=torch.int32, device=self._dev)
        lens = torch.zeros(n, dtype=torch.int32, device=self._dev)
        kernel_ms = with_pass(
            self._retire,
            lambda: lanes_dfa_kernel[(triton.cdiv(n, LANES),)](
                self._trans,
                self._accept,
                data,
                offsets,
                n,
                int(self.dfa.start_state),
                flags,
                lens,
                LANES=LANES,
                num_warps=1,
            ),
        )
        return batch_results(flags.cpu().numpy(), lens.cpu().numpy(), kernel_ms, transfer_ms)


def _register(name: str, retire: Any | None) -> None:
    technique = name if retire is None else name + "_retire"

    @register(Kind.NFA, Backend.TRITON, technique)
    def make(automaton: Automaton, technique: str) -> TritonLanesNFAExecutor:
        assert isinstance(automaton, NFA)
        return TritonLanesNFAExecutor(automaton, technique, name, retire)


def _register_dfa(retire: Any | None) -> None:
    @register(Kind.DFA, Backend.TRITON, "lanes" if retire is None else "lanes_retire")
    def make(automaton: Automaton, technique: str) -> TritonLanesDFAExecutor:
        assert isinstance(automaton, DFA)
        return TritonLanesDFAExecutor(automaton, technique, retire)


def _register_one_warp(kind: Kind, technique: str, executor: Any) -> None:
    @register(kind, Backend.TRITON, technique)
    def make(automaton: Automaton, technique: str) -> Any:
        made = executor(automaton, technique)
        made.launch_options = {"num_warps": 1}
        return made


def register_all() -> None:
    """Publish the techniques. Called only when ``GPUFSM_AFTER_PAPER=1``."""
    _register_one_warp(Kind.NFA, "multistream_1warp", TritonMultistreamExecutor)
    _register_one_warp(Kind.NFA, "worklist_1warp", TritonWorklistExecutor)
    _register_one_warp(Kind.DFA, "gather_1warp", TritonDFAExecutor)
    retire = load_pass()
    for each in [None] if retire is None else [None, retire]:
        for name, (_, texts) in NFA_KERNELS.items():
            if each is None or texts == LANES:  # on scalars there is nothing to retire
                _register(name, each)
        _register_dfa(each)
