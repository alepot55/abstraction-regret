"""The full scan of ``bitpacked.cu`` in Gluon, on one warp: kernels written after the paper.

**The Gluon number of the paper does not come from this file.** The kernel behind its 2.7 is
not in the repository (``docs/THREATS.md``, 13), and nothing here claims to be it.

- ``gluon_text``: one text per program, on scalars, so the 32 lanes repeat the same work
- ``gluon_lanes``: 32 texts per program, one per lane, as ``lanes`` in ``lanes.py``

At most 64 states. ``docs/AFTER_THE_PAPER.md`` says what the two are for.
"""

from __future__ import annotations

from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def text_closure(states, eps_row_ptr, eps_targets, NUM_STATES: gl.constexpr):
    one = gl.full((), 1, gl.int64)
    for _ in range(NUM_STATES):
        for s in range(NUM_STATES):
            if ((states >> s) & 1) != 0:
                for k in range(gl.load(eps_row_ptr + s), gl.load(eps_row_ptr + s + 1)):
                    states |= one << gl.load(eps_targets + k)
    return states


@gluon.jit
def gluon_text_kernel(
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
    NUM_STATES: gl.constexpr,
    ANY_ID: gl.constexpr,
    USES_ANY: gl.constexpr,
):
    pid = gl.program_id(0)
    lo = gl.load(input_offsets + pid)
    hi = gl.load(input_offsets + pid + 1)
    one = gl.full((), 1, gl.int64)
    cur = text_closure(one << start_state, eps_row_ptr, eps_targets, NUM_STATES)
    found = (cur & accept_word) != 0
    pos = lo
    while (pos < hi) & (found == 0):
        sym = gl.load(input_data + pos)
        nxt = gl.full((), 0, gl.int64)
        for s in range(NUM_STATES):
            if ((cur >> s) & 1) != 0:
                for k in range(gl.load(sym_row_ptr + s), gl.load(sym_row_ptr + s + 1)):
                    label = gl.load(sym_symbols + k)
                    hit = label == sym
                    if USES_ANY:
                        hit = hit | (label == ANY_ID)
                    if hit:
                        nxt |= one << gl.load(sym_targets + k)
        cur = text_closure(nxt, eps_row_ptr, eps_targets, NUM_STATES)
        found = (cur & accept_word) != 0
        pos += 1
    gl.store(out_flags + pid, found.to(gl.int32))
    gl.store(out_lens + pid, gl.where(found, pos - lo, 0))


@gluon.jit
def lanes_closure(states, eps_row_ptr, eps_targets, NUM_STATES: gl.constexpr):
    for _ in range(NUM_STATES):
        for s in range(NUM_STATES):
            on = ((states >> s) & 1) != 0
            k = gl.where(on, gl.load(eps_row_ptr + s), 0)
            end = gl.where(on, gl.load(eps_row_ptr + s + 1), 0)
            while gl.max((k < end).to(gl.int32), axis=0) > 0:
                more = k < end
                target = gl.load(eps_targets + k, mask=more, other=0).to(gl.int64)
                states |= gl.where(more, 1 << target, 0)
                k += 1
    return states


@gluon.jit
def gluon_lanes_kernel(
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
    NUM_STATES: gl.constexpr,
    ANY_ID: gl.constexpr,
    USES_ANY: gl.constexpr,
    LANES: gl.constexpr,
):
    layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
    i = gl.program_id(0) * LANES + gl.arange(0, LANES, layout=layout)
    valid = i < num_strings
    lo = gl.load(input_offsets + i, mask=valid, other=0)
    hi = gl.load(input_offsets + i + 1, mask=valid, other=0)
    cur = gl.full([LANES], 1, gl.int64, layout=layout) << start_state
    cur = lanes_closure(cur, eps_row_ptr, eps_targets, NUM_STATES)
    found = (cur & accept_word) != 0
    pos = lo
    while gl.max(((pos < hi) & ~found).to(gl.int32), axis=0) > 0:
        active = (pos < hi) & ~found
        sym = gl.load(input_data + pos, mask=active, other=0)
        nxt = gl.zeros([LANES], gl.int64, layout=layout)
        for s in range(NUM_STATES):
            on = active & (((cur >> s) & 1) != 0)
            k = gl.where(on, gl.load(sym_row_ptr + s), 0)
            end = gl.where(on, gl.load(sym_row_ptr + s + 1), 0)
            while gl.max((k < end).to(gl.int32), axis=0) > 0:
                more = k < end
                label = gl.load(sym_symbols + k, mask=more, other=-1)
                hit = label == sym
                if USES_ANY:
                    hit = hit | (label == ANY_ID)
                hit = hit & more
                target = gl.load(sym_targets + k, mask=hit, other=0).to(gl.int64)
                nxt |= gl.where(hit, 1 << target, 0)
                k += 1
        nxt = lanes_closure(nxt, eps_row_ptr, eps_targets, NUM_STATES)
        cur = gl.where(active, nxt, cur)
        found = found | (active & ((cur & accept_word) != 0))
        pos = gl.where(active, pos + 1, pos)
    gl.store(out_flags + i, found.to(gl.int32), mask=valid)
    gl.store(out_lens + i, gl.where(found, pos - lo, 0), mask=valid)
