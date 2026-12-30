"""The kernels written after the paper, against the CPU oracle and without a GPU.

They are compiled to PTX for sm_89 and executed by ``ptx_warp.py``, one warp at a time, with
the lanes together and in random order. Needs ``torch`` and ``triton``, and skips without. With
``perlane_retire`` importable and ``PERLANE_RETIRE_LIB`` set, the same again with the pass.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")

from gpufsm import random_dfa, simulate, simulate_dfa  # noqa: E402
from gpufsm.bench.generators import (  # noqa: E402
    DENSE,
    SPARSE_WORKLIST,
    WITH_WILDCARDS,
    random_nfa,
)
from gpufsm.core import registry  # noqa: E402
from gpufsm.core.packing import pack_inputs  # noqa: E402

from . import ptx_warp  # noqa: E402

# On a machine without a GPU the Triton techniques must stay out of the registry, and importing
# their modules puts them in. Take what this import adds out again.
_before = dict(registry._REGISTRY), dict(registry._DEFAULTS)
from gpufsm.backends.triton import lanes  # noqa: E402

for _table, _old in zip((registry._REGISTRY, registry._DEFAULTS), _before, strict=True):
    _table.clear()
    _table.update(_old)

try:
    import perlane_retire
except ImportError:
    perlane_retire = None

I32 = "*i32"
NFA_SIGNATURE = {
    **dict.fromkeys(
        ["sym_row_ptr", "sym_targets", "sym_symbols", "eps_row_ptr", "eps_targets"], I32
    ),
    "accept_word": "i64",
    "input_data": I32,
    "input_offsets": I32,
    "num_strings": "i32",
    "out_flags": I32,
    "out_lens": I32,
    "start_state": "i32",
}
DFA_SIGNATURE = {
    "trans": I32,
    "accept": I32,
    "input_data": I32,
    "input_offsets": I32,
    "num_strings": "i32",
    "start_state": "i32",
    "out_flags": I32,
    "out_lens": I32,
}
RETIRE = [
    False,
    pytest.param(
        True, marks=pytest.mark.skipif(perlane_retire is None, reason="needs perlane_retire")
    ),
]


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))


def compile_ptx(fn, signature, constexprs, retire):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from triton.experimental.gluon._runtime import GluonASTSource

    make = GluonASTSource if fn.__name__.startswith("gluon") else ASTSource
    source = make(
        fn=fn,
        signature={**signature, **dict.fromkeys(constexprs, "constexpr")},
        constexprs=constexprs,
    )
    if retire:
        perlane_retire.enable()
    try:
        out = triton.compile(source, target=GPUTarget("cuda", 89, 32), options={"num_warps": 1})
    finally:
        if retire:
            perlane_retire.disable()
    return out.asm["ptx"]


def batch(count, longest, alphabet, seed):
    """Texts of every length from 0, so the lanes of a warp end at different times."""
    rng = random.Random(seed)
    return [
        bytes(rng.choice(alphabet) for _ in range(rng.randint(0, longest))) for _ in range(count)
    ]


def verdicts(ptx, args, inputs, texts, order):
    n = len(inputs)
    flags, lens = np.full(n, -7, np.int32), np.full(n, -7, np.int32)
    programs = (n + texts - 1) // texts
    ptx_warp.launch(ptx, args(flags, lens), programs, order)
    return list(zip(flags.astype(bool).tolist(), lens.tolist(), strict=True))


def check(ptx, args, inputs, texts, expected, retire):
    if retire:
        assert "redux.sync" not in ptx, "a loop still has one exit for the whole warp"
    for order in ("converged", "random"):
        assert verdicts(ptx, args, inputs, texts, order) == expected


@pytest.mark.parametrize("retire", RETIRE)
@pytest.mark.parametrize("shape", [DENSE, SPARSE_WORKLIST, WITH_WILDCARDS])
@pytest.mark.parametrize(
    ("technique", "states"),
    [
        ("lanes", 4),
        ("worklist_lanes", 12),
        ("worklist_lanes", 64),
        ("gluon_lanes", 4),
        ("gluon_text", 4),
    ],
)
def test_nfa(technique, states, shape, retire):
    kernel, texts = lanes.NFA_KERNELS[technique]
    if retire and texts == 1:
        pytest.skip("one text per warp: no lane can leave before the others")
    inputs = batch(40 if texts > 1 else 6, 12 if states > 5 else 8, b"abcde", states)
    data, offsets = pack_inputs(inputs)
    ptx = None
    for seed in range(2):
        nfa = random_nfa(states, seed, shape)
        constexprs = lanes.nfa_constexprs(nfa, technique)
        constexprs["USES_ANY"] = True  # one compilation for both automata
        ptx = ptx or compile_ptx(kernel, NFA_SIGNATURE, constexprs, retire)
        word = lanes.accept_int64(nfa)

        def args(flags, lens, nfa=nfa, word=word):
            csr = [nfa.sym_row_ptr, nfa.sym_targets, nfa.sym_symbols]
            csr += [nfa.eps_row_ptr, nfa.eps_targets]
            csr = [a if a.size else np.zeros(1, np.int32) for a in csr]
            return [*csr, word, data, offsets, len(inputs), flags, lens, nfa.start_state]

        check(ptx, args, inputs, texts, [simulate(nfa, x) for x in inputs], retire)


@pytest.mark.parametrize("retire", RETIRE)
def test_dfa(retire):
    inputs = batch(70, 60, range(256), 3)
    data, offsets = pack_inputs(inputs)
    ptx = compile_ptx(lanes.lanes_dfa_kernel, DFA_SIGNATURE, {"LANES": lanes.LANES}, retire)
    for accept_prob in (0.0, 0.05):
        dfa = random_dfa(50, accept_prob=accept_prob, seed=1)

        def args(flags, lens, dfa=dfa):
            accept = dfa.accept.astype(np.int32)
            return [dfa.trans, accept, data, offsets, len(inputs), dfa.start_state, flags, lens]

        check(ptx, args, inputs, lanes.LANES, [simulate_dfa(dfa, x) for x in inputs], retire)


def test_off_unless_asked_for():
    """The drivers of the paper measure every technique in the registry."""
    names = {t for k in registry.Kind for t in registry.list_techniques(registry.Backend.TRITON, k)}
    assert not {n for n in names if "lanes" in n or "1warp" in n}


def test_register_all(monkeypatch):
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))
    monkeypatch.delenv("GPUFSM_PERLANE", raising=False)
    lanes.register_all()
    names = set(registry.list_techniques(registry.Backend.TRITON))
    assert names >= {*lanes.NFA_KERNELS, "multistream_1warp", "worklist_1warp"}
    dfa = registry.list_techniques(registry.Backend.TRITON, registry.Kind.DFA)
    assert {"lanes", "gather_1warp"} <= set(dfa)
