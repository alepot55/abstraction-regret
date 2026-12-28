"""What Gluon can and cannot express of the NFA inner loop, without a GPU.

The loop over the transitions of one state is ``for k in range(row_ptr[s], row_ptr[s + 1])``,
and its bounds are values read from memory. This script compiles three kernels to PTX with
the Triton wheel. It launches nothing, so it needs neither a GPU nor PyTorch:

    pip install triton
    python scripts/gluon_probe.py

    scalar-loop   the loop above, on scalars, one text per program       must compile
    tile-store    the same loop, with a tile stored through a scalar
                  pointer after it                                       must be refused
    lane-loop     each lane of a tile reads its own bounds               must be refused

``tile-store`` is the kernel of the first version of this script. It is refused for its last
line, the store, and that version read the refusal as proof that the loop itself cannot be
written. ``scalar-loop`` shows that it can: ``gl.load`` of a scalar pointer returns a scalar.
``lane-loop`` is what is missing: a tile cannot give each of its lanes its own loop.

Exit codes:

    0   the three kernels behave as listed above
    1   at least one does not: this version of Triton differs, update docs/DSL_EXPRESSIVENESS.md
    3   skipped, Gluon is not installed
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

EXIT_AS_LISTED = 0
EXIT_DIFFERENT = 1
EXIT_SKIPPED = 3

# Whether each kernel must compile.
EXPECTED = {"scalar-loop": True, "tile-store": False, "lane-loop": False}

# An RTX 40 card: sm_89, 32 lanes in a warp.
SM_ARCH, WARP_SIZE = 89, 32


def compile_one(name: str) -> None:
    """Compile one kernel to PTX. Raises, or aborts the process, when Gluon refuses it."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon._runtime import GluonASTSource

    @gluon.jit
    def scalar_loop(rowptr, tgt, out, NS: gl.constexpr):
        acc = gl.load(out)
        for s in range(NS):
            lo = gl.load(rowptr + s)
            hi = gl.load(rowptr + s + 1)
            for k in range(lo, hi):
                acc += gl.load(tgt + k)
        gl.store(out, acc)

    @gluon.jit
    def tile_store(rowptr, tgt, out, NS: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
        acc = gl.zeros([1], gl.int64, layout=layout)
        for s in range(NS):
            lo = gl.load(rowptr + s)
            hi = gl.load(rowptr + s + 1)
            for k in range(lo, hi):
                acc += gl.load(tgt + k)
        gl.store(out, acc)  # a tile through a scalar pointer

    @gluon.jit
    def lane_loop(rowptr, tgt, out, NS: gl.constexpr):
        layout: gl.constexpr = gl.BlockedLayout([1], [32], [1], [0])
        s = gl.arange(0, 32, layout=layout)
        lo = gl.load(rowptr + s)
        hi = gl.load(rowptr + s + 1)
        acc = gl.zeros([32], gl.int64, layout=layout)
        for k in range(lo, hi):  # 32 lower bounds, 32 upper bounds
            acc += gl.load(tgt + k)
        gl.store(out + s, acc)

    kernels = {"scalar-loop": scalar_loop, "tile-store": tile_store, "lane-loop": lane_loop}
    source = GluonASTSource(
        fn=kernels[name],
        signature={"rowptr": "*i32", "tgt": "*i64", "out": "*i64", "NS": "constexpr"},
        constexprs={"NS": 4},
    )
    target = GPUTarget("cuda", SM_ARCH, WARP_SIZE)
    triton.compile(source, target=target, options={"num_warps": 1})


def reason(stderr: str) -> str:
    """The last line that says something: a Python error, or a failed assertion."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return lines[-1] if lines else "no message"


def main() -> int:
    try:
        import triton
        from triton.experimental import gluon  # noqa: F401
    except ImportError as e:
        print(f"SKIP: Gluon is not installed ({e})")
        return EXIT_SKIPPED

    print(f"Triton {triton.__version__}")
    as_listed = True
    with tempfile.TemporaryDirectory(prefix="gluon-probe-") as cache:
        env = {**os.environ, "TRITON_CACHE_DIR": cache}
        for name, must_compile in EXPECTED.items():
            # One process each: Triton 3.5.1 refuses lane-loop by aborting, not by raising.
            run = subprocess.run(
                [sys.executable, os.path.abspath(__file__), name],
                env=env,
                capture_output=True,
                text=True,
            )
            compiled = run.returncode == 0
            as_listed &= compiled == must_compile
            mark = "as listed" if compiled == must_compile else "DIFFERENT"
            print(f"{name:12} {'compiled' if compiled else 'refused':9} {mark}")
            if not compiled:
                print(f"             {reason(run.stderr)}")
    return EXIT_AS_LISTED if as_listed else EXIT_DIFFERENT


if __name__ == "__main__":
    if len(sys.argv) > 1:
        compile_one(sys.argv[1])
    else:
        sys.exit(main())
