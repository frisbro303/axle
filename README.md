<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/axle-logo-dark.svg">
    <img alt="Axle" src="docs/logo/axle-logo.svg" height="80">
  </picture>
</h1>

**Fast Verified Numerics.** Numerical functions that are ordinary Mathlib definitions, compiled
for OpenXLA, the compiler behind JAX, with a proof that what runs is what you wrote.

**[Documentation](https://frisbro303.github.io/axle/)** · **[The Axle book](https://frisbro303.github.io/axle/book/)**

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

#eval descend.run X w y

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`ℝ^[3, 2]` is Mathlib's `Matrix (Fin 3) (Fin 2) ℝ`, and `loss` is a Mathlib function, so theorems
about it are Mathlib theorems. `@[jit]` also compiles it for XLA, as `loss.run`, and declares
`loss.run_computes`, the statement that the compiled program computes `loss`, which Lean's kernel
checks. The compiler from programs to StableHLO is proven correct once, for all programs.
`∇` is reverse-mode differentiation, proven to compute Mathlib's gradient. You need no theorem to
run anything.

**Status: under development.**

| Step | | Status |
|---|---|---|
| 1 | Typed model of StableHLO, with an exact meaning over `ℝ` | done |
| 2 | Compiler to StableHLO, proven correct, and running on XLA in `f32` and `f64` | done |
| 3 | `@[jit]`: Mathlib functions of numbers, vectors and matrices, with a kernel-checked proof per function | done |
| 4 | `∇`: reverse-mode differentiation, proven to compute Mathlib's gradient | done |
| 5 | Loops (`f^[n] x`, `Fin.foldl`) | done |
| 6 | Tensors of rank three and above | next |
| 7 | `vmap`: batching | planned |

## Performance

<!-- performance: written by Bench/render.py -->
Median time per call, in milliseconds, in `f32` on the CPU, with arrays starting and ending in host
memory: on AMD EPYC 9V74 80-Core Processor, at commit `a824024726ef` (2026-11-29), with NumPy 2.5.5 and JAX
0.12.1. [The documentation](https://frisbro303.github.io/axle/performance/) has the
latest numbers and the time of the first call, which includes compiling.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
| 512 × 512 matrix product | 1.28 | 3.03 | 1.28 |
| 2048 × 2048 matrix times a vector | 0.114 | 1.31 | 0.173 |
| `defect` of a 1024 × 256 matrix | 0.64 | 0.968 | 1.59 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.4 | 0.354 | 0.404 |
| 1000 steps of explicit Euler, 64 × 64 | 2.53 | 0.118 | 0.207 |
<!-- end of performance -->

## What is trusted

Exactly `Axle/Trusted/` and XLA: that Axle's typed model of StableHLO and its meaning match
StableHLO, that the printed text is the program, that buffers cross to the device unchanged, and
that XLA computes each StableHLO operation as specified. The front end, the compiler and the typing
of the StableHLO are not trusted: Lean checks them. Floating point is not analysed: theorems are
about the exact mathematics over `ℝ`, which XLA computes in floating point. See
[Trust](https://frisbro303.github.io/axle/concepts/trust/).

## Building and testing

```sh
lake build
lake build Tests
```

The first builds the library. The second runs the tests: golden tests of the printed StableHLO,
functions on XLA in `f32` and `f64`, proofs of what they compute, and the trust, architecture and
no-comments checks. It also regenerates `docs/reference.typ`.

Running functions needs no setup. Like JAX, Axle does not copy XLA into its source: the first build
fetches, from one XLA commit pinned in `lakefile.lean` (`xlaCommit`, the one JAX 0.12.1 is built
from), the PJRT C API header the C bridge is compiled against and XLA's CPU plugin for your
platform, and checks both against pinned SHA-256s. The plugin is built from that commit by this
repository's Plugins workflow and published as a release with a build-provenance attestation, for
macOS on Apple silicon and Linux on x86-64 and ARM64. To run on other hardware, set
`AXLE_PJRT_PLUGIN` to another PJRT plugin.

## Documentation

The documentation, at <https://frisbro303.github.io/axle/>, is written in
[Typst](https://typst.app), in `docs/`, and built with [tdg](https://github.com/frisbro303/tdg) by
Typst 0.15 alone. The book, which teaches Axle by example, is a
[Verso](https://github.com/leanprover/verso) book in `book/`. Both are rebuilt on every push to
`main`. To build them locally, with tdg installed as a local Typst package (see its README):

```sh
python3 scripts/check_docs.py      # compile the documentation's Lean examples
typst compile --features html,bundle --format bundle docs/site.typ site
python3 scripts/llms.py            # llms.txt and llms-full.txt
cd book && lake exe axle-book      # the book, in book/_out/html-multi
```

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgements

Axle stands on the shoulders of [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's
library for scientific computing in Lean 4. SciLean showed that Lean can be a language for
numerical computing, not only for proofs: that numerical code can be written as ordinary Lean
definitions, and that Lean's own machinery, `simp` above all, can turn mathematical
specifications into programs that run. Axle's approach owes a great deal to that work and to the
community around it.

Axle runs on [OpenXLA](https://openxla.org) and, like [JAX](https://github.com/jax-ml/jax),
reaches hardware through PJRT.
