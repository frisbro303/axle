<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/axle-logo-dark.svg">
    <img alt="Axle" src="docs/logo/axle-logo.svg" height="80">
  </picture>
</h1>

**Fast Verified Numerics.** Numerical programs that are ordinary Lean definitions, are the
mathematics they compute, and run fast on OpenXLA, the compiler behind JAX.

**[Read the manual](https://frisbro303.github.io/axle/)**

```lean
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G => sum (G * G)

#eval jit defect X

theorem defect_formula (X : Value [4, 3]) :
    (defect X).toReal =
      ∑ i, ∑ j, ((X.toMatrixᵀ * X.toMatrix - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2 := by
  simp [defect, Index.sum_matrix, sq]
```

A program is written once, as in JAX, generic in how its arrays are represented. On exact values
(`Value`) it is the mathematics: a function of real tensors, about which you prove things with
Mathlib. `jit` runs the same definition on XLA. You need no theorem to run a program, and none to
connect it to what runs: the compiler to StableHLO is proven correct once, for all programs
(`compileFn_computes`), and Lean checks the proof.

**Status: under development.** The order of work:

| Step | | Status |
|---|---|---|
| 1 | Typed model of StableHLO, with an exact meaning over `ℝ` | done |
| 2 | Programs generic in `ArrayOps` (JAX-style API, loops, sharing): exact on `Value`, traced on `Tracer` | done |
| 3 | Compiler to StableHLO, proven correct | done |
| 4 | `jit` on XLA, in `f32` and `f64` | done |
| 5 | `grad`: reverse-mode differentiation, proven to compute Mathlib's derivative | next |
| 6 | `vmap`: batching | planned |

## How it works

1. **Writing.** A program is a Lean definition generic in `{A} [ArrayOps A]`, written as in JAX:
   entrywise arithmetic, `matmul`, `dot`, `sum`, `loop` (JAX's `fori_loop`), `a[i]` and `share`.
   At `A := Value` it is a function of exact real tensors, which `simp` turns into Mathlib's terms.
2. **Tracing.** At `A := Tracer` it builds a traced program (`Expr`) instead, whose meaning is the
   program at `Value`, by `rfl`.
3. **Compiling.** `Expr.compile` turns the traced program into a typed StableHLO program
   (`StableHLO.Prog`), which is well typed by construction and has its own exact meaning. The
   compiler is proven to preserve meaning.
4. **Running.** The StableHLO program prints as a module, which XLA compiles for your hardware
   through a PJRT plugin: by default XLA's CPU plugin, which the build fetches.

## What is trusted

Exactly `Axle/Trusted/` and XLA: that Axle's typed model of StableHLO and its meaning match
StableHLO, that the printed text is the program, that buffers cross to the device unchanged, and
that XLA computes each StableHLO operation as specified. The compiler and the typing of the StableHLO are not trusted: Lean checks them.
Floating point is not analysed: theorems are about the exact mathematics over `ℝ`, which XLA
computes in floating point. See [the manual](https://frisbro303.github.io/axle/How-Axle-works/Trust/).

The build checks the boundary: `lake build Tests.Trust` fails if anything outside the runtime
(`Axle/Trusted/Runtime/`) uses `sorry`, an `axiom`, `@[extern]` or another way out of Lean's logic, and `Tests.Meaning`
fails if the compiler's correctness theorem depends on more than Lean's standard axioms.

The build also checks the layers: `lake build Tests.Architecture` fails if a module imports a layer
it may not (for example `Trusted` importing the compiler), or if `StableHLO`, the foundation,
imports anything beyond Lean's core library. The allowed imports are the table `layers` in
`Tests/Architecture.lean`.

## Layout

From the foundation up:

| Directory | What it holds |
|---|---|
| `Axle/Trusted/StableHLO` | A typed model of StableHLO: shapes, tensor types, operations and programs (core Lean only; trusted) |
| `Axle/Tensor` | Positions and exact values, with bridges to `ℝ`, `Fin n → ℝ` and `Matrix` |
| `Axle/Trusted/Semantics` | The exact meaning of StableHLO programs (trusted) |
| `Axle/Trusted/Print` | Printing StableHLO as text (core Lean only; trusted) |
| `Axle/Trusted/Runtime` | Running StableHLO on XLA, with the PJRT C bridge (trusted) |
| `Axle/Trace` | `ArrayOps` and its two instances (`Value`, `Tracer`), the compiler and its proof, `jit` |

## Building and testing

```sh
lake build
lake build Tests
```

The first builds the library. The second also runs the golden tests of the printed StableHLO, runs
programs on XLA in `f32` and `f64` (`Tests.Run`), proves what they compute (`Tests.Meaning`), and
runs the trust, architecture and no-comments checks.

Running programs needs no setup. Like JAX, Axle does not copy XLA into its source: the first build
fetches, from one XLA commit pinned in `lakefile.lean` (`xlaCommit`, the one JAX 0.12.1 is built
from), the PJRT C API header that the C bridge is compiled against and XLA's CPU plugin for your
platform, and checks both against pinned SHA-256s. The plugin is built from that commit by this
repository's Plugins workflow and published as a release with a build-provenance attestation, for
macOS on Apple silicon and Linux on x86-64 and ARM64. This needs network access once, `curl`, `tar`, `sha256sum` or `shasum`, and a C
compiler. To run on other hardware, set `AXLE_PJRT_PLUGIN` to another PJRT plugin. To move to a
newer XLA, run the Plugins workflow for the new commit and change the pins in `lakefile.lean`
together.

## The manual

The manual is at <https://frisbro303.github.io/axle/>, rebuilt from `docs/` on every push to
`main`. To build it locally:

```sh
cd docs
lake exe axle-manual
```

It writes the site to `docs/_out/html-multi`.

## Contributing

Lean files have no plain comments, only docstrings. Run `git config core.hooksPath .githooks` once
to have a hook check this before each commit.

## Acknowledgements

Axle stands on the shoulders of [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's
library for scientific computing in Lean 4. SciLean showed that Lean can be a language for
numerical computing, not only for proofs: that numerical code can be written as ordinary Lean
definitions, and that Lean's own machinery, `simp` above all, can turn mathematical
specifications into programs that run. Axle's approach owes a great deal to that work and to the
community around it.

Axle runs on [OpenXLA](https://openxla.org) and, like [JAX](https://github.com/jax-ml/jax),
reaches hardware through PJRT.
