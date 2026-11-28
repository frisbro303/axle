<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/axle-logo-dark.svg">
    <img alt="Axle" src="docs/logo/axle-logo.svg" height="80">
  </picture>
</h1>

Write numerical algorithms as ordinary Mathlib definitions, prove things about them, and run them
fast on OpenXLA.

**[Read the manual](https://frisbro303.github.io/axle/)**

```lean
def defect (X : Matrix (Fin 4) (Fin 3) ℝ) : ℝ :=
  ∑ i, ∑ j, ((Xᵀ * X - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2

def defectXLA := axle% defect
#eval defectXLA.run X
```

The definition is both the mathematics and the program. You prove theorems about `defect` with
Mathlib, as usual, and they apply to what runs: when Axle compiles a definition, it also proves
that the StableHLO program it produces computes that definition, and Lean checks the proof. You
never write that proof, and you need no theorem at all to run a program.

**Status: under development.** The example above is the goal, not yet working. The order of work:

| Step | | Status |
|---|---|---|
| 1 | Operations with meanings in Mathlib's terms, programs with loops over arrays, StableHLO printer | done |
| 2 | Typed StableHLO syntax, `f32` and `f64` | done (running on XLA is `f32` only) |
| 3 | `axle%`: reading Mathlib definitions, with a generated, checked proof | next |
| 4 | Remove the old traced front end | done (early) |
| 5 | Loops in the reader (`Fin.foldl n (fun x k => step (ts k) x) x₀`) | planned |
| 6 | Tests on XLA in both element types, and the manual | planned |

## How it works

1. **Reading.** `axle% f` reads the definition of `f`, recognises the Mathlib operations in it
   (`+`, `-`, `•`, matrix products, `*ᵥ`, `ᵀ`, `⬝ᵥ`, `∑`, `Real.sqrt`, `Real.exp`, `let`,
   `Fin.foldl`), and builds an Axle program. Anything it does not recognise is an error naming the
   construct.
2. **Proving.** It states that the program computes `f` and proves it with `simp`, from one lemma
   per operation. Lean's kernel checks the proof, so the reader itself does not need to be trusted:
   if it built the wrong program, compilation fails.
3. **Running.** The program lowers to a typed StableHLO program, well typed by construction,
   which prints as a StableHLO module. XLA compiles it for your hardware through a PJRT plugin: by
   default XLA's CPU plugin, which the build fetches.

## What is trusted

Exactly `Axle/Trusted/`, the C bridge `c/`, and XLA: that each operation lowers to StableHLO
computing its meaning, that programs and loops lower and print faithfully, that buffers cross to
the device unchanged, and that XLA implements StableHLO. That the StableHLO is well typed is not
assumed: Lean checks it. Floating point is not analysed: theorems are about
the exact mathematics over `ℝ`, which XLA computes in floating point. See [the manual](https://frisbro303.github.io/axle/How-Axle-works/Trust/).

The build checks the boundary: `lake build Tests.Trust` fails if any file outside `Axle/Trusted/`
contains `sorry`, `axiom`, `@[extern]` or another way out of Lean's logic.

The build also checks the layers: `lake build Tests.Architecture` fails if a module imports a layer
it may not (for example `Term` importing `Trusted`, or `Trusted` importing the reader), or if
`StableHLO`, the foundation, imports anything beyond Lean's core library. The allowed imports are
the table `layers` in `Tests/Architecture.lean`.

## Layout

From the foundation up:

| Directory | What it holds |
|---|---|
| `Axle/StableHLO` | A typed model of StableHLO: shapes, tensor types, operations and programs (core Lean only) |
| `Axle/Tensor` | Positions and exact values, with bridges to `ℝ`, `Fin n → ℝ` and `Matrix` |
| `Axle/Op` | Axle's operations (`Op`) and their meanings, in Mathlib's terms |
| `Axle/Term` | Programs (`Term`), with loops over arrays, and their meaning |
| `Axle/Trusted` | Lowering programs to StableHLO, printing it, and running it on XLA (trusted) |
| `c/` | The PJRT C bridge (trusted) |

## Building and testing

```sh
lake build
lake build Tests
```

The first builds the library. The second also runs the golden tests of the printed StableHLO, runs
programs on XLA (`Tests.Run`), and runs the trust, architecture and no-comments checks.

Running programs needs no setup. Like JAX, Axle does not copy XLA into its source: the first build
fetches, from one XLA commit pinned in `lakefile.lean` (`xlaCommit`), the PJRT C API header that
the C bridge is compiled against and a prebuilt CPU plugin for your platform (from
[zml/pjrt-artifacts](https://github.com/zml/pjrt-artifacts), about 50 MB), and checks both against
pinned SHA-256s. This needs network access once, `curl`, `tar`, `sha256sum` or `shasum`, and a C
compiler. To run on other hardware, set `AXLE_PJRT_PLUGIN` to another PJRT plugin. To move to a
newer XLA, change the pins in `lakefile.lean` together.

## The manual

The manual is at <https://frisbro303.github.io/axle/>, rebuilt from `docs/` on every push to
`main`. To build it locally:

```sh
cd docs
lake exe axle-manual
```

It writes the site to `docs/_out/html-multi`.

## No comments

Lean files have no plain comments (`--`, `/- -/`). Docstrings and module docs are allowed.
`lake build Tests` fails on a plain comment, and a pre-commit hook rejects commits that contain
one. Enable the hook once per clone:

```sh
git config core.hooksPath .githooks
```

## Acknowledgements

Axle stands on the shoulders of [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's
library for scientific computing in Lean 4. SciLean showed that Lean can be a language for
numerical computing, not only for proofs: that numerical code can be written as ordinary Lean
definitions, and that Lean's own machinery, `simp` above all, can turn mathematical
specifications into programs that run. Axle's approach owes a great deal to that work and to the
community around it.

Axle runs on [OpenXLA](https://openxla.org) and, like [JAX](https://github.com/jax-ml/jax),
reaches hardware through PJRT. Its default CPU plugin is prebuilt by
[zml/pjrt-artifacts](https://github.com/zml/pjrt-artifacts).
