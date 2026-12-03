# Axle for coding agents

Axle compiles ordinary Mathlib functions for OpenXLA and proves that what runs computes them. A
user marks a function `@[jit]`. Axle builds a program from it, with a proof that Lean's kernel
checks, compiles the program to StableHLO by a proven compiler, and runs it on XLA. What XLA computes
rests on one assumption, the hypothesis `XlaComputes` (`Axle/Trusted/Xla.lean`), which the theorems
about what runs state. Axle declares no axioms. The documentation is at
<https://frisbro303.github.io/axle/>, and all of it follows below.

This file is generated. `docs/agents.md` holds this guide, and `docs/build.sh` (or
`lake env lean docs/generate.lean`) appends the documentation's pages, `docs/src/*.md`, and the
reference. Edit those, not this file. CI fails if this file is out of date.

## Rules

- Do not add any agent attribution to commits. This is not a place for advertisement.
- Documentation belongs in docstrings and in the pages `docs/src/*.md`. Do not create or edit other
  Markdown files unless asked to, and never `AGENTS.md`, which is generated.
- Lean and C files have no plain comments (`--`, `/- -/`, `//`, `/* */`), only docstrings.
- When a check fails, fix the code, not the check. Never weaken a statement pinned in
  `Tests/Statements.lean`, update a golden text in `Tests/Ops.lean` to match new output, or add an
  exception to a check unless asked to, and then declare it.
- Declare changes in the commit message, with `Trusted: <what, and why it still matches StableHLO>` for
  `Axle/Trusted/` and golden texts, `Checks: <what, and why>` for checks, workflows, hooks,
  `docs/generate.lean`, the toolchain, `CONTRIBUTING.md` and these rules (`docs/agents.md`). CI rejects commits without.
- No `sorry`, `native_decide` or `axiom`, no `opaque` but `exec` in `Axle/Trusted/Xla.lean`, and no `unsafe`, `opaque`,
  `@[extern]` or `@[implemented_by]` outside `Axle/Trusted/Runtime/`.
- Tests have no side effects. Only `lakefile.lean` and `docs/generate.lean` write files, and the
  generator writes only `docs/`, `AGENTS.md`, `CONTRIBUTING.md` and `README.md`.

## Using Axle

```lean
import Axle
open Axle
open scoped Matrix

@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ := ‖X * w - y‖₂²
```

- The types are `ℝ`, `ℝ^[n]` (`Fin n → ℝ`), `ℝ^[m, n]` (`Matrix (Fin m) (Fin n) ℝ`), `ℝ^[a, b, c]`
  (`Fin a → Matrix …`). Sizes are numbers.
- The constructs are arithmetic, `A * B`, `A * x`, `Aᵀ`, `1`, `c • x`, `⟪x, y⟫`, `‖x‖₂²`, `Real.exp`,
  `Real.sqrt`, `|x|`, `x ^ 2`, numerals, `⊞ i j => e`, entries `x i`, `A[i, j]`, `T[i, j, k]` in
  any order, batched products and transposes such as `⊞ b => A b * B b`, batches of whole programs with
  `let`, loops or `∇` such as `⊞ b => ∇ (fun w => …) w` (compiled once and batched by `Expr.vmap`), `∑ i, e`, `let`, `f^[n] x`, `Fin.foldl`, `∇ f x`, and the user's own definitions.
  Unsupported terms fail at the declaration, naming the term. `docs/src/functions.md` has the table.
- Inside `∇ f x`, every `|x|` and `Real.sqrt x` needs `x ≠ 0`, and every `x / y` needs `y ≠ 0`, at
  every input, so that each operation is differentiable (`DiffAt`). `@[jit]` states these goals in
  the user's terms and tries `positivity`. Others are proven by `differentiable_by tac` after the
  definition, or the declaration fails showing them.
- `jvp f x v` is Mathlib's `fderiv ℝ f x v` for tensors of any shape, compiled by forward mode (`tangent`,
  `tangent_spec`), with the same conditions as `∇`.
- A `∇` or `jvp` may be inside another, to any depth, for derivatives of any order such as
  `jvp (fun x => ∇ f x) x v`. The inner ones' operations must be smooth
  (`SmoothAt`), which asks `0 < x` for `Real.sqrt x`, and `smoothAt_back` and `smoothAt_tangent` prove
  their derivatives are then smooth too.
- A function may return a tuple of tensors, `A × B × …`, compiled to one program with several results
  (`Body`, with the `let`s in front of the tuple shared by all of them).
- `@[jit] def f` also declares `f.run` (on XLA, `Tensor`s in, `IO Tensor` out, or a tuple of tensors), `f.stablehlo`,
  `f.program`, `f.run_computes` (the program is `f`, standard axioms only), `f.run_spec` (what
  `f.run` returns is `f`, given `XlaComputes`), `f.compiles` (`f.run` does not fail before
  reaching XLA),
  `f.modules` (its StableHLO, printed once) and `f.run_eq` (`f.run` is `Program.run f.program`).
- `Tensor s ft` has `Tensor.ofList`, `fill`, `ofFn`, `toList` and `get`, and is `f32` by default.
- Functions over `ℝ` do not run in Lean. `f.run` only works in the built library or tests, not in
  a scratch file.

## Layout

| Path | What |
|---|---|
| `Axle/Trusted/StableHLO` | typed model of StableHLO (trusted, core Lean only) |
| `Axle/Tensor` | exact values of tensors, and their views as Mathlib's types |
| `Axle/Trusted/Semantics` | what StableHLO programs mean (trusted) |
| `Axle/Trusted/Print` | programs as StableHLO text (trusted, core Lean only) |
| `Axle/Trusted/Xla.lean` | what Axle assumes: `exec`, what XLA computes, and the hypothesis `XlaComputes` |
| `Axle/Trusted/Runtime` | running on XLA through PJRT, and the C bridge (trusted) |
| `Axle/Program` | programs (`Expr`, `Body`, `FOp`, `Program`), the compiler and `Expr.compile_spec` (`Compile.lean`, `CompileCorrect.lean`), every intermediate value shared (`Anf.lean`), simplifying (`Simp.lean`), the backward pass and `back_gradient` (`Backward.lean`, `BackwardCorrect.lean`), the tangent and `tangent_spec` (`Forward.lean`), derivatives of derivatives (`Smooth.lean`), `∇` and `jvp` compiled with `gradExpr_eval` and `jvpExpr_eval` (`Derivative.lean`), `Program.run` and `Program.xla_eq` |
| `Axle/Reify` | notation, the reifier (one rule per construct, in `Structural.lean` for whole tensors and `Indexed.lean` under index variables, with lemmas in `Rules.lean`, dispatched by `Reify.lean`), `∇` and its conditions (`Differentiable.lean`), `@[jit]` (`Command.lean`) |
| `Tests` | golden texts (`Ops`), runs on XLA (`Run`, `Jit`), and the checks |
| `docs` | the pages (`src/*.md`) of the mdBook site, its diagrams in Typst, `agents.md`, `build.sh`, and `generate.lean`, which writes the reference, the assumption and `AGENTS.md` |
| `Bench` | benchmarks, and `render.py` for the README's table and the performance page |

`Tests/Architecture.lean` holds the layers and what each may import. A new directory goes there.

## Building and testing

- `lake build` builds the library. `lake build Tests` runs every test and check.
- Build only what a change affects, such as `lake build Tests.Trust Tests.Ops`. A change to
  `Axle/Trusted/` rebuilds almost everything, about ten minutes. Run the full suite once before
  committing.
- `lake env lean file.lean` checks a scratch file but does not rebuild its imports. Build them first.
- Generate many outputs in one Lean run, not one process each, since each run loads Mathlib.
- `docs/build.sh` builds the site into `site/` with mdBook, rendering the diagrams with Typst, after
  `lake env lean docs/generate.lean`, which writes `docs/src/reference.md`, `docs/src/assumption.md` and
  this file. What the reference lists is in `Tests/Reference.lean`, which the build checks is
  complete. Build it first (`lake build Tests.Reference`). A helper in a module users work with is
  `private`.
- `lake env leanchecker <Module>` replays a module through the kernel, as CI does.

## Invariants

The build and CI check soundness (only the standard axioms, no other opaque constant than `exec`, no
escape hatches, nothing that skips checking, kernel replay), the guarantee (pinned statements), the trusted base (each file
states what is trusted, every operation is printed by a golden test), declared changes, layering,
docstrings on every definition, no side effects in tests, and the documentation (complete
reference, compiling examples). `docs/src/invariants.md` lists each with what checks it.

## Common changes

- A new construct for `@[jit]` needs a rule in `Axle/Reify/Structural.lean` or `Indexed.lean`, taking the
  recursive calls `Rec` and called from `Reify.lean`, its lemma in `Rules.lean`, a test
  in `Tests/Jit.lean`, a row in `docs/src/functions.md`.
- A new operation needs `FOp` and `FOp.meaning`, `FOp.emit` and its proof, the backward pass with its
  derivative and where Mathlib's `DifferentiableAt` holds (`UnaryFn.differentiableAt_iff`), and if the
  model lacks the StableHLO operation, `StableHLO.Op`, its primitive, its text, a golden
  test, a checked run in
  `Tests/Run.lean`, and its clause and cases in `Tests/Differential.lean`. `CONTRIBUTING.md` has the
  steps.
