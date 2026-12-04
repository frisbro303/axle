# Axle for coding agents

Axle compiles ordinary Mathlib functions for OpenXLA, and Lean's kernel checks that what runs is the
function. A user marks a function `@[axle]`. Axle writes it with StableHLO's operations, each a
Mathlib definition (`Axle/Trusted/Primitives.lean`), as `f.hlo`, with a proof `f.hlo_eq : f.hlo = f`
that the kernel checks, prints `f.hlo` as StableHLO (`Axle/Trusted/Lower.lean`), and runs it on XLA.
What XLA computes rests on one assumption: each primitive runs as the StableHLO operation it names.
Axle declares no axioms. The documentation is at <https://frisbro303.github.io/axle/>, and all of it
follows below.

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
- No `sorry`, `native_decide` or `axiom`, and no `unsafe`, `opaque`, `@[extern]` or
  `@[implemented_by]` outside `Axle/Trusted/Runtime/`.
- Tests have no side effects. Only `lakefile.lean` and `docs/generate.lean` write files, and the
  generator writes only `docs/`, `AGENTS.md`, `CONTRIBUTING.md` and `README.md`.

## Using Axle

```lean
import Axle
open Axle
open scoped Matrix

@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ := ‖X * w - y‖₂²
```

- The types are `ℝ`, `ℝ^[n]` (`Fin n → ℝ`), `ℝ^[m, n]` (`Matrix (Fin m) (Fin n) ℝ`), `ℝ^[a, b, c]`
  (`Fin a → Matrix …`). Sizes are numbers.
- The constructs are arithmetic, `A * B`, `A * x`, `Aᵀ`, `1`, `c • x`, `⟪x, y⟫`, `‖x‖₂²`, `Real.exp`,
  `Real.sqrt`, `|x|`, `x ^ n` for a number `n ≥ 2`, numerals, `⊞ i j => e`, entries `x i`, `A[i, j]`, `T[i, j, k]` at
  the indices of an enclosing `⊞` or `∑`, in any order, batched products and transposes such as
  `⊞ b => A b * B b`, `∑ i, e`, `let`, `∇ f x`, and the user's own definitions. Unsupported terms
  fail at the declaration, naming the term. `docs/src/functions.md` has the table.
- `∇ f x` is `riesz (fderiv ℝ f x)` for the dot product of tensors (`Dot`, `dot_nabla`).
  `Axle/Compile/Derive.lean` replaces it, before reading, with the backward step of `f` from the
  cotangent `1`, built from one rule per operation (`rev_add`, `rev_mul`, …, in
  `Axle/Compile/Gradient.lean`), each a theorem from Mathlib's derivatives. The proof joins
  `f.hlo_eq`.
- A `∇` may be inside another, to any depth, such as `∇ (fun x => ⟪∇ f x, v⟫) x`. The inner one is
  replaced first, and the outer one differentiates the result like any function.
- Inside `∇ f x`, every `|x|` and `Real.sqrt x` needs `x ≠ 0`, and every `x / y` needs `y ≠ 0`,
  which `positivity` must prove, or the declaration fails showing the goal.
- `@[axle] def f` also declares `f.hlo` (`f` as primitives), `f.hlo_eq` (`f.hlo = f`, standard
  axioms only), `f.stablehlo ft` (the module, printed once per float type) and `f.run` (on XLA,
  `Tensor`s in, `IO Tensor` out).
- `Tensor s ft` has `Tensor.ofList`, `fill`, `ofFn`, `toList` and `get`, and is `f32` by default.
- Functions over `ℝ` do not run in Lean. `f.run` only works in the built library or tests, not in
  a scratch file.

## Layout

| Path | What |
|---|---|
| `Axle/Trusted/Primitives.lean` | StableHLO's operations as Mathlib definitions, on `View s` (trusted) |
| `Axle/Trusted/Lower.lean` | printing a term of primitives as StableHLO, which is the assumption (trusted) |
| `Axle/Trusted/Runtime` | running on XLA through PJRT, and the C bridge (trusted) |
| `Axle/Tensor.lean` | making and reading tensors |
| `Axle/Compile` | notation (`Notation.lean`), the gradient, its dot products and rules (`Gradient.lean`), applying them (`Derive.lean`), reading a function as primitives (`Read.lean`, with helpers in `Basic.lean`), `@[axle]` (`Command.lean`) |
| `Tests` | runs on XLA (`Run`), golden texts (`Ops`), pinned statements (`Statements`), errors (`Compile`), and the checks |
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

The build and CI check soundness (only the standard axioms, no opaque constants, no escape hatches,
nothing that skips checking, kernel replay), the guarantee (pinned statements), the trusted base
(each file states what is trusted, every primitive is run on XLA and printed by a golden test), declared changes, layering,
docstrings on every definition, no side effects in tests, and the documentation (complete
reference, compiling examples). `docs/src/invariants.md` lists each with what checks it.

## Common changes

- A new construct for `@[axle]` needs a case in `readT` (`Axle/Compile/Read.lean`) that reads it as
  primitives equal to it by definition, a rule for `∇` (`Gradient.lean`) and its case in `rev`
  (`Derive.lean`), a test in `Tests/Run.lean`, and a row in `docs/src/functions.md`.
- A new primitive needs its definition in `Axle/Trusted/Primitives.lean`, with a docstring naming
  its StableHLO operation, its case in `lower` (`Axle/Trusted/Lower.lean`), a function in
  `Tests/Run.lean` that runs it, its golden text in `Tests/Ops.lean`, and a commit with a `Trusted:`
  line. `CONTRIBUTING.md` has the steps.
