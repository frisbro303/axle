# Axle for coding agents

Axle compiles ordinary Mathlib functions for OpenXLA and proves that what runs computes them. A
user marks a function `@[jit]`. Axle builds a program from it, with a proof that Lean's kernel
checks, compiles the program to StableHLO by a proven compiler, and runs it on XLA. What XLA computes
rests on Axle's axioms (`Axle/Trusted/Axioms.lean`). The documentation is at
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
- No `sorry`, `native_decide`, `axiom` outside `Axle/Trusted/Axioms.lean`, and no `unsafe`, `opaque`,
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
  `f.run` returns is `f`, from Axle's axioms), `f.compiles` (`f.run` does not fail before
  reaching XLA), `f.certified` (what the kernel evaluates the program once for, both of these),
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
| `Axle/Trusted/Axioms.lean` | Axle's axioms: each operation, programs, XLA |
| `Axle/Trusted/Runtime` | running on XLA through PJRT, and the C bridge (trusted) |
| `Axle/Program` | programs (`Expr`, `Body`, `FOp`, `Program`), the compiler and `Expr.compile_spec` (`Compile.lean`, `CompileCorrect.lean`), every intermediate value shared (`Anf.lean`), simplifying (`Simp.lean`), the backward pass and `back_gradient` (`Backward.lean`, `BackwardCorrect.lean`), the tangent and `tangent_spec` (`Forward.lean`), derivatives of derivatives (`Smooth.lean`), `∇` and `jvp` compiled with `gradExpr_eval` and `jvpExpr_eval` (`Derivative.lean`), `Program.run` and `Program.xla_eq` |
| `Axle/Reify` | notation, the reifier (one rule per construct, in `Structural.lean` for whole tensors and `Indexed.lean` under index variables, with lemmas in `Rules.lean`, dispatched by `Reify.lean`), `∇` and its conditions (`Differentiable.lean`), `@[jit]` (`Command.lean`) |
| `Tests` | golden texts (`Ops`), runs on XLA (`Run`, `Jit`), and the checks |
| `docs` | the pages (`src/*.md`) of the mdBook site, its diagrams in Typst, `agents.md`, `build.sh`, and `generate.lean`, which writes the reference, the axioms and `AGENTS.md` |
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
  `lake env lean docs/generate.lean`, which writes `docs/src/reference.md`, `docs/src/axioms.md` and
  this file. What the reference lists is in `Tests/Reference.lean`, which the build checks is
  complete. Build it first (`lake build Tests.Reference`). A helper in a module users work with is
  `private`.
- `lake env leanchecker <Module>` replays a module through the kernel, as CI does.

## Invariants

The build and CI check soundness (only the standard axioms and Axle's, Axle's axioms consistent, no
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
  model lacks the StableHLO operation, `StableHLO.Op`, its meaning, its text and its axiom, a golden
  test, its pinned statement, its clause in `Tests/Consistency.lean`, a checked run in
  `Tests/Run.lean`, and its clause and cases in `Tests/Differential.lean`. `CONTRIBUTING.md` has the
  steps.

# The documentation

The documentation, as published at https://frisbro303.github.io/axle/.

## Overview

Axle compiles ordinary Mathlib functions for [OpenXLA](https://openxla.org), the compiler
behind JAX, and proves that what runs computes them.

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`descend.run` runs on XLA. `loss_nonneg` is a Mathlib theorem about `loss` as written, and holds for
what XLA computes, up to rounding. Running needs no proofs.

- [Installation](https://frisbro303.github.io/axle/install.html) and the [quickstart](https://frisbro303.github.io/axle/quickstart.html) get you started.
- [Writing functions](https://frisbro303.github.io/axle/functions.html) lists everything `@[jit]` compiles.
- [Trust](https://frisbro303.github.io/axle/trust.html) explains why what runs is what you wrote, exactly what is assumed, and
  where floats differ from real numbers.
- [Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants.html) lists what the build checks.
- The [reference](https://frisbro303.github.io/axle/reference.html) documents every definition you use.

For coding agents, [`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md) is the
complete guide for agents.

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions. Like
[JAX](https://github.com/jax-ml/jax), it reaches hardware through PJRT.

## Installation

Add Axle to your `lakefile.lean`.

```
require axle from git "https://github.com/frisbro303/axle" @ "main"
```

Use the Lean toolchain in Axle's `lean-toolchain`. `lake exe cache get` downloads Mathlib prebuilt,
then `lake build` builds the rest. `import Axle` imports everything, Mathlib included.

The first build fetches XLA's CPU plugin and the PJRT header, both checked against pinned SHA-256s.
The plugin is built from the XLA commit JAX 0.12.1 uses, by Axle's Plugins workflow, for macOS on
Apple silicon and Linux on x86-64 and ARM64. On x86-64 it needs AVX2 and FMA, as JAX does. The build
needs network access once, `curl`, `tar`, `sha256sum` or `shasum`, and a C compiler.

### NVIDIA GPUs

On Linux with an NVIDIA GPU and CUDA 12, run functions on the GPU with JAX's CUDA plugin. `lake build
pjrt_cuda` fetches it from the `jax-cuda12-pjrt` wheel of JAX 0.12.1, checks it against a pinned
SHA-256, and puts it under `.lake/build/pjrt`. Then point `AXLE_PJRT_PLUGIN` at it.

```
lake build pjrt_cuda
export AXLE_PJRT_PLUGIN=$(ls .lake/build/pjrt/cuda-*/xla_cuda_plugin.so)
```

The plugin needs CUDA 12's libraries, cuDNN among them, where the dynamic loader finds them. CI
checks that the plugin loads and fits Axle's PJRT interface, on a machine without a GPU. Running on
a GPU is not tested.

### Other hardware

For other hardware, point `AXLE_PJRT_PLUGIN` at its PJRT plugin.

```
export AXLE_PJRT_PLUGIN=/path/to/plugin.so
```

## Quickstart

How far the columns of a 4 × 3 matrix are from orthonormal, as a function marked `@[jit]`.

```lean
@[jit] def defect (X : ℝ^[4, 3]) : ℝ :=
  ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2
```

`ℝ^[4, 3]` is Mathlib's `Matrix (Fin 4) (Fin 3) ℝ`, and `Xᵀ`, `*` and `1` are Mathlib's transpose,
product and identity. Write `open Axle` and `open scoped Matrix` at the top of the file.

Run it on XLA.

```
#eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← defect.run X))
```

This prints `[123.000000]`. Tensors are `f32` unless they are `Tensor s .f64`.

Prove something about it, in Mathlib.

```lean
theorem defect_nonneg (X : ℝ^[4, 3]) : 0 ≤ defect X :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
```

The theorem holds for what XLA computes, up to rounding. `defect.run_spec` says what `defect.run`
returns is `defect`.

## Writing functions

`@[jit] def f … := …` declares the Mathlib function `f` and compiles it. Sizes must be numbers, since
XLA compiles for fixed sizes. Alongside `f`, `@[jit]` declares the following.

| Declaration | What it is |
|---|---|
| `f.run` | `f` on XLA, from `Tensor`s to a `Tensor`, or a tuple of them, in `IO` |
| `f.stablehlo` | the StableHLO `f.run` runs |
| `f.modules` | that StableHLO in each float type, printed once |
| `f.run_eq` | `f.run` is `Program.run f.program`, checked by Lean's kernel |
| `f.program` | the program `@[jit]` built from `f` |
| `f.run_computes` | `f.program` computes `f`, checked by Lean's kernel |
| `f.run_spec` | what `f.run` returns is `f`, from Axle's [axioms](https://frisbro303.github.io/axle/trust.html) |
| `f.compiles` | `f.program` compiles, so `f.run` reaches XLA, checked by Lean's kernel |
| `f.certified` | `f.program` compiles and uses only the operations whose axioms `f.run_spec` rests on, checked by Lean's kernel, which evaluates the program once for both |

`f.run` computes in `f32`, or in `f64` for `f64` tensors or with `f.run (ft := .f64)`. Its
StableHLO is printed once for each float type (`f.modules`), and compiled by XLA on the first call.

### Types

| Write | Mathlib type |
|---|---|
| `ℝ` | `ℝ` |
| `ℝ^[n]` | `Fin n → ℝ` |
| `ℝ^[m, n]` | `Matrix (Fin m) (Fin n) ℝ` |
| `ℝ^[a, b, c]`, and so on | `Fin a → Matrix (Fin b) (Fin c) ℝ` |

### Constructs

| Construct | Meaning |
|---|---|
| `x + y`, `x - y`, `-x`, `x * y`, `x / y` | arithmetic, entrywise on vectors |
| `A * B`, `A * x`, `A *ᵥ x`, `Aᵀ`, `1` | matrix product, matrix times vector, transpose, identity. `Aᵀ * B`, `A * Bᵀ` and `Aᵀ *ᵥ x` transpose nothing |
| `c • x` | a number times a tensor |
| `⟪x, y⟫`, `x ⬝ᵥ y`, `‖x‖₂²` | dot product, squared length |
| `Real.exp x`, `Real.sqrt x`, `\|x\|`, `x ^ 2` | entrywise functions |
| `2`, `0.5`, `0` | numerals, exact rationals |
| `⊞ i j => e`, `fun i j => e` | the tensor with entries `e` |
| `⊞ b => A b * B b`, `⊞ b => (A b)ᵀ`, `⊞ b => ⟪x b, y b⟫` | one batched operation for all `b` |
| `x i`, `A[i, j]`, `T[i, j, k]` | entries, at the indices of an enclosing `⊞` or `∑` |
| `∑ i, e` | a sum over `Fin n` |
| `let y := v; e` | `v` computed once |
| `f^[n] x`, `Fin.foldl n (fun x i => e) x₀` | `n` steps, as one loop |
| `∇ f x` | the gradient of `f` at `x`, for `x` a vector, a matrix or a tensor of any rank |
| `jvp f x v` | the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v`, for `f x` of any shape |
| your own definitions | compiled where they are used |

Indices can be read in any order, each at most once. Inside `⊞ i j k => …`, `T[k, i, j]`, `M[i, k]`
and `v j` all work, as transposes and repeats of `T`, `M` and `v`. `v (i + 1)` and `M[i, i]` do not.

The body of `⊞` can itself be a tensor. A product, a matrix times a vector, a transpose or a dot
product of tensors that depend on the index of `⊞` is one batched operation over it, so
`⊞ b => A b * B b` is a single `dot_general`, not one per `b`.

A `⊞ b` whose body has a `let`, a loop or `∇` is compiled once, for one position, and then batched
as a whole (`Expr.vmap`). So `⊞ b => ∇ (fun w => (⟪X b, w⟫ - y b) ^ 2) w` gives the gradient for each
example as batched operations, and `⊞ b => f^[n] (x₀ b)` runs one loop over a batch of states. The
body reads the batch through terms `T b`, with `b` last.

### Derivatives along a direction

`jvp f x v` is the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v` (`jvp_vector`), for
`x`, `v` and `f x` tensors of any shape, so it gives the Jacobian of `f` applied to `v`. `@[jit]`
compiles it by forward-mode differentiation, proven to compute it (`tangent_spec`) under the same
condition as `∇`, that every operation is differentiable at its inputs, with the same goals for
`|·|`, `Real.sqrt` and division.

```lean
@[jit] def dExp (x v : ℝ^[3]) : ℝ^[3] := jvp (fun x => ⊞ i => Real.exp (x i)) x v
```

### Derivatives of derivatives

A gradient or a derivative along a direction can itself be differentiated, so a Hessian times a
vector is `jvp (fun x => ∇ f x) x v`, or `∇ (fun x => ⟪∇ f x, v⟫) x`. The inner derivative's
operations must then be smooth. That asks the same as for `∇`, except that
`Real.sqrt x` needs `0 < x`, since the derivative of `Real.sqrt` divides by `2 √x`. `positivity`
proves it for `Real.sqrt (‖x‖₂² + 1)`, and `differentiable_by` otherwise. `diffAt_back` and
`diffAt_tangent` prove, for every program, that its backward pass and tangent are then differentiable.

Derivatives nest to any depth, under the same condition. Differentiating `|x|`, `Real.sqrt x` and
`x / y` gives `sign x`, a division by `2 √x`, and divisions by `y` and `y · y`, which ask again
`x ≠ 0`, `0 < x` and `y ≠ 0`. So the derivatives of a smooth function are
smooth too (`smoothAt_back`, `smoothAt_tangent`), and a third or fourth derivative,
such as `jvp (fun x => jvp (fun x => ∇ f x) x v) x v`, asks nothing more than a second.

```lean
@[jit] def hvp (x v : ℝ^[3]) : ℝ^[3] :=
  jvp (fun x => ∇ (fun x => ∑ i, Real.exp (x i)) x) x v
```

### Several results

A function can return a tuple of tensors, such as `ℝ × ℝ^[2]`. It compiles to one program with
several results, and `f.run` returns a tuple of `Tensor`s. A `let` in front of the tuple is computed
once, for all of the results.

```lean
@[jit] def lossAndGrad (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ × ℝ^[2] :=
  (‖X * w - y‖₂², ∇ (fun w => ‖X * w - y‖₂²) w)
```

### Gradients

`∇ f x` is defined from Mathlib's derivative, and `0` where `f` has none. At each position of `x` it
is the derivative of `f` along the tensor that is `1` there and `0` elsewhere, and for a vector
`nabla_vector` says it is `fderiv ℝ f x (Pi.single j 1)` at `j`. `x` can be a vector, a matrix or a
tensor of any rank, so `∇ (fun W => ‖W * x - y‖₂²) W` is the gradient of a loss with respect to
weights `W`.

`@[jit]` compiles `∇` by reverse-mode differentiation, proven to be Mathlib's gradient wherever
every operation in the function is differentiable at its inputs, as Mathlib's `DifferentiableAt`
defines it (`DiffAt`). Every intermediate value of the function is computed once and shared by
the backward pass (`Expr.anf`), and so is its cotangent, so the gradient's program grows in
proportion to the function's. The backward pass is simplified before it is compiled, so it adds no
zeros, multiplies by no ones and computes no value it does not use (`Expr.simp`, proven to
compute the same function). The backward pass of a product transposes neither factor: it contracts
the cotangent with the other factor along the dimensions they share.

Every operation is differentiable everywhere, except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. For each of those inside `∇`, `@[jit]` needs a proof that `x`, or `y`, is
never zero, whatever the inputs. It states the goal in your terms and tries `positivity`, which
proves it for `Real.sqrt (‖x‖₂² + 1)` and `Real.exp a / (1 + Real.exp a)`. Otherwise, prove it
after the definition with `differentiable_by`.

```lean
@[jit] def dshifted (x : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ∑ i, Real.sqrt (x i ^ 2 - 2 * x i + 2)) x
differentiable_by
  intro i
  exact ne_of_gt (by nlinarith [sq_nonneg (x i - 1)])
```

The goal is about each operation, not about the function as a whole. `x ^ 2 / x` is `x` in Mathlib,
where `0 / 0 = 0`, but its divisor is zero at `0`, where the backward pass gives `0` rather than
`1`. So `|x i|` and `x ^ 2 / x` are not differentiated.

`∇` and `jvp` do not differentiate through loops, `f^[n] x` and `Fin.foldl`. This is a choice, not
a gap to be filled. A loop can compute a gradient, as in gradient descent, but a function with a
loop inside `∇` or `jvp` is an error at the declaration.

This is how the gradient is guaranteed. Where an operation can meet a point at which it has no
derivative, there is no gradient to guarantee, and other frameworks return some value there without
saying so. Axle asks for the function to be differentiable as written instead. For an L1 loss
`∑ i, |r i|`, the smooth `∑ i, Real.sqrt (r i ^ 2 + ε)` is differentiable everywhere, and
`positivity` proves it.

### Errors

`@[jit]` fails at the declaration, naming the part it cannot compile and pointing to this page.
`f` itself is still declared, as an ordinary Mathlib definition.

The other error `@[jit]` can give says that it failed to build the proof that the program is your
function. That is a bug in Axle, not in your definition. The reifier checks each step of the proof
as it builds it, and names the lemma and the term where it went wrong. Please report it.

### Limitations

- Sizes must be numbers. Loops are limited to 2³¹ steps, since their counter is a 32-bit integer.
- `f X w y` with real arguments cannot be evaluated in Lean. `f.run` is how it runs.
- Results are exact in the theorems and rounded on XLA. [Trust](https://frisbro303.github.io/axle/trust.html) lists where they
  differ.

### Tensors

`Tensor s ft` holds `f32` or `f64` numbers in row-major order. `Tensor.ofList`, `fill` and `ofFn`
make one, and `repr`, `toList` and `get` read one. Results stay with XLA, so reading one and passing
it to the next call copy nothing.

## Architecture



Each layer in the table below imports only the ones below it. `Tests/Architecture.lean` checks
this.

| Layer | What it holds |
|---|---|
| `Axle/Reify` | Notation, the reifier, and `@[jit]`. |
| `Axle/Program` | Programs, the compiler and its proof, reverse- and forward-mode differentiation with their proofs, and running. |
| `Axle/Trusted/Runtime` | Running StableHLO on XLA through PJRT, and its C bridge. |
| `Axle/Trusted/Axioms` | Axle's axioms. |
| `Axle/Trusted/Print` | Programs as StableHLO text. Core Lean only. |
| `Axle/Trusted/Semantics` | What StableHLO programs mean, over the real numbers. |
| `Axle/Tensor` | Exact values of tensors, and their views as Mathlib's types. |
| `Axle/Trusted/StableHLO` | A typed model of StableHLO, in which every program is well typed. Core Lean only. |

Only the runtime may step outside Lean's logic, to call into C, and only `Axle/Trusted/Axioms` may
declare axioms. No trusted layer depends on `Axle/Program` or `Axle/Reify`.

### The reifier

To reify is to turn something abstract into data. Lean elaborates a definition into a term built
from Mathlib's functions, and that term cannot run. The reifier (`Axle/Reify/`) walks it
and builds a program, an `Expr` that Axle can compile. Some constructs and what they become follow.

| Mathlib term | Program |
|---|---|
| `X * w`, which is `Matrix.mulVec X w` | a contraction (`FOp.contract`) of the programs for `X` and `w` |
| `a - b` on vectors | an entrywise subtraction of the programs for `a` and `b` |
| `‖x‖₂²`, which is `x ⬝ᵥ x` | a contraction of the program for `x` with itself |
| `Real.exp x` | an entrywise `exp` |
| `⊞ i j => M j i` | a transposition of the program for `M` |
| `X`, an argument | an input of the program |

Each construct has one rule, and one lemma in `Axle/Reify/Rules.lean`, proven once, which says the
rule's program computes the construct. For `X * w` the lemma says the contraction's meaning is
`Matrix.mulVec`. As it builds the program, the reifier combines these lemmas into one proof for your
function, `f.run_computes`, which Lean's kernel checks. So the reifier is not trusted, since a wrong
rule gives a proof the kernel rejects.

The reifier does not search and does not call `simp`. A construct either has its rule or is an
error at the declaration, naming the term. Your own definitions are unfolded where they are used.
Inside `⊞` and `∑`, a term depending on indices becomes a tensor over them. `M[i, j]` is `M`,
`M[j, i]` its transpose, `v j` the vector repeated along `i`, and a term without indices a number
repeated. A product or transpose of such tensors is one batched operation, with the indices as its
batch dimensions.

## Trust

A function becomes a program, the program a StableHLO program, and that text XLA runs. Each form
computes a function on exact real values, and each step keeps that function the same.



- **Reifying**, proven per function. `@[jit]` builds the program with one rule per construct, each
  with a lemma proven once, and assembles them into a proof for your function, `f.run_computes`,
  which Lean's kernel checks when you declare it. The reifier is not trusted, since a wrong rule fails the
  check. [The reifier](https://frisbro303.github.io/axle/architecture.html#the-reifier) explains how it works.
- **Compiling**, proven for all programs. `Expr.compile_spec` says the StableHLO program computes what
  the program does.
- **Printing and running**, by the axioms below. They say XLA computes what the printed program
  means, assuming every operation is exact. `f.run_spec` combines all three.

`#print axioms f.run_spec` lists everything a function relies on, which is Lean's `propext`,
`Classical.choice` and `Quot.sound`, the axioms about the operations its program has, and the two
about modules and XLA. `@[jit]` proves `f.run_spec` from those axioms only, so for
`‖X * w - y‖₂²` the list is `spec_dotGeneral`, `spec_subtract`, `spec_module` and
`xla_implements_spec`.

### Programs

An expression (`Expr Γ s`) is a tree of nine operations, namely constants, the identity, entrywise
functions, broadcasting, batched contraction, batched transposition, sums and reshaping. It also has
shared values, loops, and reads at a loop counter. Its variables are positions in a typed scope `Γ`
(`Idx`), the inputs and the values `let`, loops and `∇` bind, so an expression reads only variables
in scope, at the shape they hold, by construction. Each operation has a meaning (`FOp.meaning`), the
StableHLO it compiles to (`FOp.emit`), and a proof that they agree (`FOp.emit_spec`).

Here is `f.stablehlo` for `M * x + b`.

```
func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
```

### Gradients

`∇ f x` compiles to the backward pass of reverse-mode differentiation (`back`). `back_gradient`
proves it computes Mathlib's gradient where every operation has a derivative. First every
intermediate value of the function is shared (`Expr.anf`, proven to compute the same function and
to keep it differentiable), so that the derivative of each operation reads its arguments rather
than computes them again. The backward pass computes the cotangents of all variables in one sweep
(`backK`). At a shared value it sweeps the body, shares the cotangent of the value, and sweeps the
value once, so each value and each cotangent is computed once and the gradient's program grows with
the function's. The
proof takes the derivative along a family of environments, one variable for each value in scope.
`gradExpr_eval` puts these together for the program `∇` compiles to. That every operation is
differentiable at its inputs (`DiffAt`), which also says the function has no loop, is proven per
function, from goals in your terms that `positivity` or your `differentiable_by` proves, that every
`|·|`, `Real.sqrt` and divisor is never zero.

`jvp f x v` compiles to the tangent of forward-mode differentiation (`tangent`). `tangent_spec` proves it
computes Mathlib's derivative along `v`, under the same condition.

A derivative inside another is differentiated in turn. `diffAt_back` and `diffAt_tangent` prove that
the backward pass and the tangent of a program are differentiable at their inputs where the
program's operations are smooth (`SmoothAt`), so that `back_gradient` and
`tangent_spec` apply to them. `smoothAt_back` and `smoothAt_tangent` prove that they are then smooth too,
so that derivatives nest to any depth, under the same condition.

### Axle's axioms

The axioms are in `Axle/Trusted/Axioms.lean`, in three parts.

- **Each operation.** An operation written as StableHLO computes what the model says (`Op.meaning`).
  Each is checked against its section of the
  [StableHLO specification](https://openxla.org/stablehlo/spec).
- **Programs.** A printed module computes its operations in order, its loops step by step, and returns
  its results. Checked against the printer.
- **XLA.** XLA computes what the specification says. A claim about XLA, not Axle.

The axioms are about Axle's typed programs, not their text. `spec.op o` is what the specification
says the operation `o` computes, as Axle prints it. That the printer prints each operation as its
docstring says is part of the trusted base, below. Stated on programs, the axioms cannot contradict
each other. Taking each opaque constant to be the meaning satisfies all of them, which
`Tests/Consistency.lean` proves. Each axiom is also tested. `Tests/Run.lean` runs every operation on
XLA and checks the result, and `Tests/Differential.lean` runs every operation on many generated
shapes and inputs, comparing XLA with a floating-point evaluator of the meaning. The build fails if
they disagree, or if an axiom is not tested.


#### Each operation

`stablehlo.constant`, as Axle prints it, is a tensor with every entry the literal `c`, read as an
exact value. For a float that is the literal itself. Axle prints the nearest float, and rounding to
it is outside the axioms like every other rounding ([specification](https://openxla.org/stablehlo/spec#constant)).

```lean
axiom Axle.StableHLO.spec_constant (t : TensorType) (c : t.elem.Lit) :
  spec.op (Op.constant t c) = (Op.constant t c).meaning
```

`stablehlo.iota` along dimension `dim` is the `i32` tensor whose entry at each position is that
position's coordinate along `dim` ([specification](https://openxla.org/stablehlo/spec#iota)).

```lean
axiom Axle.StableHLO.spec_iota (s : Shape) (dim : Fin (List.length s)) :
  spec.op (Op.iota s dim) = (Op.iota s dim).meaning
```

`stablehlo.negate` computes `-x` at each position ([specification](https://openxla.org/stablehlo/spec#negate)).

```lean
axiom Axle.StableHLO.spec_negate (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.negate ft s) =
    (Op.unary UnaryFn.negate ft s).meaning
```

`stablehlo.abs` computes `|x|` at each position ([specification](https://openxla.org/stablehlo/spec#abs)).

```lean
axiom Axle.StableHLO.spec_abs (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.abs ft s) = (Op.unary UnaryFn.abs ft s).meaning
```

`stablehlo.sqrt` computes `√x` at each position, for `x ≥ 0`. Where `x < 0` the specification
says NaN and the model says `0`, and Axle's theorems say nothing about such inputs
([specification](https://openxla.org/stablehlo/spec#sqrt)).

```lean
axiom Axle.StableHLO.spec_sqrt (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.sqrt ft s) = (Op.unary UnaryFn.sqrt ft s).meaning
```

`stablehlo.exponential` computes `exp x` at each position
([specification](https://openxla.org/stablehlo/spec#exponential)).

```lean
axiom Axle.StableHLO.spec_exponential (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.exponential ft s) =
    (Op.unary UnaryFn.exponential ft s).meaning
```

`stablehlo.sign` computes `-1`, `0` or `1` at each position, as `x` is negative, zero or positive
([specification](https://openxla.org/stablehlo/spec#sign)).

```lean
axiom Axle.StableHLO.spec_sign (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.sign ft s) = (Op.unary UnaryFn.sign ft s).meaning
```

`stablehlo.add` computes `x + y` at each position ([specification](https://openxla.org/stablehlo/spec#add)).

```lean
axiom Axle.StableHLO.spec_add (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.add ft s) = (Op.binary BinaryFn.add ft s).meaning
```

`stablehlo.subtract` computes `x - y` at each position
([specification](https://openxla.org/stablehlo/spec#subtract)).

```lean
axiom Axle.StableHLO.spec_subtract (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.subtract ft s) =
    (Op.binary BinaryFn.subtract ft s).meaning
```

`stablehlo.multiply` computes `x · y` at each position
([specification](https://openxla.org/stablehlo/spec#multiply)).

```lean
axiom Axle.StableHLO.spec_multiply (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.multiply ft s) =
    (Op.binary BinaryFn.multiply ft s).meaning
```

`stablehlo.divide` computes `x / y` at each position, for `y ≠ 0`. Where `y = 0` the
specification says infinity or NaN and the model says `0`, and Axle's theorems say nothing about
such inputs ([specification](https://openxla.org/stablehlo/spec#divide)).

```lean
axiom Axle.StableHLO.spec_divide (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.divide ft s) =
    (Op.binary BinaryFn.divide ft s).meaning
```

`stablehlo.compare` with `EQ` computes, at each position, whether `x = y`
([specification](https://openxla.org/stablehlo/spec#compare)).

```lean
axiom Axle.StableHLO.spec_compare_eq (t : TensorType) :
  spec.op (Op.compare CompareDir.eq t) = (Op.compare CompareDir.eq t).meaning
```

`stablehlo.select` computes, at each position, `y` where the predicate `p` is true and `z` where
it is false ([specification](https://openxla.org/stablehlo/spec#select)).

```lean
axiom Axle.StableHLO.spec_select (t : TensorType) :
  spec.op (Op.select t) = (Op.select t).meaning
```

`stablehlo.broadcast_in_dim` onto new leading dimensions `s` repeats a tensor of shape `t`. Entry
`[i, j]` of the result, for positions `i` of `s` and `j` of `t`, is entry `[j]` of the operand
([specification](https://openxla.org/stablehlo/spec#broadcast_in_dim)).

```lean
axiom Axle.StableHLO.spec_broadcast (e : ElemType) (s t : Shape) :
  spec.op (Op.broadcast e s t) = (Op.broadcast e s t).meaning
```

`stablehlo.dot_general` with batch dimensions `b` and contracting dimensions `k` computes, for each
batch position `p`, position `i` of `m` and position `j` of `n`, the sum over positions `l` of
`k` of `x[p, i, l] · y[p, l, j]`, where with `lt` the operand `x` holds its contracting dimensions
before its free ones, and is read at `[p, l, i]`, and with `rt` the operand `y` holds them after,
and is read at `[p, j, l]` ([specification](https://openxla.org/stablehlo/spec#dot_general)).

```lean
axiom Axle.StableHLO.spec_dotGeneral (ft : FloatType) (b m k n : Shape)
  (lt rt : Bool) :
  spec.op (Op.dotGeneral ft b m k n lt rt) =
    (Op.dotGeneral ft b m k n lt rt).meaning
```

`stablehlo.transpose` keeping the leading dimensions `b` and swapping blocks `s` and `t` computes
the tensor whose entry `[p, j, i]`, for positions `p` of `b`, `j` of `t` and `i` of `s`, is entry
`[p, i, j]` of the operand ([specification](https://openxla.org/stablehlo/spec#transpose)).

```lean
axiom Axle.StableHLO.spec_transpose (e : ElemType) (b s t : Shape) :
  spec.op (Op.transpose e b s t) = (Op.transpose e b s t).meaning
```

`stablehlo.dynamic_slice` of one entry along the leading dimension, at an `i32` start `k`, computes
the slice `x[c]`, where `c` is `k` clamped to `0, …, n - 1`
([specification](https://openxla.org/stablehlo/spec#dynamic_slice)).

```lean
axiom Axle.StableHLO.spec_dynamicSlice (e : ElemType) (n : ℕ) (s : Shape) :
  spec.op (Op.dynamicSlice e n s) = (Op.dynamicSlice e n s).meaning
```

`stablehlo.reshape` computes a tensor of shape `s` with the same entries in row-major order. Entry
number `q` of the result, counting in row-major order, is entry number `q` of the operand
([specification](https://openxla.org/stablehlo/spec#reshape)).

```lean
axiom Axle.StableHLO.spec_reshape (t : TensorType) (s : Shape)
  (h : t.shape.size = s.size) :
  spec.op (Op.reshape t s h) = (Op.reshape t s h).meaning
```

#### Programs

A module Axle prints computes what the specification says its `func.func @main` does. It applies
each operation in order, names each value once and uses it later, runs the body of each
`stablehlo.while` while its `i32` counter, from `0`, is below its bound, and gives its results with
`return`. In Lean, that is the program's meaning with each operation meaning what the specification
says it computes ([specification](https://openxla.org/stablehlo/spec#programs)).

```lean
axiom Axle.StableHLO.spec_module {ins out : List TensorType} (p : Prog ins out) :
  spec.module p = Prog.meaningWith (fun {ins} {t} o => spec.op o) p
```

#### XLA

XLA, running a module Axle prints, computes what the StableHLO specification says it computes,
on exact values. This is the one claim about XLA rather than about Axle, that XLA implements the
specification. That it does so in `f32` or `f64`, rounding each operation, is outside the axioms.

```lean
axiom Axle.StableHLO.xla_implements_spec {ins out : List TensorType}
  (p : Prog ins out) : exec p = spec.module p
```



### Floats, and other things outside the axioms

The axioms assume every operation is exact. That is an idealization. Read literally, they are false
for floats, since in `f32` `10⁸ + 1` is `10⁸`. What they establish is that XLA runs the right
computation, your function's operations in your function's arrangement. What XLA computes differs
from that in these ways, which no theorem covers.

- **Rounding.** XLA computes in `f32` or `f64` and rounds every operation. Axle does not bound the
  difference, which can be large for ill-conditioned problems.
- **Division by zero and square roots of negatives.** Mathlib defines `x / 0 = 0` and `Real.sqrt x = 0`
  for negative `x`. XLA returns infinity or NaN, so there a theorem says nothing about XLA's result.
- **Overflow.** `f32` overflows above about 3.4 × 10³⁸ and `f64` above about 1.8 × 10³⁰⁸. In `f32`,
  `Real.exp` overflows at about 88.
- **Numerals.** `0.1` is exactly one tenth in the function. XLA uses the nearest float.

One more thing is assumed. The C bridge (`Axle/Trusted/Runtime/`) passes buffers to XLA and back
unchanged, and the plugin is the pinned one, checked by SHA-256 and a build-provenance attestation.

### The trusted base

`Axle/Trusted/` holds what the axioms are about, which is the typed model of StableHLO, its meaning, the
printer, the axioms, and the runtime. Each file says what is trusted about it, and every operation
the printer prints is shown in a golden test. [Invariants](https://frisbro303.github.io/axle/invariants.html) lists every check.

## Invariants and AI-assisted work

Axle welcomes code written with AI. The contributor is responsible for it and must understand it.
The codebase's correctness is helped by the invariants below, which the build and CI enforce. A
check is never edited to make it pass. A change to one is declared with `Checks:`.

| Invariant | Checked by | When |
|---|---|---|
| Every declaration depends only on `propext`, `Classical.choice` and `Quot.sound`, except `Program.xla_eq`, which also depends on Axle's axioms. | `Tests/Trust.lean` | build |
| Only `Axle/Trusted/Axioms.lean` declares axioms and opaque constants, and its list of axioms is pinned. | `Tests/Trust.lean` | build |
| Axle's axioms are consistent. They hold of a model built from the meaning, proven from Lean's standard axioms alone, and they are exactly what that model satisfies. | `Tests/Consistency.lean` | build |
| Every axiom is run. A program applying its operation runs on XLA with its result checked, a module with a loop for `spec_module`. | `Tests/Run.lean` | build |
| XLA agrees with the meaning. Every operation, on generated shapes, parameters and inputs, and programs with loops, run on XLA in `f32` and `f64`, match a floating-point evaluator that mirrors `Op.meaning` clause by clause. | `Tests/Differential.lean` | build |
| No `unsafe`, `opaque` (so no `partial`), `@[extern]` or `@[implemented_by]` outside `Axle/Trusted/Runtime/`. | `Tests/Trust.lean`, `Tests/Hygiene.lean` | build |
| Nothing skips checking. There is no `debug.skipKernelTC`, `maxHeartbeats`, disabled linter, `@[nolint]` or `#exit`. These leave no trace in the environment, so the source is read. | `Tests/Hygiene.lean` | build |
| Lean's kernel accepts every module, replayed from scratch. | `leanchecker` | CI |
| The statements of the guarantees are pinned. They are `Expr.compile_spec`, `Program.compile_meaning`, `Program.compile_isSome`, `Expr.simp_eval`, `Expr.vmap_eval`, `back_gradient`, `gradExpr_eval`, `view_gradientOf`, `nabla_vector`, `grad_view`, `tangent_spec`, `jvpExpr_eval`, `jvp_view`, `diffAt_back`, `diffAt_tangent`, `smoothAt_back`, `smoothAt_tangent`, `meaning_eq`, every axiom, `Program.xla_eq`, `Program.xla_eq_kinds`, `Program.runModule_modules`, the definitions of `Program.meaning`, `Program.run`, `Program.runModule`, `Program.module` and `Program.xla`, and the theorems `@[jit]` declares. A failing proof is fixed, never its statement weakened. | `Tests/Statements.lean` | build |
| Each guarantee uses only the axioms it should. | `Tests/Meaning.lean` | build |
| The trusted base is exactly `Axle/Trusted/`, and no trusted layer depends on the rest. | `Tests/Architecture.lean` | build |
| Each trusted file says what is trusted about it. | `Tests/Trust.lean` | build |
| Every operation, entrywise function and comparison of the model, and every operation of programs, is printed by a golden test. An operation nothing uses is removed. | `Tests/Ops.lean` | build |
| The plugin is the pinned one, by SHA-256 and attestation, and has the PJRT C API the runtime expects. | the build, and the runtime | build, run |
| A commit that changes `Axle/Trusted/` or a golden text says what and why, in a line `Trusted:`. | `scripts/check_commits.py` | commit, CI |
| A commit that changes a check, a workflow, a hook, the toolchain, `docs/generate.lean`, `CONTRIBUTING.md` or the rules for agents (`docs/agents.md`) says what and why, in a line `Checks:`. | `scripts/check_commits.py` | commit, CI |
| No commit credits a coding agent. | `scripts/check_commits.py` | commit, CI |
| Each layer imports only the layers below it. | `Tests/Architecture.lean` | build |
| Lean and C files have no plain comments. | `Tests/NoComments.lean`, the pre-commit hook | build, commit |
| Every definition has a docstring. | `Tests/Docs.lean` | build |
| Tests have no side effects. No test writes, moves or removes a file. | `Tests/Hygiene.lean`, and a check that the working tree is unchanged after the tests | build, CI |
| The reference lists every declaration users see. | `Tests/Reference.lean` | build |
| `AGENTS.md` is the documentation as generated, never edited by hand. | a check that generating it again changes nothing | CI |
| The documentation's generator writes only `docs/`, `AGENTS.md`, `CONTRIBUTING.md` and `README.md`. | `docs/generate.lean`, and a check of what changed when it ran | CI |
| The documentation's examples compile. | the Checks workflow | CI |

_Build_ is `lake build Tests`, _CI_ the Checks workflow on every push, and _commit_ the
`commit-msg` and `pre-commit` hooks. `git log --grep '^Trusted:'` is the history of the trusted
base, and `CODEOWNERS` asks for review of the trusted base and the checks. `main` is protected.
A pull request needs every check to pass and a code owner's review before it merges, and no one
can force-push to `main` or delete it.

### How the invariants guard AI-assisted work

An agent pressed to make the build pass fails in recognisable ways, each leaving the proofs checking
while the guarantee weakens. Each is caught.

| An agent might | and then |
|---|---|
| prove an easier statement | it no longer matches the one pinned in `Tests/Statements.lean` |
| edit a check until it passes | the commit needs a `Checks:` line saying why |
| update a golden text to match new output | the commit needs a `Trusted:` line saying why |
| add an axiom, `sorry`, `native_decide`, `unsafe` or `@[extern]` | the trust checks and the source scan find it |
| skip checking with `debug.skipKernelTC`, `maxHeartbeats 0`, a disabled linter or `#exit` | the source scan finds it |
| add an operation nothing tests | golden coverage fails |
| break the layering, or leave a definition undocumented | the architecture or documentation check fails |
| write a test with side effects | the source scan, or CI's check of the working tree, fails |

Agents read the same rules in
[`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md).

## Performance

Axle, NumPy and JAX on the same eight programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `f712226a49e3` (2026-12-02), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler, and its gradients are
written by hand. JAX's gradients are `jax.grad`.

### Time per call

Each program runs for at least a second after its first call, in 10 rounds, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

| Program | NumPy (ms) | JAX (ms) | Axle (ms) | Same result |
|---|---|---|---|---|
| 512 × 512 matrix product | 0.170 | 0.204 | 0.196 | yes |
| 2048 × 2048 matrix times a vector | 0.123 | 0.105 | 0.091 | yes |
| `defect` of a 1024 × 256 matrix | 0.113 | 0.181 | 0.170 | yes |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.685 | 0.222 | 0.215 | yes |
| 1000 steps of explicit Euler, 64 × 64 | 1.220 | 0.134 | 0.136 | yes |
| gradient of a least-squares loss, 1024 × 256 | 0.025 | 0.044 | 0.032 | yes |
| gradient of a two-layer network, 256 × 64 | 0.041 | 0.057 | 0.045 | yes |
| gradient of eight layers with shared weights, 64 × 64 | 0.047 | 0.020 | 0.013 | yes |

### The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

| Program | JAX (ms) | Axle (ms) |
|---|---|---|
| 512 × 512 matrix product | 20.821 | 11.338 |
| 2048 × 2048 matrix times a vector | 10.472 | 8.282 |
| `defect` of a 1024 × 256 matrix | 13.215 | 13.128 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 5.366 | 3.444 |
| 1000 steps of explicit Euler, 64 × 64 | 17.101 | 18.539 |
| gradient of a least-squares loss, 1024 × 256 | 14.491 | 11.890 |
| gradient of a two-layer network, 256 × 64 | 17.648 | 12.700 |
| gradient of eight layers with shared weights, 64 × 64 | 39.160 | 27.620 |

## Reference

Everything you use, generated from Axle's docstrings. What `@[jit] def f` declares is in
[writing functions](https://frisbro303.github.io/axle/functions.html).

### Declaring functions

A numerical function is a Mathlib definition marked `@[jit]`.

#### `@[jit] def f (x : ℝ^[n]) … : … := …`

`@[jit]` compiles a function of real numbers, vectors and matrices for XLA.

#### `@[jit] def f … := … differentiable_by tac`

Where `f` takes `∇` of a function with `|x|`, `Real.sqrt x` or `x / y`, `tac` proves that `x`,
or `y`, is never zero, for the goals `positivity` does not prove.

### Notation

Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.

#### `ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]`

`ℝ^[n]` is `Fin n → ℝ`, `ℝ^[m, n]` is `Matrix (Fin m) (Fin n) ℝ`, and `ℝ^[a, b, …]` is
`Fin a → ℝ^[b, …]`, so that the last two dimensions of a tensor form matrices.

#### `A[i, j]`

`X[i, j]` is entry `i, j` of a matrix.

#### `T[i, j, k, …]`

`T[i, j, k, …]` is an entry of a tensor of rank three or more.

#### `⊞ i => e    ⊞ i j => e`

`⊞ i => b` is the vector with entry `b` at `i`, and `⊞ i j => b` the matrix.

#### `‖x‖₂²`

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

#### `Axle.normSq`

```lean
Axle.normSq {n : ℕ} (x : Fin n → ℝ) : ℝ
```

The squared Euclidean norm of a vector, `x ⬝ᵥ x`, written `‖x‖₂²`.

#### `Axle.normSq_eq`

```lean
Axle.normSq_eq {n : ℕ} (x : Fin n → ℝ) : normSq x = x ⬝ᵥ x
```

`‖x‖₂²` is the dot product of `x` with itself.

#### `Axle.mulVec_eq`

```lean
Axle.mulVec_eq {m n : ℕ} (X : Matrix (Fin m) (Fin n) ℝ) (w : Fin n → ℝ) :
  X * w = X.mulVec w
```

`X * w` is Mathlib's matrix–vector product.

#### `Axle.nabla`

```lean
Axle.nabla {α : Type} {s : Shape} [HasShape α s] (f : α → ℝ) (x : α) : α
```

`∇ f x` is the gradient of `f` at `x`, for `x` a vector, a matrix or a tensor of any rank: at
each position, the derivative of `f` along the tensor that is `1` there and `0` elsewhere. Where `f`
is not differentiable, Mathlib's derivative, and so the gradient, is `0`.

#### `Axle.nabla_vector`

```lean
Axle.nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) :
  ∇ f x = fun j => (fderiv ℝ f x) (Pi.single j 1)
```

On vectors, `∇ f x` at `j` is the derivative of `f` along the unit vector `j`, as Mathlib
writes it.

#### `Axle.gradView`

```lean
Axle.gradView {s : Shape} (f : View s → ℝ) (x : View s) : View s
```

The gradient of a function of a tensor of shape `s`, read as Mathlib's types: at each position,
the derivative of `f` along the tensor that is `1` there and `0` elsewhere.

#### `Axle.jvp`

```lean
Axle.jvp {α β : Type} {s t : Shape} [HasShape α s] [HasShape β t] (f : α → β)
  (x v : α) : β
```

`jvp f x v` is the derivative of `f` at `x` along `v`, Mathlib's `fderiv ℝ f x v`, for `x`, `v`
and `f x` tensors of any shape, real numbers, vectors, matrices or tensors of higher rank. Where `f`
is not differentiable, Mathlib's derivative, and so this, is `0`.

#### `Axle.jvp_vector`

```lean
Axle.jvp_vector {m n : ℕ} (f : (Fin n → ℝ) → Fin m → ℝ) (x v : Fin n → ℝ) :
  jvp f x v = (fderiv ℝ f x) v
```

On vectors, `jvp f x v` is Mathlib's `fderiv ℝ f x v`.

#### `Axle.jvp_scalar`

```lean
Axle.jvp_scalar {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x v : Fin n → ℝ) :
  jvp f x v = (fderiv ℝ f x) v
```

On a function of a vector to a number, `jvp f x v` is Mathlib's `fderiv ℝ f x v`.

#### `Axle.jvpView`

```lean
Axle.jvpView {s t : Shape} (f : View s → View t) (x v : View s) : View t
```

The derivative of a function of tensors of shape `s` to tensors of shape `t`, read as Mathlib's
types, at `x` along `v`.

#### `Axle.HasShape`

```lean
Axle.HasShape (α : Type) (s : outParam Shape) : Type
```

The types of tensors of shape `s`: real numbers, matrices, and functions of `Fin n` to them,
such as vectors. Each is `View s`, by `toView` and `ofView`, which are the identity.

### Tensors

Arrays of floats in memory, which `f.run` takes and returns.

#### `Axle.Tensor`

```lean
Axle.Tensor (s : Shape) (ft : FloatType := FloatType.f32) : Type
```

A tensor of floats of type `ft` (by default `f32`), in row-major order, held in host memory or
by XLA after a program computed it.

#### `Axle.Tensor.ofList`

```lean
Axle.Tensor.ofList {s : Shape} {ft : FloatType} (xs : List Float) : Tensor s ft
```

The tensor with entries `xs` in row-major order (missing entries `0`).

#### `Axle.Tensor.fill`

```lean
Axle.Tensor.fill {s : Shape} {ft : FloatType} (x : ft.Scalar) : Tensor s ft
```

The tensor with every entry `x`.

#### `Axle.Tensor.ofFn`

```lean
Axle.Tensor.ofFn {s : Shape} {ft : FloatType} (f : Index s → ft.Scalar) :
  Tensor s ft
```

The tensor with entries `f i` (`i` in row-major order).

#### `Axle.Tensor.get`

```lean
Axle.Tensor.get {s : Shape} {ft : FloatType} (t : Tensor s ft) (i : Index s) :
  ft.Scalar
```

The entry at position `i`.

#### `Axle.Tensor.getFlat`

```lean
Axle.Tensor.getFlat {s : Shape} {ft : FloatType} (t : Tensor s ft)
  (k : Fin s.size) : ft.Scalar
```

The entry at row-major position `k`.

#### `Axle.Tensor.toList`

```lean
Axle.Tensor.toList {s : Shape} {ft : FloatType} (t : Tensor s ft) : List Float
```

All entries in row-major order, as `Float`s.

#### `Axle.Tensor.rows`

```lean
Axle.Tensor.rows {ft : FloatType} {m n : ℕ} (t : Tensor [m, n] ft) :
  List (List Float)
```

A matrix as its list of rows, as `Float`s.

#### `Axle.StableHLO.FloatType`

```lean
Axle.StableHLO.FloatType : Type
```

The floating-point types.

#### `Axle.RunsIn`

```lean
Axle.RunsIn (ft : FloatType) : Prop
```

The float types programs run in. `f32` is the default, chosen when nothing else fixes the float
type.

### Programs

What `@[jit]` builds, `f.program`, which `f.run_computes` says computes `f`.

#### `Axle.Program`

```lean
Axle.Program (ins outs : List Shape) : Type
```

**A program**, with inputs of shapes `ins` and results of shapes `outs`.

#### `Axle.Program.meaning`

```lean
Axle.Program.meaning {ins outs : List Shape} (P : Program ins outs) :
  ValueFn ins (Values outs)
```

**What a program means**, the function of real tensors it computes, taking its inputs one by
one.

#### `Axle.Program.compile`

```lean
Axle.Program.compile {ins outs : List Shape} (ft : FloatType)
  (P : Program ins outs) :
  Option (Prog (List.map (ty ft) ins) (List.map (ty ft) outs))
```

**The StableHLO program** `P` compiles to, computing in `ft`, or `none` if `P` has a loop of `2³¹`
steps or more. `Program.compile_isSome` proves it compiles otherwise (`Program.Bound`), and `@[jit]`
proves that for every program it builds (`f.compiles`).

#### `Axle.Program.compile_meaning`

```lean
Axle.Program.compile_meaning {ins outs : List Shape} (ft : FloatType)
  (P : Program ins outs)
  {p : Prog (List.map (ty ft) ins) (List.map (ty ft) outs)}
  (h : Program.compile ft P = some p) (xs : Values ins) :
  p.meaning (toVals ft xs) = toVals ft (ValueFn.uncurry ins P.meaning xs)
```

**What runs is what the program means.** The StableHLO program `P` compiles to, the one
`P.run` runs, computes `P.meaning` on every input.

#### `Axle.Program.Bound`

```lean
Axle.Program.Bound {ins outs : List Shape} (P : Program ins outs) : Bool
```

**`P` compiles** when every loop has fewer than `2³¹` steps.

#### `Axle.Program.compile_isSome`

```lean
Axle.Program.compile_isSome {ins outs : List Shape} (P : Program ins outs)
  (h : P.Bound = true) (ft : FloatType) : (Program.compile ft P).isSome = true
```

**Bound programs compile**, in every float type.

#### `Axle.Program.run`

```lean
Axle.Program.run {ins outs : List Shape} {ft : FloatType} [RunsIn ft]
  {R G : Type} [Results ft outs R] [Curry ft ins (IO R) G]
  (P : Program ins outs) : G
```

**Run a program on XLA**, in the float type of its tensors (`f32` by default), returning one
tensor for one result and a tuple for several. It runs the StableHLO the program compiles to
(`Program.compile_meaning`), compiled by XLA once and cached.

#### `Axle.Program.module`

```lean
Axle.Program.module {ins outs : List Shape} (ft : FloatType)
  (P : Program ins outs) : Option String
```

The StableHLO module of `P`, computing in `ft`: `Program.compile`, printed, or `none` if it
does not compile.

#### `Axle.Program.runModule`

```lean
Axle.Program.runModule {ins outs : List Shape} {ft : FloatType} [RunsIn ft]
  {R G : Type} [Results ft outs R] [Curry ft ins (IO R) G]
  (_P : Program ins outs) (text : Option String) : G
```

**Run the printed module `text` of `P` on XLA** (`P.module`), in the float type of its tensors,
returning one tensor for one result and a tuple for several. XLA compiles it once and caches it. `P`
gives only the types of its inputs and results.

#### `Axle.Program.runModule_modules`

```lean
Axle.Program.runModule_modules {ins outs : List Shape} {ft : FloatType}
  [RunsIn ft] {R G : Type} [Results ft outs R] [Curry ft ins (IO R) G]
  (P : Program ins outs) : P.runModule (P.modules.get ft) = P.run
```

**Running the module kept for `ft` is `P.run`.**

#### `Axle.Program.stablehlo`

```lean
Axle.Program.stablehlo {ins outs : List Shape} {ft : FloatType} [RunsIn ft]
  (P : Program ins outs) : String
```

The StableHLO module `P.run` runs, in `ft`.

#### `Axle.Program.xla`

```lean
Axle.Program.xla {ins outs : List Shape} (ft : FloatType)
  (P : Program ins outs) : ValueFn ins (Values outs)
```

**What `P.run` returns**, on exact values, when it returns. That is what XLA computes
(`StableHLO.exec`) running the StableHLO `P` compiles to, in `ft`. If `P` does not compile, `P.run`
fails instead of returning, and this is `P.meaning`.

#### `Axle.Program.xla_eq`

```lean
Axle.Program.xla_eq {ins outs : List Shape} (ft : FloatType)
  (P : Program ins outs) : Program.xla ft P = P.meaning
```

**What runs computes the program.** What `P.run` returns, when it returns, is `P.meaning`. This
follows from `StableHLO.xla_computes`, which rests on Axle's axioms, that XLA computes the meaning of
the StableHLO Axle prints.

### Inside programs

Expressions, their operations, and the proofs that compiling and differentiating them are correct.

#### `Axle.Expr`

```lean
Axle.Expr : Ctx → Shape → Type
```

**Expressions**, the expression of a program for a tensor of shape `s`, with the variables `Γ` in
scope. A variable is a position in `Γ`, so every expression reads only variables in scope, at the
kind they hold.

#### `Axle.FOp`

```lean
Axle.FOp : List Shape → Shape → Type
```

**The operations of programs**, on tensors of real numbers, with the shapes of their
inputs and of their result. Each compiles to one StableHLO operation, or a few.

#### `Axle.FOp.meaning`

```lean
Axle.FOp.meaning {ins : List Shape} {s : Shape} :
  FOp ins s → Values ins → Value s
```

**What an operation means**, its exact result on exact inputs.

#### `Axle.FOp.emit`

```lean
Axle.FOp.emit (ft : FloatType) {Δ : Scope} {r : List TensorType}
  {ins : List Shape} {s : Shape} :
  FOp ins s →
    Args Δ (List.map (ty ft) ins) → Axle.Cont Δ (ty ft s) r → Option (Prog Δ r)
```

The StableHLO of an operation, applied to `xs`, then `K`.

#### `Axle.FOp.emit_spec`

```lean
Axle.FOp.emit_spec {ft : FloatType} {Δ : Scope} {r : List TensorType}
  {ins : List Shape} {s : Shape} (o : FOp ins s)
  (xs : Args Δ (List.map (ty ft) ins)) (K : Axle.Cont Δ (ty ft s) r)
  (ρ : Vals Δ) (Φ : Value s → Vals r) {p : Prog Δ r} :
  ContSpec K ρ Φ →
    FOp.emit ft o xs K = some p →
      p.meaning ρ = Φ (o.meaning (ofVals ft (Args.get ρ xs)))
```



#### `Axle.Expr.compile_spec`

```lean
Axle.Expr.compile_spec {ft : FloatType} {r : List TensorType} {Γc : Ctx}
  {s : Shape} (e : Expr Γc s) (Γ : Scope) (σ : VarMap ft Γc Γ)
  (K : Axle.Cont Γ (ty ft s) r) (ρE : Env Γc) (ρ : Vals Γ)
  (Φ : Value s → Vals r) {p : Prog Γ r} :
  σ.Agrees ρE ρ →
    ContSpec K ρ Φ →
      Expr.compile ft e Γ (fun {k} => σ) K = some p →
        p.meaning ρ = Φ (Expr.eval ρE e)
```



#### `Axle.Expr.anf`

```lean
Axle.Expr.anf {Γ : Ctx} {s : Shape} (e : Expr Γ s) : Expr Γ s
```

**An expression with the result of every operation shared.**

#### `Axle.Expr.anf_eval`

```lean
Axle.Expr.anf_eval {Γ : Ctx} (ρ : Env Γ) {s : Shape} (e : Expr Γ s) :
  Expr.eval ρ e.anf = Expr.eval ρ e
```

**Sharing every intermediate value computes the same function.**

#### `Axle.Expr.simp`

```lean
Axle.Expr.simp {Γ : Ctx} {s : Shape} (e : Expr Γ s) : Expr Γ s
```

**A program simplified**, bottom up.

#### `Axle.Expr.simp_eval`

```lean
Axle.Expr.simp_eval {Γ : Ctx} (ρ : Env Γ) {s : Shape} (e : Expr Γ s) :
  Expr.eval ρ e.simp = Expr.eval ρ e
```

**A simplified program computes the same function.**

#### `Axle.back`

```lean
Axle.back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (Kind.tensor sx))
  {t : Shape} (e : Expr Γ t) (ct : Expr Δ t) : Expr Δ sx
```

**The backward pass**, the cotangent of `x`, given the cotangent `ct` of `e`, whose variables `f`
renames into those of `x` and `ct`: one sweep (`backK`) from no cotangents, read at `x`.

#### `Axle.back_gradient`

```lean
Axle.back_gradient {Γ : Ctx} {sx : Shape} {ρ : Env Γ} {v : Value sx}
  (e : Expr (Kind.tensor sx :: Γ) []) (hm : DiffAt (v, ρ) e) :
  Expr.eval (v, ρ) (back (fun {k} y => y) Idx.here e (Expr.cst [] 1)) =
    gradientOf (fun w => Expr.eval (w, ρ) e ()) v
```

**The backward pass computes the gradient** of a scalar program made of operations and shared
values that are differentiable at their inputs, with respect to its innermost variable.

#### `Axle.tangent`

```lean
Axle.tangent {Γ Δ : Ctx} (f : Rename Γ Δ)
  (T : {s : Shape} → Idx Γ (Kind.tensor s) → Expr Δ s) {t : Shape} :
  Expr Γ t → Expr Δ t
```

**The tangent of `e`**, given the tangents `T` of its variables, with `f` renaming its
variables into theirs. Loops, which are not differentiated, get `0`; `tangent_spec` is about
programs differentiable at their inputs (`DiffAt`), which have none.

#### `Axle.tangent_spec`

```lean
Axle.tangent_spec {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W]
  {Γ Δ : Ctx} (F : Family W Δ) (f : Rename Γ Δ) (dw : W)
  (T : {s : Shape} → Idx Γ (Kind.tensor s) → Expr Δ s) :
  (∀ {s : Shape} (y : Idx Γ (Kind.tensor s)),
      Expr.eval (F.E F.w0) (T y) = (F.D (f y)) dw) →
    ∀ {t : Shape} (e : Expr Γ t),
      DiffAt (Env.pull (fun {k} => f) (F.E F.w0)) e →
        TangentSpec F (fun {k} => f) dw (fun {s} => T) e
```

**The tangent computes the derivative along the direction**, along every family of
environments, for every program made of operations and shared values that are differentiable at
their inputs, given that the tangents of its variables are their derivatives.

#### `Axle.gradExpr`

```lean
Axle.gradExpr {Γ : Ctx} (s : Shape) (a : Expr Γ s)
  (b : Expr (Kind.tensor s :: Γ) []) : Expr Γ s
```

`∇ f a` compiled: `a` shared, and the backward pass of `f`'s expression `b`, in which the shared
`a` is the innermost variable, with every intermediate value shared (`Expr.anf`), simplified
(`Expr.simp`).

#### `Axle.gradExpr_eval`

```lean
Axle.gradExpr_eval {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s)
  (b : Expr (Kind.tensor s :: Γ) []) (hd : DiffAt (Expr.eval ρ a, ρ) b) :
  Expr.eval ρ (gradExpr s a b) =
    gradientOf (fun w => Expr.eval (w, ρ) b ()) (Expr.eval ρ a)
```

**`∇` compiled computes the gradient** of `b` in its innermost variable, at `a`, where `b`'s
operations are differentiable at their inputs.

#### `Axle.jvpExpr`

```lean
Axle.jvpExpr {Γ : Ctx} (s t : Shape) (a dv : Expr Γ s)
  (b : Expr (Kind.tensor s :: Γ) t) : Expr Γ t
```

`jvp f a dv` compiled: `a` shared, and the tangent of `f`'s expression `b`, in which the shared
`a` is the innermost variable, with every intermediate value shared (`Expr.anf`), along `dv`,
simplified (`Expr.simp`).

#### `Axle.jvpExpr_eval`

```lean
Axle.jvpExpr_eval {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s)
  (b : Expr (Kind.tensor s :: Γ) t) (hd : DiffAt (Expr.eval ρ a, ρ) b) :
  Expr.eval ρ (jvpExpr s t a dv b) =
    (fderiv ℝ (fun w => Expr.eval (w, ρ) b) (Expr.eval ρ a)) (Expr.eval ρ dv)
```

**`jvp` compiled computes the derivative** of `b` in its innermost variable, at `a`, along
`dv`, where `b`'s operations are differentiable at their inputs.

#### `Axle.SmoothAt`

```lean
Axle.SmoothAt {Γ : Ctx} (ρ : Env Γ) {t : Shape} (e : Expr Γ t) : Prop
```

**Every operation of `e` is smooth at its inputs**, in `ρ`: differentiable as `DiffAt` asks,
and `Real.sqrt x` at `x > 0`, so that `e`'s derivatives of every order are differentiable too.

#### `Axle.diffAt_back`

```lean
Axle.diffAt_back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ)
  (x : Idx Δ (Kind.tensor sx)) (ρ : Env Δ) {t : Shape} (e : Expr Γ t)
  (ct : Expr Δ t) :
  SmoothAt (Env.pull (fun {k} => f) ρ) e →
    DiffAt ρ ct → DiffAt ρ (back (fun {k} => f) x e ct)
```

**The backward pass of a smooth program is differentiable** at its inputs,
given a differentiable cotangent.

#### `Axle.diffAt_tangent`

```lean
Axle.diffAt_tangent {Γ Δ : Ctx} (f : Rename Γ Δ)
  (T : {s : Shape} → Idx Γ (Kind.tensor s) → Expr Δ s) (ρ : Env Δ)
  (hT : ∀ {s : Shape} (y : Idx Γ (Kind.tensor s)), DiffAt ρ (T y)) {t : Shape}
  (e : Expr Γ t) :
  SmoothAt (Env.pull (fun {k} => f) ρ) e →
    DiffAt ρ (tangent (fun {k} => f) (fun {s} => T) e)
```

**The tangent of a smooth program is differentiable** at its inputs, given
differentiable tangents of its variables.

#### `Axle.smoothAt_back`

```lean
Axle.smoothAt_back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ)
  (x : Idx Δ (Kind.tensor sx)) (ρ : Env Δ) {t : Shape} (e : Expr Γ t)
  (ct : Expr Δ t) :
  SmoothAt (Env.pull (fun {k} => f) ρ) e →
    SmoothAt ρ ct → SmoothAt ρ (back (fun {k} => f) x e ct)
```

**The backward pass of a smooth program is smooth** at
its inputs, given a smooth cotangent. So it can be differentiated again, and its
derivatives too, to every order.

#### `Axle.smoothAt_tangent`

```lean
Axle.smoothAt_tangent {Γ Δ : Ctx} (f : Rename Γ Δ)
  (T : {s : Shape} → Idx Γ (Kind.tensor s) → Expr Δ s) (ρ : Env Δ)
  (hT : ∀ {s : Shape} (y : Idx Γ (Kind.tensor s)), SmoothAt ρ (T y)) {t : Shape}
  (e : Expr Γ t) :
  SmoothAt (Env.pull (fun {k} => f) ρ) e →
    SmoothAt ρ (tangent (fun {k} => f) (fun {s} => T) e)
```

**The tangent of a smooth program is smooth** at its
inputs, given smooth tangents of its variables. So it can be differentiated
again, and its derivatives too, to every order.

#### `Axle.DiffAt`

```lean
Axle.DiffAt {Γ : Ctx} (ρ : Env Γ) {t : Shape} (e : Expr Γ t) : Prop
```

**Every operation of `e` is differentiable at its inputs**, in the environment `ρ`, as Mathlib
defines it (`DifferentiableAt`). Only entrywise functions can fail to be, `|x|`, `Real.sqrt x` and
`sign x` where `x = 0`, and `x / y` where `y = 0`. The others are differentiable everywhere.

#### `Axle.StableHLO.UnaryFn.differentiableAt_iff`

```lean
Axle.StableHLO.UnaryFn.differentiableAt_iff (f : UnaryFn) {y : ℝ} :
  DifferentiableAt ℝ f.eval y ↔
    f = UnaryFn.abs ∨ f = UnaryFn.sqrt ∨ f = UnaryFn.sign → y ≠ 0
```

**An entrywise function of one argument is differentiable** everywhere, except `|x|`,
`Real.sqrt x` and `sign x` at `0`.

#### `Axle.StableHLO.BinaryFn.differentiableAt_iff`

```lean
Axle.StableHLO.BinaryFn.differentiableAt_iff (f : BinaryFn) {a b : ℝ} :
  DifferentiableAt ℝ (fun p => f.eval p.1 p.2) (a, b) ↔
    f = BinaryFn.divide → b ≠ 0
```

**An entrywise function of two arguments is differentiable** everywhere, except `x / y` where
`y = 0`.

#### `Axle.StableHLO.Op.meaning`

```lean
Axle.StableHLO.Op.meaning {ins : List TensorType} {t : TensorType} :
  Op ins t → Vals ins → t.Val
```

**What an operation means**, its exact result on exact operands. Each clause is the
specification's description of the operation, read over the real numbers, and is reviewed against
its section, linked below.

* `constant` ([spec](https://openxla.org/stablehlo/spec#constant)) has every entry the literal `c`.
* `iota` ([spec](https://openxla.org/stablehlo/spec#iota)) has at each position its coordinate along `dim`, counting from zero.
* `unary` ([negate](https://openxla.org/stablehlo/spec#negate), [abs](https://openxla.org/stablehlo/spec#abs), [sqrt](https://openxla.org/stablehlo/spec#sqrt),
  [exponential](https://openxla.org/stablehlo/spec#exponential), [sign](https://openxla.org/stablehlo/spec#sign)) applies the function at each position.
* `binary` ([add](https://openxla.org/stablehlo/spec#add), [subtract](https://openxla.org/stablehlo/spec#subtract), [multiply](https://openxla.org/stablehlo/spec#multiply),
  [divide](https://openxla.org/stablehlo/spec#divide)) applies the function to the two entries at each position.
* `compare` ([spec](https://openxla.org/stablehlo/spec#compare)) says at each position whether the two entries compare as
  `comparison_direction` says.
* `select` ([spec](https://openxla.org/stablehlo/spec#select)) takes at each position the entry of `on_true` where `pred` is true
  and of `on_false` where it is false.
* `broadcast` ([spec](https://openxla.org/stablehlo/spec#broadcast_in_dim)) is `broadcast_in_dim` with `broadcast_dimensions` the
  trailing dimensions, so entry `[i, j]` of the result, for `i` in the new leading dimensions `s`,
  is entry `[j]` of the operand.
* `dotGeneral` ([spec](https://openxla.org/stablehlo/spec#dot_general)), with batch dimensions `b` leading in both operands and
  contracting dimensions `k`, has at `[p, i, j]` the sum over `l` of `x[p, i, l] · y[p, l, j]`,
  where with `lt` the operand `x` is read at `[p, l, i]`, and with `rt` the operand `y` at
  `[p, j, l]` (`Index.blocks`).
* `transpose` ([spec](https://openxla.org/stablehlo/spec#transpose)) is the permutation that keeps `b` and swaps the blocks `s` and
  `t`, so entry `[p, j, i]` of the result is entry `[p, i, j]` of the operand.
* `dynamicSlice` ([spec](https://openxla.org/stablehlo/spec#dynamic_slice)) is one slice along the leading dimension, at the start
  index clamped to `0, …, n - 1`, as the specification clamps start indices so that the slice fits.
* `reshape` ([spec](https://openxla.org/stablehlo/spec#reshape)) keeps the entries in row-major order, as the specification does.

### The assumptions

Axle's axioms, in `Axle/Trusted/Axioms.lean`, and what follows from them.

#### `Axle.StableHLO.exec`

```lean
opaque Axle.StableHLO.exec {ins out : List TensorType} (p : Prog ins out) :
  Vals ins → Vals out
```

What XLA computes, running the module Axle prints for `p` (`Prog.toModule`), as `Program.run`
does, on inputs of types `ins`, as results of types `out`, on exact values.

#### `Axle.StableHLO.spec.op`

```lean
opaque Axle.StableHLO.spec.op {ins : List TensorType} {t : TensorType} (o : Op ins t) :
  Vals ins → t.Val
```

What the StableHLO specification says the operation `o`, as Axle prints it (`Op.mlir`), computes
from operands of types `ins`, as a value of type `t`, on exact values.

#### `Axle.StableHLO.spec.module`

```lean
opaque Axle.StableHLO.spec.module {ins out : List TensorType} (p : Prog ins out) :
  Vals ins → Vals out
```

What the StableHLO specification says the module Axle prints for `p` (`Prog.toModule`) computes
from inputs of types `ins`, as results of types `out`, on exact values.

#### `Axle.StableHLO.spec_constant`

```lean
axiom Axle.StableHLO.spec_constant (t : TensorType) (c : t.elem.Lit) :
  spec.op (Op.constant t c) = (Op.constant t c).meaning
```

`stablehlo.constant`, as Axle prints it, is a tensor with every entry the literal `c`, read as an
exact value. For a float that is the literal itself. Axle prints the nearest float, and rounding to
it is outside the axioms like every other rounding ([specification](https://openxla.org/stablehlo/spec#constant)).

#### `Axle.StableHLO.spec_iota`

```lean
axiom Axle.StableHLO.spec_iota (s : Shape) (dim : Fin (List.length s)) :
  spec.op (Op.iota s dim) = (Op.iota s dim).meaning
```

`stablehlo.iota` along dimension `dim` is the `i32` tensor whose entry at each position is that
position's coordinate along `dim` ([specification](https://openxla.org/stablehlo/spec#iota)).

#### `Axle.StableHLO.spec_negate`

```lean
axiom Axle.StableHLO.spec_negate (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.negate ft s) =
    (Op.unary UnaryFn.negate ft s).meaning
```

`stablehlo.negate` computes `-x` at each position ([specification](https://openxla.org/stablehlo/spec#negate)).

#### `Axle.StableHLO.spec_abs`

```lean
axiom Axle.StableHLO.spec_abs (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.abs ft s) = (Op.unary UnaryFn.abs ft s).meaning
```

`stablehlo.abs` computes `|x|` at each position ([specification](https://openxla.org/stablehlo/spec#abs)).

#### `Axle.StableHLO.spec_sqrt`

```lean
axiom Axle.StableHLO.spec_sqrt (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.sqrt ft s) = (Op.unary UnaryFn.sqrt ft s).meaning
```

`stablehlo.sqrt` computes `√x` at each position, for `x ≥ 0`. Where `x < 0` the specification
says NaN and the model says `0`, and Axle's theorems say nothing about such inputs
([specification](https://openxla.org/stablehlo/spec#sqrt)).

#### `Axle.StableHLO.spec_exponential`

```lean
axiom Axle.StableHLO.spec_exponential (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.exponential ft s) =
    (Op.unary UnaryFn.exponential ft s).meaning
```

`stablehlo.exponential` computes `exp x` at each position
([specification](https://openxla.org/stablehlo/spec#exponential)).

#### `Axle.StableHLO.spec_sign`

```lean
axiom Axle.StableHLO.spec_sign (ft : FloatType) (s : Shape) :
  spec.op (Op.unary UnaryFn.sign ft s) = (Op.unary UnaryFn.sign ft s).meaning
```

`stablehlo.sign` computes `-1`, `0` or `1` at each position, as `x` is negative, zero or positive
([specification](https://openxla.org/stablehlo/spec#sign)).

#### `Axle.StableHLO.spec_add`

```lean
axiom Axle.StableHLO.spec_add (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.add ft s) = (Op.binary BinaryFn.add ft s).meaning
```

`stablehlo.add` computes `x + y` at each position ([specification](https://openxla.org/stablehlo/spec#add)).

#### `Axle.StableHLO.spec_subtract`

```lean
axiom Axle.StableHLO.spec_subtract (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.subtract ft s) =
    (Op.binary BinaryFn.subtract ft s).meaning
```

`stablehlo.subtract` computes `x - y` at each position
([specification](https://openxla.org/stablehlo/spec#subtract)).

#### `Axle.StableHLO.spec_multiply`

```lean
axiom Axle.StableHLO.spec_multiply (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.multiply ft s) =
    (Op.binary BinaryFn.multiply ft s).meaning
```

`stablehlo.multiply` computes `x · y` at each position
([specification](https://openxla.org/stablehlo/spec#multiply)).

#### `Axle.StableHLO.spec_divide`

```lean
axiom Axle.StableHLO.spec_divide (ft : FloatType) (s : Shape) :
  spec.op (Op.binary BinaryFn.divide ft s) =
    (Op.binary BinaryFn.divide ft s).meaning
```

`stablehlo.divide` computes `x / y` at each position, for `y ≠ 0`. Where `y = 0` the
specification says infinity or NaN and the model says `0`, and Axle's theorems say nothing about
such inputs ([specification](https://openxla.org/stablehlo/spec#divide)).

#### `Axle.StableHLO.spec_compare_eq`

```lean
axiom Axle.StableHLO.spec_compare_eq (t : TensorType) :
  spec.op (Op.compare CompareDir.eq t) = (Op.compare CompareDir.eq t).meaning
```

`stablehlo.compare` with `EQ` computes, at each position, whether `x = y`
([specification](https://openxla.org/stablehlo/spec#compare)).

#### `Axle.StableHLO.spec_select`

```lean
axiom Axle.StableHLO.spec_select (t : TensorType) :
  spec.op (Op.select t) = (Op.select t).meaning
```

`stablehlo.select` computes, at each position, `y` where the predicate `p` is true and `z` where
it is false ([specification](https://openxla.org/stablehlo/spec#select)).

#### `Axle.StableHLO.spec_broadcast`

```lean
axiom Axle.StableHLO.spec_broadcast (e : ElemType) (s t : Shape) :
  spec.op (Op.broadcast e s t) = (Op.broadcast e s t).meaning
```

`stablehlo.broadcast_in_dim` onto new leading dimensions `s` repeats a tensor of shape `t`. Entry
`[i, j]` of the result, for positions `i` of `s` and `j` of `t`, is entry `[j]` of the operand
([specification](https://openxla.org/stablehlo/spec#broadcast_in_dim)).

#### `Axle.StableHLO.spec_dotGeneral`

```lean
axiom Axle.StableHLO.spec_dotGeneral (ft : FloatType) (b m k n : Shape)
  (lt rt : Bool) :
  spec.op (Op.dotGeneral ft b m k n lt rt) =
    (Op.dotGeneral ft b m k n lt rt).meaning
```

`stablehlo.dot_general` with batch dimensions `b` and contracting dimensions `k` computes, for each
batch position `p`, position `i` of `m` and position `j` of `n`, the sum over positions `l` of
`k` of `x[p, i, l] · y[p, l, j]`, where with `lt` the operand `x` holds its contracting dimensions
before its free ones, and is read at `[p, l, i]`, and with `rt` the operand `y` holds them after,
and is read at `[p, j, l]` ([specification](https://openxla.org/stablehlo/spec#dot_general)).

#### `Axle.StableHLO.spec_transpose`

```lean
axiom Axle.StableHLO.spec_transpose (e : ElemType) (b s t : Shape) :
  spec.op (Op.transpose e b s t) = (Op.transpose e b s t).meaning
```

`stablehlo.transpose` keeping the leading dimensions `b` and swapping blocks `s` and `t` computes
the tensor whose entry `[p, j, i]`, for positions `p` of `b`, `j` of `t` and `i` of `s`, is entry
`[p, i, j]` of the operand ([specification](https://openxla.org/stablehlo/spec#transpose)).

#### `Axle.StableHLO.spec_dynamicSlice`

```lean
axiom Axle.StableHLO.spec_dynamicSlice (e : ElemType) (n : ℕ) (s : Shape) :
  spec.op (Op.dynamicSlice e n s) = (Op.dynamicSlice e n s).meaning
```

`stablehlo.dynamic_slice` of one entry along the leading dimension, at an `i32` start `k`, computes
the slice `x[c]`, where `c` is `k` clamped to `0, …, n - 1`
([specification](https://openxla.org/stablehlo/spec#dynamic_slice)).

#### `Axle.StableHLO.spec_reshape`

```lean
axiom Axle.StableHLO.spec_reshape (t : TensorType) (s : Shape)
  (h : t.shape.size = s.size) :
  spec.op (Op.reshape t s h) = (Op.reshape t s h).meaning
```

`stablehlo.reshape` computes a tensor of shape `s` with the same entries in row-major order. Entry
number `q` of the result, counting in row-major order, is entry number `q` of the operand
([specification](https://openxla.org/stablehlo/spec#reshape)).

#### `Axle.StableHLO.spec_module`

```lean
axiom Axle.StableHLO.spec_module {ins out : List TensorType} (p : Prog ins out) :
  spec.module p = Prog.meaningWith (fun {ins} {t} o => spec.op o) p
```

A module Axle prints computes what the specification says its `func.func @main` does. It applies
each operation in order, names each value once and uses it later, runs the body of each
`stablehlo.while` while its `i32` counter, from `0`, is below its bound, and gives its results with
`return`. In Lean, that is the program's meaning with each operation meaning what the specification
says it computes ([specification](https://openxla.org/stablehlo/spec#programs)).

#### `Axle.StableHLO.xla_implements_spec`

```lean
axiom Axle.StableHLO.xla_implements_spec {ins out : List TensorType}
  (p : Prog ins out) : exec p = spec.module p
```

XLA, running a module Axle prints, computes what the StableHLO specification says it computes,
on exact values. This is the one claim about XLA rather than about Axle, that XLA implements the
specification. That it does so in `f32` or `f64`, rounding each operation, is outside the axioms.

#### `Axle.StableHLO.xla_computes`

```lean
Axle.StableHLO.xla_computes {ins out : List TensorType} (p : Prog ins out) :
  exec p = p.meaning
```

**XLA computes what a program means.** Running the StableHLO Axle prints for a program computes,
on exact values, the program's meaning.
