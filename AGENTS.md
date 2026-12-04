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

# The documentation

The documentation, as published at https://frisbro303.github.io/axle/.

## Overview

Axle compiles ordinary Mathlib functions for [OpenXLA](https://openxla.org), the compiler
behind JAX, and Lean's kernel checks that what runs is the function you wrote.

```lean
@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[axle] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`descend.run` runs on XLA. `loss_nonneg` is a Mathlib theorem about `loss` as written, and holds for
what XLA computes, up to rounding. Running needs no proofs.

How it works fits in a sentence. Each StableHLO operation Axle uses is a Mathlib definition, such as
`matmul`, Mathlib's matrix product. `@[axle]` writes your function in terms of them, and Lean's
kernel checks that the result is your function. That each of these definitions runs on XLA as the
operation it names is the one thing Axle assumes.

- [Installation](https://frisbro303.github.io/axle/install.html) and the [quickstart](https://frisbro303.github.io/axle/quickstart.html) get you started.
- [Writing functions](https://frisbro303.github.io/axle/functions.html) lists everything `@[axle]` compiles.
- [Trust](https://frisbro303.github.io/axle/trust.html) explains why what runs is what you wrote, exactly what is assumed, and
  where floats differ from real numbers.
- [Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants.html) lists what the build checks.
- The [reference](https://frisbro303.github.io/axle/reference.html) documents every definition you use.

For coding agents, [`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md) is the
complete guide for agents.

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions, and
that gradients can be computed by rewriting them. Like [JAX](https://github.com/jax-ml/jax), it
reaches hardware through PJRT.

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

How far the columns of a 4 × 3 matrix are from orthonormal, as a function marked `@[axle]`.

```lean
@[axle] def defect (X : ℝ^[4, 3]) : ℝ :=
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

The theorem holds for what XLA computes, up to rounding. `defect.hlo_eq` says that `defect.hlo`,
the term of StableHLO's operations that runs, is `defect`.

## Writing functions

`@[axle] def f … := …` declares the Mathlib function `f` and compiles it. Sizes must be numbers,
since XLA compiles for fixed sizes. Alongside `f`, `@[axle]` declares the following.

| Declaration | What it is |
|---|---|
| `f.run` | `f` on XLA, from `Tensor`s to a `Tensor`, in `IO` |
| `f.hlo` | `f` written with StableHLO's operations, each a Mathlib definition |
| `f.hlo_eq` | `f.hlo = f`, checked by Lean's kernel |
| `f.stablehlo` | the StableHLO `f.run` runs, `f.hlo` printed, in each float type |

`f.run` computes in `f32`, or in `f64` for `f64` tensors or with `f.run (ft := .f64)`. XLA compiles
its StableHLO on the first call.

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
| `A * B`, `A * x`, `A *ᵥ x`, `Aᵀ`, `1` | matrix product, matrix times vector, transpose, identity |
| `c • x` | a number times a tensor |
| `⟪x, y⟫`, `x ⬝ᵥ y`, `‖x‖₂²` | dot product, squared length |
| `Real.exp x`, `Real.sqrt x`, `\|x\|`, `x ^ n` | entrywise functions, for `n` a number at least `2` |
| `2`, `0.5`, `0` | numerals, exact rationals |
| `⊞ i j => e`, `fun i j => e` | the tensor with entries `e` |
| `⊞ b => A b * B b`, `⊞ b => (A b)ᵀ`, `⊞ b => ⟪x b, y b⟫` | one batched operation for all `b` |
| `x i`, `A[i, j]`, `T[i, j, k]` | entries, at the indices of an enclosing `⊞` or `∑` |
| `∑ i, e` | a sum over `Fin n` |
| `let y := v; e` | `v` computed once |
| `∇ f x` | the gradient of `f` at `x`, for `x` a number, a vector or a matrix |
| your own definitions | compiled where they are used |

Indices can be read in any order, each at most once. Inside `⊞ i j k => …`, `T[k, i, j]`, `M[i, k]`
and `v j` all work, as transposes and repeats of `T`, `M` and `v`. `v (i + 1)`, `M[i, i]` and
`v 0` do not.

The body of `⊞` can itself be a tensor. A product, a matrix times a vector, a transpose or a dot
product of tensors that depend on the index of `⊞` is one batched operation over it, so
`⊞ b => A b * B b` is a single `dot_general`, not one per `b`.

### Gradients

`∇ f x` is the gradient of `f` at `x`, defined from Mathlib's derivative: its dot product with each
direction `v` is `fderiv ℝ f x v` (`dot_nabla`). On vectors that makes it
`fun j => fderiv ℝ f x (Pi.single j 1)` (`nabla_vector`). Where `f` has no derivative, it is `0`.
`x` can be a vector or a matrix, so `∇ (fun W => ‖W * x - y‖₂²) W` is the gradient of a loss with
respect to weights `W`.

`@[axle]` computes `∇` by reverse-mode differentiation, written in Mathlib. It replaces `∇ f x` with
a term built from `f`, operation by operation, with one rule for each, such as `rev_mul` for a
product of matrices, each a theorem proven from Mathlib's derivatives. The rules combine into a proof
that the term is `∇ f x`, which Lean's kernel checks with the rest of `f.hlo_eq`. The term is then
compiled like any other.

```lean
@[axle] def gradExp (x : ℝ^[3]) : ℝ^[3] := ∇ (fun x => ∑ i, Real.exp (x i)) x
```

Every operation is differentiable everywhere, except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. For each of those inside `∇`, `@[axle]` needs a proof that `x`, or `y`, is
not zero, and tries `positivity`. It proves this for `Real.sqrt (‖x‖₂² + 1)` and
`Real.exp a / (1 + Real.exp a)`. Otherwise the declaration fails, showing the goal.

```lean
@[axle] def gradNorm (x : ℝ^[2]) : ℝ^[2] := ∇ (fun x => Real.sqrt (‖x‖₂² + 1)) x
```

A gradient can itself be differentiated, so a Hessian times a vector is
`∇ (fun x => ⟪∇ f x, v⟫) x`, and derivatives nest to any depth. The inner `∇` is replaced first, by
an ordinary term, and the rules prove that term differentiable as they build it, so the outer `∇`
differentiates it like any other function. Its divisions and square roots need the same proofs that
they are not zero, which `positivity` gives for `Real.sqrt (‖x‖₂² + 1)`.

```lean
@[axle] def hvp (x v : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ⟪∇ (fun x => ∑ i, Real.exp (x i)) x, v⟫) x
```

This is how the gradient is guaranteed. Where an operation can meet a point at which it has no
derivative, there is no gradient to guarantee, and other frameworks return some value there without
saying so. Axle asks for the function to be differentiable as written instead. For an L1 loss
`∑ i, |r i|`, the smooth `∑ i, Real.sqrt (r i ^ 2 + ε)` is differentiable everywhere.

### Errors

`@[axle]` fails at the declaration, naming the part it cannot compile and pointing to this page.
`f` itself is still declared, as an ordinary Mathlib definition.

The other error `@[axle]` can give says that the term it built is not your function. That is a bug in
Axle, not in your definition. Please report it.

### Limitations

- Sizes must be numbers.
- Loops, derivatives along a direction, and functions with several results are not compiled yet.
- `x ^ n` is `n - 1` multiplications, for `n` a number. Real exponents, `x ^ (r : ℝ)`, are not
  compiled.
- Inside `∇`, `positivity` must prove that every `|x|`, `Real.sqrt x` and divisor is not zero.
- A gradient that reads entries, such as `∑ i, Real.exp (x i)`, sends each entry's cotangent back
  as a one-hot tensor, and the gradient pass sums them before they reach the variable, so that
  none is computed. Where it cannot, the sum is computed with a table of ones and zeros, `n × n`
  for a vector of size `n`.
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
| `Axle/Compile` | Notation, gradients and their rules, reading a function as primitives, and `@[axle]`. |
| `Axle/Tensor.lean` | Making and reading tensors. |
| `Axle/Trusted/Runtime` | Running StableHLO on XLA through PJRT, and its C bridge. |
| `Axle/Trusted/Lower.lean` | Printing a term of primitives as StableHLO. |
| `Axle/Trusted/Primitives.lean` | StableHLO's operations as Mathlib definitions. |

Only the runtime may step outside Lean's logic, to call into C. Nothing declares an axiom or an
opaque constant. No trusted layer depends on `Axle/Compile`.

### Primitives

A tensor of shape `[d₀, d₁, …]` is Mathlib's `Fin d₀ → Fin d₁ → … → ℝ` (`View`), so a vector is
`Fin n → ℝ` and a matrix `Fin m → Fin n → ℝ`, which is what Mathlib's `Matrix` is. Each StableHLO
operation Axle uses is a definition on these types (`Axle/Trusted/Primitives.lean`): `add` adds
entry by entry, `matmul` is Mathlib's matrix product, `dot` is `dotProduct`, `reduce` sums over a
dimension. Operations on whole tensors take leading batch dimensions, as StableHLO's
`dot_general` does, so that a product of matrices for every `b` is one operation.

There is no other representation of a program. A program is a Lean term built from these
definitions, and `Axle/Trusted/Lower.lean` prints it as StableHLO, one operation for each
application of a primitive, computing equal terms once. A product of a transposed matrix is one
`dot_general` that contracts the matrix along its other dimension, so the matrix is not copied.

### Reading

Lean elaborates a definition into a term built from Mathlib's functions. `@[axle]` reads it
(`Axle/Compile/Read.lean`) as a term built from the primitives, `f.hlo`, such that
`f.hlo = f` holds by definition: `x + y` on vectors becomes `add`, `X * w` becomes `mulVec`, and
`∑ i, x i` becomes `reduce`. Lean's kernel checks the equation, `f.hlo_eq`, when you declare the
function, so reading is not trusted. Your own definitions are unfolded where they are used.

`⊞ i => …` and `∑ i, …` are read by batching. Their body is read once, for every `i` at once, as a
tensor with a leading dimension for `i`. In it, `x i` is `x` itself, `A[j, i]` is `Aᵀ`, a term that
does not read `i` is computed once and broadcast, and a product of matrices that read `i` is one
batched product.

### Gradients

Before reading, each `∇ f x` is replaced with a term that computes it (`Axle/Compile/Derive.lean`).
`HasRev h x A` says that `A` is the backward step of `h` at `x`: `A ct acc` adds to `acc` the
transpose of `h`'s derivative at `x`, applied to the cotangent `ct`. There is one rule per operation
(`Axle/Compile/Gradient.lean`), such as `rev_add`, whose backward step runs `g`'s after `f`'s, and
each is proven from Mathlib's derivatives. Applying them to the body of `f` gives its backward step
and the proof that it is one, and `HasRev.nabla` says the gradient is the backward step from the
cotangent `1`. The equation `∇ f x = …` this proves is part of `f.hlo_eq`.

The backward step of an entry `x i` sends back the cotangent at `i` and `0` elsewhere
(`rev_apply`), and the backward step of `⊞ i => …` or `∑ i, …` sums these over `i`. A backward
step is linear in its cotangent, so the sum can be taken first. The gradient pass moves it inward,
by Mathlib's lemmas such as `Matrix.mulVec_sum` and `Finset.sum_mul`, until it reaches the one-hot
cotangents, where `∑ i, 1 j i • c i = c j` (`sum_one_smul`). The gradient of a layer `⊞ i => φ (z i)`
is then `ct i · φ' (z i)` at each `i`, as in backpropagation. Sums of tensors are written entry by
entry, as the reader reads them, and additions of `0` and multiplications by `1` are removed.

Each `∇` is replaced innermost first, so a gradient of a gradient differentiates an ordinary term.
A rule proves its term differentiable as part of proving its backward step, so nothing more is
needed for derivatives of any order.

## Trust

Your function is written with StableHLO's operations, and that term XLA runs. Both compute a
function on exact real values, and Lean's kernel checks that it is the same function.



- **Reading**, proven per function. `@[axle]` writes your function as `f.hlo`, a term built from the
  primitives, Mathlib definitions of StableHLO's operations. `f.hlo_eq : f.hlo = f` is checked by
  Lean's kernel when you declare the function. Each `∇` in it is replaced by a term built with the
  rules of reverse-mode differentiation, each proven from Mathlib's derivatives, and the proof that
  the term is the gradient is part of `f.hlo_eq`. [Reading](https://frisbro303.github.io/axle/architecture.html#reading) explains how
  it works.
- **Printing and running**, assumed. Each primitive prints as the StableHLO operation it names
  (`Axle/Trusted/Lower.lean`), and XLA computes that operation as the specification says, on exact
  values.

`#print axioms f.hlo_eq` lists only Lean's `propext`, `Classical.choice` and `Quot.sound`. Axle
declares no axioms and no opaque constants. What it assumes is about the printer and XLA, outside
Lean's logic, so were it false, `f.hlo_eq` would still hold and Lean would stay consistent. Only the
claim that `f.run` computes `f.hlo` would fail.

### The assumption

What Axle assumes is that each primitive runs on XLA as the StableHLO operation its docstring names,
which computes the primitive's definition. A reviewer compares each definition below with its
section of the [StableHLO specification](https://openxla.org/stablehlo/spec), and the printer
(`Axle/Trusted/Lower.lean`) with the operation's syntax.

The assumption is also tested. `Tests/Run.lean` runs functions that together use every primitive on
XLA and checks their results, and the build fails if a primitive is in none of them.
`Tests/Ops.lean` shows the StableHLO printed for each of those functions, and checks that it is the
lowering of `f.hlo`.

Here is `f.stablehlo` for `‖X * w - y‖₂²`.

```
func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %1 = stablehlo.subtract %0, %arg2 : tensor<3xf32>
  %2 = stablehlo.dot_general %1, %1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %2 : tensor<f32>
}
```

These are the primitives, as written in `Axle/Trusted/Primitives.lean`.


`stablehlo.constant`: every entry the numeral `c`.

```lean
def constant (s : Shape) (c : ℝ) : View s := fill c s
```

`stablehlo.constant`: the identity matrix.

```lean
def eye (n : Nat) : View [n, n] := (1 : Matrix (Fin n) (Fin n) ℝ)
```

`stablehlo.negate`.

```lean
def negate (s : Shape) (x : View s) : View s := map (fun a => -a) s x
```

`stablehlo.exponential`.

```lean
noncomputable def exponential (s : Shape) (x : View s) : View s := map Real.exp s x
```

`stablehlo.sqrt`.

```lean
noncomputable def sqrt (s : Shape) (x : View s) : View s := map Real.sqrt s x
```

`stablehlo.abs`.

```lean
def abs (s : Shape) (x : View s) : View s := map (fun a => |a|) s x
```

`stablehlo.multiply` of a tensor with itself.

```lean
def square (s : Shape) (x : View s) : View s := map (fun a => a ^ 2) s x
```

`stablehlo.add`.

```lean
def add (s : Shape) (x y : View s) : View s := zip (· + ·) s x y
```

`stablehlo.subtract`.

```lean
def subtract (s : Shape) (x y : View s) : View s := zip (· - ·) s x y
```

`stablehlo.multiply`.

```lean
def multiply (s : Shape) (x y : View s) : View s := zip (· * ·) s x y
```

`stablehlo.divide`.

```lean
noncomputable def divide (s : Shape) (x y : View s) : View s := zip (· / ·) s x y
```

`stablehlo.broadcast_in_dim`: a new dimension `n` after the batch dimensions `q`.

```lean
def broadcast (q : Shape) (n : Nat) (s : Shape) : View (q ++ s) → View (q ++ n :: s) :=
  lift1 q fun x _ => x
```

`stablehlo.transpose`: the two dimensions after the batch dimensions `q` swapped.

```lean
def transpose (q : Shape) (m n : Nat) (s : Shape) : View (q ++ m :: n :: s) → View (q ++ n :: m :: s) :=
  lift1 q fun x j i => x i j
```

`stablehlo.dot_general` with a vector of ones: the sum over the dimension after the batch
dimensions `q`.

```lean
noncomputable def reduce (q : Shape) (n : Nat) (s : Shape) : View (q ++ n :: s) → View (q ++ s) :=
  lift1 q (sumN n s)
```

`stablehlo.dot_general`, batched over `q`: the dot product of two vectors.

```lean
noncomputable def dot (q : Shape) (k : Nat) : View (q ++ [k]) → View (q ++ [k]) → View (q ++ []) :=
  lift2 q fun x y => dotProduct x y
```

`stablehlo.dot_general`, batched over `q`: a matrix times a vector.

```lean
noncomputable def mulVec (q : Shape) (m k : Nat) :
    View (q ++ [m, k]) → View (q ++ [k]) → View (q ++ [m]) :=
  lift2 q fun (A : Matrix (Fin m) (Fin k) ℝ) x => A.mulVec x
```

`stablehlo.dot_general`, batched over `q`: the product of two matrices.

```lean
noncomputable def matmul (q : Shape) (m k n : Nat) :
    View (q ++ [m, k]) → View (q ++ [k, n]) → View (q ++ [m, n]) :=
  lift2 q fun (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin k) (Fin n) ℝ) => A * B
```

They are built from these definitions.

**A tensor of shape `s`**, in Mathlib's types: `ℝ`, `Fin n → ℝ`, `Fin m → Fin n → ℝ`, …

```lean
@[reducible] def View : Shape → Type
  | [] => ℝ
  | n :: s => Fin n → View s
```

`f` at every entry.

```lean
def map (f : ℝ → ℝ) : (s : Shape) → View s → View s
  | [], x => f x
  | _ :: s, x => fun i => map f s (x i)
```

`f` at every entry, of two tensors.

```lean
def zip (f : ℝ → ℝ → ℝ) : (s : Shape) → View s → View s → View s
  | [], x, y => f x y
  | _ :: s, x, y => fun i => zip f s (x i) (y i)
```

`f` at every position of the leading dimensions `q`.

```lean
def lift1 {s t : Shape} : (q : Shape) → (View s → View t) → View (q ++ s) → View (q ++ t)
  | [], f => f
  | _ :: q, f => fun x i => lift1 q f (x i)
```

`f` at every position of the leading dimensions `q`, of two tensors.

```lean
def lift2 {s t u : Shape} : (q : Shape) → (View s → View t → View u) → View (q ++ s) →
    View (q ++ t) → View (q ++ u)
  | [], f => f
  | _ :: q, f => fun x y i => lift2 q f (x i) (y i)
```

The sum of `n` tensors, entry by entry.

```lean
noncomputable def sumN (n : Nat) : (s : Shape) → (Fin n → View s) → View s
  | [], x => ∑ i, x i
  | _ :: s, x => fun j => sumN n s fun i => x i j
```

Every entry `c`.

```lean
def fill (c : ℝ) : (s : Shape) → View s
  | [] => c
  | _ :: s => fun _ => fill c s
```


### Floats, and other things outside the assumption

The assumption is that every operation is exact. That is an idealization. Read literally, it is false
for floats, since in `f32` `10⁸ + 1` is `10⁸`. What it establishes is that XLA runs the right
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

`Axle/Trusted/` holds what the assumption is about: the primitives, the printer and the runtime.
Each file says what is trusted about it, and the StableHLO printed for every primitive is shown in
a golden test. [Invariants](https://frisbro303.github.io/axle/invariants.html) lists every check.

## Invariants and AI-assisted work

Axle welcomes code written with AI. The contributor is responsible for it and must understand it.
The codebase's correctness is helped by the invariants below, which the build and CI enforce. A
check is never edited to make it pass. A change to one is declared with `Checks:`.

| Invariant | Checked by | When |
|---|---|---|
| Every declaration depends only on `propext`, `Classical.choice` and `Quot.sound`, and so does every theorem `@[axle]` declares in the tests. Axle declares no axioms. | `Tests/Trust.lean`, `Tests/Statements.lean` | build |
| No `unsafe`, `opaque` (so no `partial`), `@[extern]` or `@[implemented_by]` outside `Axle/Trusted/Runtime/`. | `Tests/Trust.lean`, `Tests/Hygiene.lean` | build |
| Every primitive is run. Functions that together use every primitive run on XLA with their results checked, and the build fails if a primitive is in none of them. | `Tests/Run.lean` | build |
| Nothing skips checking. There is no `debug.skipKernelTC`, `maxHeartbeats`, disabled linter, `@[nolint]` or `#exit`. These leave no trace in the environment, so the source is read. | `Tests/Hygiene.lean` | build |
| Lean's kernel accepts every module, replayed from scratch. | `leanchecker` | CI |
| The statements of the guarantees are pinned. They are the theorem `@[axle]` declares, `f.hlo_eq : f.hlo = f`, and what `∇` is: `dot_nabla`, with the dot products `dot_real`, `dot_pi` and `dot_matrix` that determine it, and `nabla_vector`. A failing proof is fixed, never its statement weakened. | `Tests/Statements.lean` | build |
| The trusted base is exactly `Axle/Trusted/`, and no trusted layer depends on the rest. | `Tests/Architecture.lean` | build |
| Each trusted file says what is trusted about it. | `Tests/Trust.lean` | build |
| The StableHLO printed for every primitive is shown in a golden test, and is the lowering of the term `f.hlo_eq` is about. | `Tests/Ops.lean` | build |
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
| add a primitive nothing runs | the coverage check of `Tests/Run.lean` fails |
| break the layering, or leave a definition undocumented | the architecture or documentation check fails |
| write a test with side effects | the source scan, or CI's check of the working tree, fails |

Agents read the same rules in
[`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md).

## Performance

Axle, NumPy and JAX on the same 7 programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `62203cfee3ef` (2026-12-04), with NumPy 2.5.5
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
| 512 × 512 matrix product | 0.174 | 0.203 | 0.196 | yes |
| 2048 × 2048 matrix times a vector | 0.101 | 0.103 | 0.088 | yes |
| `defect` of a 1024 × 256 matrix | 0.109 | 0.180 | 0.167 | yes |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.598 | 0.213 | 0.210 | yes |
| gradient of a least-squares loss, 1024 × 256 | 0.024 | 0.046 | 0.035 | yes |
| gradient of a two-layer network, 256 × 64 | 0.037 | 0.057 | 0.047 | yes |
| gradient of eight layers with shared weights, 64 × 64 | 0.044 | 0.019 | 0.014 | yes |

### The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

| Program | JAX (ms) | Axle (ms) |
|---|---|---|
| 512 × 512 matrix product | 15.692 | 12.202 |
| 2048 × 2048 matrix times a vector | 8.786 | 8.426 |
| `defect` of a 1024 × 256 matrix | 11.740 | 17.821 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 4.879 | 3.332 |
| gradient of a least-squares loss, 1024 × 256 | 15.853 | 13.790 |
| gradient of a two-layer network, 256 × 64 | 18.655 | 14.111 |
| gradient of eight layers with shared weights, 64 × 64 | 39.625 | 30.717 |

## Reference

Everything you use, generated from Axle's docstrings. What `@[axle] def f` declares is in
[writing functions](https://frisbro303.github.io/axle/functions.html).

### Declaring functions

A numerical function is a Mathlib definition marked `@[axle]`.

#### `@[axle] def f (x : ℝ^[n]) … : … := …`

`@[axle]` compiles a function of real numbers, vectors and matrices for XLA.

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

### Gradients

What `∇` is, from Mathlib's derivative, and the dot products that determine it.

#### `Axle.nabla`

```lean
Axle.nabla {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  (f : W → ℝ) (x : W) : W
```

`∇ f x` is the gradient of `f` at `x`: the tensor whose dot product with each `v` is the
derivative of `f` along `v`. Where `f` is not differentiable, Mathlib's derivative, and so the
gradient, is `0`.

#### `Axle.dot_nabla`

```lean
Axle.dot_nabla {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  (f : W → ℝ) (x v : W) : Dot.dot v (∇ f x) = (fderiv ℝ f x) v
```

**What `∇` is**: its dot product with each `v` is the derivative of `f` along `v`. With the dot
products of `dot_real` and `dot_pi`, this determines it (`Dot.ext`).

#### `Axle.nabla_vector`

```lean
Axle.nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) :
  ∇ f x = fun j => (fderiv ℝ f x) (Pi.single j 1)
```

On vectors, `∇ f x` at `j` is the derivative of `f` along the unit vector `j`.

#### `Axle.Dot`

```lean
Axle.Dot (E : Type) [NormedAddCommGroup E] [NormedSpace ℝ E] : Type
```

**A dot product** of tensors, with which gradients are tensors: bilinear, symmetric and
nondegenerate, so that each linear functional `L` is `⟪·, riesz L⟫`.

#### `Axle.dot_real`

```lean
Axle.dot_real (a b : ℝ) : Dot.dot a b = a * b
```

The dot product of numbers is their product.

#### `Axle.dot_pi`

```lean
Axle.dot_pi {n : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E]
  (a b : Fin n → E) : Dot.dot a b = ∑ i, Dot.dot (a i) (b i)
```

The dot product of vectors, and of tensors of higher rank, is the sum of the dot products of
their entries.

#### `Axle.dot_matrix`

```lean
Axle.dot_matrix {m n : ℕ} (a b : Matrix (Fin m) (Fin n) ℝ) :
  Dot.dot a b = ∑ i, Dot.dot (a i) (b i)
```

The dot product of matrices is the sum of the dot products of their rows.

#### `Axle.Dot.dot_add_right`

```lean
Axle.Dot.dot_add_right {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] (a b c : E) : Dot.dot a (b + c) = Dot.dot a b + Dot.dot a c
```

The dot product is additive on the right.

#### `Axle.Dot.dot_smul_right`

```lean
Axle.Dot.dot_smul_right {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] (r : ℝ) (a b : E) : Dot.dot a (r • b) = r * Dot.dot a b
```

The dot product is homogeneous on the right.

#### `Axle.Dot.dot_zero_left`

```lean
Axle.Dot.dot_zero_left {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] (b : E) : Dot.dot 0 b = 0
```

The dot product with `0` on the left is `0`.

#### `Axle.Dot.dot_zero_right`

```lean
Axle.Dot.dot_zero_right {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] (a : E) : Dot.dot a 0 = 0
```

The dot product with `0` on the right is `0`.

#### `Axle.Dot.dot_neg_right`

```lean
Axle.Dot.dot_neg_right {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] (a b : E) : Dot.dot a (-b) = -Dot.dot a b
```

The dot product with a negation on the right.

#### `Axle.Dot.dot_sum_right`

```lean
Axle.Dot.dot_sum_right {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]
  [Dot E] {ι : Type} (s : Finset ι) (a : E) (g : ι → E) :
  Dot.dot a (∑ i ∈ s, g i) = ∑ i ∈ s, Dot.dot a (g i)
```

The dot product with a sum on the right.

### How gradients are computed

`@[axle]` computes `∇ f x` as the backward step of `f` from the cotangent `1`, built with one rule per operation, each proven from Mathlib's derivatives.

#### `Axle.HasRev`

```lean
Axle.HasRev {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] (h : W → E) (x : W)
  (A : E → W → W) : Prop
```

**`A` is the backward step of `h` at `x`**: `h` has a derivative `L` at `x`, and `A ct acc` is
`acc` plus the transpose of `L` applied to `ct`.

#### `Axle.HasRev.nabla`

```lean
Axle.HasRev.nabla {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (h : HasRev f x A) : ∇ f x = A 1 0
```

**The gradient is the backward step from `1`.**

#### `Axle.rev_id`

```lean
Axle.rev_id {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  (x : W) : HasRev (fun w => w) x fun ct acc => acc + ct
```

The backward step of the variable adds the cotangent.

#### `Axle.rev_const`

```lean
Axle.rev_const {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] (c : E) (x : W) :
  HasRev (fun x => c) x fun x acc => acc
```

The backward step of a constant adds nothing.

#### `Axle.rev_add`

```lean
Axle.rev_add {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {f g : W → E} {x : W}
  {A B : E → W → W} (hf : HasRev f x A) (hg : HasRev g x B) :
  HasRev (fun w => f w + g w) x fun ct acc => B ct (A ct acc)
```

The backward step of `f + g` is that of `g` after that of `f`, each with the same cotangent.

#### `Axle.rev_sub`

```lean
Axle.rev_sub {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {f g : W → E} {x : W}
  {A B : E → W → W} (hf : HasRev f x A) (hg : HasRev g x B) :
  HasRev (fun w => f w - g w) x fun ct acc => B (-ct) (A ct acc)
```

The backward step of `f - g`: `f`'s with the cotangent, `g`'s with its negation.

#### `Axle.rev_neg`

```lean
Axle.rev_neg {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {f : W → E} {x : W}
  {A : E → W → W} (hf : HasRev f x A) :
  HasRev (fun w => -f w) x fun ct acc => A (-ct) acc
```

The backward step of `-f` is `f`'s with the cotangent negated.

#### `Axle.rev_smul`

```lean
Axle.rev_smul {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {c : W → ℝ} {f : W → E}
  {x : W} {A : ℝ → W → W} {B : E → W → W} (hc : HasRev c x A)
  (hf : HasRev f x B) :
  HasRev (fun w => c w • f w) x fun ct acc =>
    B (c x • ct) (A (Dot.dot (f x) ct) acc)
```

The backward step of `c • f`: `c`'s with `⟪ct, f x⟫`, `f`'s with `c x • ct`.

#### `Axle.rev_exp`

```lean
Axle.rev_exp {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) :
  HasRev (fun w => Real.exp (f w)) x fun ct acc => A (ct * Real.exp (f x)) acc
```

The backward step of `Real.exp (f w)` is `f`'s with `ct · Real.exp (f x)`.

#### `Axle.rev_sqrt`

```lean
Axle.rev_sqrt {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) (h : f x ≠ 0) :
  HasRev (fun w => √(f w)) x fun ct acc => A (ct / (2 * √(f x))) acc
```

The backward step of `Real.sqrt (f w)`, where `f x ≠ 0`, is `f`'s with `ct / (2 √(f x))`.

#### `Axle.rev_abs`

```lean
Axle.rev_abs {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) (h : f x ≠ 0) :
  HasRev (fun w => |f w|) x fun ct acc => A (ct * (f x / |f x|)) acc
```

The backward step of `|f w|`, where `f x ≠ 0`, is `f`'s with `ct · f x / |f x|`.

#### `Axle.rev_sq`

```lean
Axle.rev_sq {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) :
  HasRev (fun w => f w ^ 2) x fun ct acc => A (ct * (2 * f x)) acc
```

The backward step of `f w ^ 2` is `f`'s with `ct · 2 f x`.

#### `Axle.rev_pow`

```lean
Axle.rev_pow {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f : W → ℝ} {x : W} {A : ℝ → W → W} (n m : ℕ) (c : ℝ) (hn : n = m + 1)
  (hc : ↑n = c) (hf : HasRev f x A) :
  HasRev (fun w => f w ^ n) x fun ct acc => A (ct * (c * f x ^ m)) acc
```

The backward step of `f w ^ n`, for `n = m + 1`, is `f`'s with `ct · c · f x ^ m`, where `c` is
`n` as a real number.

#### `Axle.rev_div`

```lean
Axle.rev_div {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {f g : W → ℝ} {x : W} {A B : ℝ → W → W} (hf : HasRev f x A)
  (hg : HasRev g x B) (h : g x ≠ 0) :
  HasRev (fun w => f w / g w) x fun ct acc =>
    B (-(ct * f x / g x ^ 2)) (A (ct / g x) acc)
```

The backward step of `f w / g w`, where `g x ≠ 0`: `f`'s with `ct / g x`, `g`'s with
`-(ct · f x / g x ^ 2)`.

#### `Axle.hasFDerivAt_entry`

```lean
Axle.hasFDerivAt_entry {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] {n : ℕ} {f : W → Fin n → E}
  {L : W →L[ℝ] Fin n → E} {x : W} (hf : HasFDerivAt f L x) (i : Fin n) :
  HasFDerivAt (fun w => f w i) (ContinuousLinearMap.proj i ∘SL L) x
```

The derivative of an entry.

#### `Axle.rev_apply`

```lean
Axle.rev_apply {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {n : ℕ} {f : W → Fin n → E}
  {x : W} {A : (Fin n → E) → W → W} (hf : HasRev f x A) (i : Fin n) :
  HasRev (fun w => f w i) x fun ct acc => A (fun j => 1 j i • ct) acc
```

The backward step of the entry `f w i` is `f`'s with the cotangent at `i` and `0` elsewhere.

#### `Axle.rev_pi`

```lean
Axle.rev_pi {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] {n : ℕ} {f : Fin n → W → E}
  {x : W} {A : Fin n → E → W → W} (hf : ∀ (i : Fin n), HasRev (f i) x (A i)) :
  HasRev (fun w i => f i w) x fun ct acc => acc + ∑ i, A i (ct i) 0
```

The backward step of the tensor with entries `f i w` adds the backward steps of its entries,
each with its entry of the cotangent.

#### `Axle.rev_sum`

```lean
Axle.rev_sum {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W] {n : ℕ}
  {f : Fin n → W → ℝ} {x : W} {A : Fin n → ℝ → W → W}
  (hf : ∀ (i : Fin n), HasRev (f i) x (A i)) :
  HasRev (fun w => ∑ i, f i w) x fun ct acc => acc + ∑ i, A i ct 0
```

The backward step of `∑ i, f i w` adds the backward steps of its terms, each with the cotangent.

#### `Axle.rev_dot`

```lean
Axle.rev_dot {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W] {n : ℕ}
  {f g : W → Fin n → ℝ} {x : W} {A B : (Fin n → ℝ) → W → W} (hf : HasRev f x A)
  (hg : HasRev g x B) :
  HasRev (fun w => f w ⬝ᵥ g w) x fun ct acc => B (ct • f x) (A (ct • g x) acc)
```

The backward step of `⟪f w, g w⟫`: `f`'s with `ct • g x`, `g`'s with `ct • f x`.

#### `Axle.rev_mulVec`

```lean
Axle.rev_mulVec {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {m n : ℕ} {M : W → Fin m → Fin n → ℝ} {u : W → Fin n → ℝ} {x : W}
  {A : (Fin m → Fin n → ℝ) → W → W} {B : (Fin n → ℝ) → W → W}
  (hM : HasRev M x A) (hu : HasRev u x B) :
  HasRev (fun w => Matrix.mulVec (M w) (u w)) x fun ct acc =>
    B ((Matrix.transpose (M x)).mulVec ct) (A (fun i j => ct i * u x j) acc)
```

The backward step of `M w *ᵥ u w`: `M`'s with the outer product of the cotangent and `u x`,
`u`'s with `(M x)ᵀ *ᵥ ct`.

#### `Axle.rev_mul`

```lean
Axle.rev_mul {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {m k n : ℕ} {M : W → Fin m → Fin k → ℝ} {N : W → Fin k → Fin n → ℝ} {x : W}
  {A : (Fin m → Fin k → ℝ) → W → W} {B : (Fin k → Fin n → ℝ) → W → W}
  (hM : HasRev M x A) (hN : HasRev N x B) :
  HasRev (fun w i l => (M w * N w) i l) x fun ct acc =>
    B (fun j l => (Matrix.transpose (M x) * ct) j l)
      (A (fun i j => (ct * Matrix.transpose (N x)) i j) acc)
```

The backward step of `M w * N w`: `M`'s with `ct * (N x)ᵀ`, `N`'s with `(M x)ᵀ * ct`.

#### `Axle.rev_transpose`

```lean
Axle.rev_transpose {W : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  {m n : ℕ} {M : W → Fin m → Fin n → ℝ} {x : W}
  {A : (Fin m → Fin n → ℝ) → W → W} (hM : HasRev M x A) :
  HasRev (fun w j i => M w i j) x fun ct acc => A (fun i j => ct j i) acc
```

The backward step of `(M w)ᵀ` is `M`'s with the cotangent transposed.

#### `Axle.sum_one_smul`

```lean
Axle.sum_one_smul {n : ℕ} {F : Type} [AddCommGroup F] [Module ℝ F]
  (c : Fin n → F) (j : Fin n) : ∑ i, 1 j i • c i = c j
```

The one-hot cotangents of `rev_apply`, summed, are the cotangent itself.

#### `Axle.sum_mulVec_apply`

```lean
Axle.sum_mulVec_apply {m n k : ℕ} (M : Matrix (Fin m) (Fin n) ℝ)
  (v : Fin k → Fin n → ℝ) (a : Fin m) :
  ∑ i, M.mulVec (v i) a = M.mulVec (fun j => ∑ i, v i j) a
```

A sum of products at an entry is the product of the sum, so that the sum reaches the one-hot
cotangents (`sum_one_smul`).

#### `Axle.sum_mul_apply`

```lean
Axle.sum_mul_apply {m n p k : ℕ} (M : Fin m → Fin n → ℝ)
  (N : Fin k → Fin n → Fin p → ℝ) (a : Fin m) (b : Fin p) :
  ∑ i, (M * N i) a b = (M * fun j l => ∑ i, N i j l) a b
```

A sum of products at an entry is the product of the sum.

#### `Axle.sum_apply_mul`

```lean
Axle.sum_apply_mul {m n p k : ℕ} (N : Fin k → Fin m → Fin n → ℝ)
  (M : Fin n → Fin p → ℝ) (a : Fin m) (b : Fin p) :
  ∑ i, (N i * M) a b = ((fun j l => ∑ i, N i j l) * M) a b
```

A sum of products at an entry is the product of the sum.

#### `Axle.add_apply₂`

```lean
Axle.add_apply₂ {m n : ℕ} (f g : Fin m → Fin n → ℝ) (a : Fin m) (b : Fin n) :
  (f + g) a b = f a b + g a b
```

A sum of matrices at an entry, which `Pi.add_apply` does not match, applied to two indices.

#### `Axle.zero_apply₂`

```lean
Axle.zero_apply₂ {m n : ℕ} (a : Fin m) (b : Fin n) : 0 a b = 0
```

The zero matrix at an entry.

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
Axle.Tensor.fill {s : Shape} {ft : FloatType} (x : Float) : Tensor s ft
```

The tensor with every entry `x`.

#### `Axle.Tensor.ofFn`

```lean
Axle.Tensor.ofFn {s : Shape} {ft : FloatType} (f : Fin s.size → ft.Scalar) :
  Tensor s ft
```

The tensor with entry `f k` at row-major position `k`.

#### `Axle.Tensor.get`

```lean
Axle.Tensor.get {s : Shape} {ft : FloatType} (t : Tensor s ft)
  (k : Fin s.size) : ft.Scalar
```

The entry at row-major position `k`.

#### `Axle.Tensor.toList`

```lean
Axle.Tensor.toList {s : Shape} {ft : FloatType} (t : Tensor s ft) : List Float
```

All entries in row-major order, as `Float`s.

#### `Axle.HLO.FloatType`

```lean
Axle.HLO.FloatType : Type
```

The floating-point types programs compute in.

#### `Axle.HLO.FloatType.Scalar`

```lean
Axle.HLO.FloatType.Scalar : FloatType → Type
```

The Lean type of a float of type `ft`.

#### `Axle.HLO.FloatType.toFloat`

```lean
Axle.HLO.FloatType.toFloat (ft : FloatType) : ft.Scalar → Float
```

A float as a `Float` (exact).

#### `Axle.HLO.FloatType.ofFloat`

```lean
Axle.HLO.FloatType.ofFloat (ft : FloatType) : Float → ft.Scalar
```

The float of type `ft` nearest to a `Float`.

#### `Axle.RunsIn`

```lean
Axle.RunsIn (ft : FloatType) : Prop
```

The float types functions run in. `f32` is the default, chosen when nothing else fixes the
float type.

#### `Axle.runModule`

```lean
Axle.runModule {ins : List Shape} (r : Shape) (ft : FloatType) (text : String)
  (xs : Tensors ft ins) : IO (Tensor r ft)
```

**Run a printed module** on the backend, in the float type `ft`, on the inputs `xs`, with one
result of shape `r`.

### StableHLO's primitives

What `f.hlo` is built from, in `Axle/Trusted/Primitives.lean`: tensors as Mathlib's types, and each StableHLO operation Axle uses as a Mathlib definition. That each lowers to its operation (`Axle/Trusted/Lower.lean`) is what Axle assumes.

#### `Axle.Shape`

```lean
Axle.Shape : Type
```

The dimensions of a tensor, outermost first.

#### `Axle.Shape.size`

```lean
Axle.Shape.size (s : Shape) : ℕ
```

The number of entries of a tensor of shape `s`.

#### `Axle.View`

```lean
Axle.View : Shape → Type
```

**A tensor of shape `s`**, in Mathlib's types: `ℝ`, `Fin n → ℝ`, `Fin m → Fin n → ℝ`, …

#### `Axle.HLO.map`

```lean
Axle.HLO.map (f : ℝ → ℝ) (s : Shape) : View s → View s
```

`f` at every entry.

#### `Axle.HLO.zip`

```lean
Axle.HLO.zip (f : ℝ → ℝ → ℝ) (s : Shape) : View s → View s → View s
```

`f` at every entry, of two tensors.

#### `Axle.HLO.lift1`

```lean
Axle.HLO.lift1 {s t : Shape} (q : Shape) :
  (View s → View t) → View (q ++ s) → View (q ++ t)
```

`f` at every position of the leading dimensions `q`.

#### `Axle.HLO.lift2`

```lean
Axle.HLO.lift2 {s t u : Shape} (q : Shape) :
  (View s → View t → View u) → View (q ++ s) → View (q ++ t) → View (q ++ u)
```

`f` at every position of the leading dimensions `q`, of two tensors.

#### `Axle.HLO.sumN`

```lean
Axle.HLO.sumN (n : ℕ) (s : Shape) : (Fin n → View s) → View s
```

The sum of `n` tensors, entry by entry.

#### `Axle.HLO.fill`

```lean
Axle.HLO.fill (c : ℝ) (s : Shape) : View s
```

Every entry `c`.

#### `Axle.HLO.constant`

```lean
Axle.HLO.constant (s : Shape) (c : ℝ) : View s
```

`stablehlo.constant`: every entry the numeral `c`.

#### `Axle.HLO.eye`

```lean
Axle.HLO.eye (n : ℕ) : View [n, n]
```

`stablehlo.constant`: the identity matrix.

#### `Axle.HLO.negate`

```lean
Axle.HLO.negate (s : Shape) (x : View s) : View s
```

`stablehlo.negate`.

#### `Axle.HLO.exponential`

```lean
Axle.HLO.exponential (s : Shape) (x : View s) : View s
```

`stablehlo.exponential`.

#### `Axle.HLO.sqrt`

```lean
Axle.HLO.sqrt (s : Shape) (x : View s) : View s
```

`stablehlo.sqrt`.

#### `Axle.HLO.abs`

```lean
Axle.HLO.abs (s : Shape) (x : View s) : View s
```

`stablehlo.abs`.

#### `Axle.HLO.square`

```lean
Axle.HLO.square (s : Shape) (x : View s) : View s
```

`stablehlo.multiply` of a tensor with itself.

#### `Axle.HLO.add`

```lean
Axle.HLO.add (s : Shape) (x y : View s) : View s
```

`stablehlo.add`.

#### `Axle.HLO.subtract`

```lean
Axle.HLO.subtract (s : Shape) (x y : View s) : View s
```

`stablehlo.subtract`.

#### `Axle.HLO.multiply`

```lean
Axle.HLO.multiply (s : Shape) (x y : View s) : View s
```

`stablehlo.multiply`.

#### `Axle.HLO.divide`

```lean
Axle.HLO.divide (s : Shape) (x y : View s) : View s
```

`stablehlo.divide`.

#### `Axle.HLO.broadcast`

```lean
Axle.HLO.broadcast (q : Shape) (n : ℕ) (s : Shape) :
  View (q ++ s) → View (q ++ n :: s)
```

`stablehlo.broadcast_in_dim`: a new dimension `n` after the batch dimensions `q`.

#### `Axle.HLO.transpose`

```lean
Axle.HLO.transpose (q : Shape) (m n : ℕ) (s : Shape) :
  View (q ++ m :: n :: s) → View (q ++ n :: m :: s)
```

`stablehlo.transpose`: the two dimensions after the batch dimensions `q` swapped.

#### `Axle.HLO.reduce`

```lean
Axle.HLO.reduce (q : Shape) (n : ℕ) (s : Shape) :
  View (q ++ n :: s) → View (q ++ s)
```

`stablehlo.dot_general` with a vector of ones: the sum over the dimension after the batch
dimensions `q`.

#### `Axle.HLO.dot`

```lean
Axle.HLO.dot (q : Shape) (k : ℕ) :
  View (q ++ [k]) → View (q ++ [k]) → View (q ++ [])
```

`stablehlo.dot_general`, batched over `q`: the dot product of two vectors.

#### `Axle.HLO.mulVec`

```lean
Axle.HLO.mulVec (q : Shape) (m k : ℕ) :
  View (q ++ [m, k]) → View (q ++ [k]) → View (q ++ [m])
```

`stablehlo.dot_general`, batched over `q`: a matrix times a vector.

#### `Axle.HLO.matmul`

```lean
Axle.HLO.matmul (q : Shape) (m k n : ℕ) :
  View (q ++ [m, k]) → View (q ++ [k, n]) → View (q ++ [m, n])
```

`stablehlo.dot_general`, batched over `q`: the product of two matrices.

#### `Axle.HLO.lowerModule`

```lean
Axle.HLO.lowerModule (ft : FloatType) (ins : List Shape) (out : Shape)
  (p : Lean.Expr) : Lean.MetaM String
```

**The StableHLO module** of the program `p`, a function of inputs of shapes `ins` to a tensor of
shape `out`, computing in `ft`.
