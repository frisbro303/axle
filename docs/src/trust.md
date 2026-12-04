# Trust

Your function is written with StableHLO's operations, and that term XLA runs. Both compute a
function on exact real values, and Lean's kernel checks that it is the same function.

<img class="diagram-light" src="diagrams/lowering-light.svg" alt="Your function, f.hlo and what XLA runs compute the same function.">
<img class="diagram-dark" src="diagrams/lowering-dark.svg" alt="Your function, f.hlo and what XLA runs compute the same function.">

<p class="caption">Your function, <code>f.hlo</code> and what XLA runs compute the same function.</p>

- **Reading**, proven per function. `@[axle]` writes your function as `f.hlo`, a term built from the
  primitives, Mathlib definitions of StableHLO's operations. `f.hlo_eq : f.hlo = f` is checked by
  Lean's kernel when you declare the function. Each `∇` in it is replaced by a term built with the
  rules of reverse-mode differentiation, each proven from Mathlib's derivatives, and the proof that
  the term is the gradient is part of `f.hlo_eq`. [Reading](architecture.md#reading) explains how
  it works.
- **Printing and running**, assumed. Each primitive prints as the StableHLO operation it names
  (`Axle/Trusted/Lower.lean`), and XLA computes that operation as the specification says, on exact
  values.

`#print axioms f.hlo_eq` lists only Lean's `propext`, `Classical.choice` and `Quot.sound`. Axle
declares no axioms and no opaque constants. What it assumes is about the printer and XLA, outside
Lean's logic, so were it false, `f.hlo_eq` would still hold and Lean would stay consistent. Only the
claim that `f.run` computes `f.hlo` would fail.

## The assumption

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

{{#include assumption.md}}

## Floats, and other things outside the assumption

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

## The trusted base

`Axle/Trusted/` holds what the assumption is about: the primitives, the printer and the runtime.
Each file says what is trusted about it, and the StableHLO printed for every primitive is shown in
a golden test. [Invariants](invariants.md) lists every check.
