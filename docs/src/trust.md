# Trust

A function becomes a program, the program a StableHLO program, and that text XLA runs. Each form
computes a function on exact real values, and each step keeps that function the same.

<img class="diagram-light" src="diagrams/lowering-light.svg" alt="Each form of the program computes the same function.">
<img class="diagram-dark" src="diagrams/lowering-dark.svg" alt="Each form of the program computes the same function.">

<p class="caption">Each form of the program computes the same function.</p>

- **Reifying**, proven per function. `@[jit]` builds the program with one rule per construct, each
  with a lemma proven once, and assembles them into a proof for your function, `f.run_computes`,
  which Lean's kernel checks when you declare it. The reifier is not trusted, since a wrong rule fails the
  check. [The reifier](architecture.md#the-reifier) explains how it works.
- **Compiling**, proven for all programs. `Expr.compile_spec` says the StableHLO program computes what
  the program does.
- **Printing and running**, assumed. XLA computes each StableHLO primitive as the specification says,
  in order, on exact values. This is a hypothesis, not an axiom: `f.run_spec` takes it as an argument,
  and combines all three steps.

`#print axioms f.run_spec` lists only Lean's `propext`, `Classical.choice` and `Quot.sound`. Axle
declares no axioms. What it assumes is stated in the theorem itself, as `XlaComputes`, so nothing is
hidden, and were the assumption false, only the theorems that take it would say nothing. Lean itself
would stay consistent.

## Programs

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

## Gradients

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

## The assumption

What Axle assumes is one statement, in `Axle/Trusted/Xla.lean`. `exec p` names what XLA computes,
running the module Axle prints for the program `p`. `XlaComputes` says it is the program's meaning:
each operation computes its primitive, `Op.meaning`, in order, and each loop runs step by step.

Each primitive is the specification's description of its operation, read over the real numbers, and
`Op.meaning` links each to its section of the [StableHLO specification](https://openxla.org/stablehlo/spec),
where a reviewer compares them. The assumption is also tested. `Tests/Run.lean` runs every primitive
on XLA and checks the result, and `Tests/Differential.lean` runs every primitive on many generated
shapes and inputs, comparing XLA with a floating-point evaluator of the primitive. The build fails
if they disagree, or if a primitive is not tested.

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

`Axle/Trusted/` holds what the assumption is about, which is the typed model of StableHLO, its
primitives, the printer, the assumption itself, and the runtime. Each file says what is trusted about it, and every operation
the printer prints is shown in a golden test. [Invariants](invariants.md) lists every check.
