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
- **Printing and running**, by the axioms below. They say XLA computes what the printed program
  means, assuming every operation is exact. `f.run_spec` combines all three.

`#print axioms f.run_spec` lists everything a function relies on, which is Lean's `propext`,
`Classical.choice` and `Quot.sound`, the axioms about the operations its program has, and the two
about modules and XLA. `@[jit]` proves `f.run_spec` from those axioms only, so for
`‖X * w - y‖₂²` the list is `spec_dotGeneral`, `spec_subtract`, `spec_module` and
`xla_implements_spec`.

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

## Axle's axioms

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


{{#include axioms.md}}

## Floats, and other things outside the axioms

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

## The trusted base

`Axle/Trusted/` holds what the axioms are about, which is the typed model of StableHLO, its meaning, the
printer, the axioms, and the runtime. Each file says what is trusted about it, and every operation
the printer prints is shown in a golden test. [Invariants](invariants.md) lists every check.
