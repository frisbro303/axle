# How Axle keeps its promise

Axle promises that what XLA runs computes the function you wrote, up to floating-point rounding.
This page explains why that holds. None of it is needed to use Axle.

## Every step computes the same function

Between your definition and XLA, a function changes form several times: Axle builds a *traced
program* from it, compiles that into a typed model of StableHLO (XLA's input language), prints the
model as StableHLO text, and XLA compiles and runs the text. Each form is a different kind of
object, so they cannot be compared directly. What can be compared is what they compute.

So each form is given a *meaning*, the function it computes on exact real numbers, and every step
keeps the meaning the same:

![Each form of the program computes the same function](../diagrams/lowering.svg)

- **Reifying.** `@[jit]` reads the Lean term of your function and builds the traced program, one
  rule for each construct it knows, as listed in [writing functions](../functions.md). Each rule
  comes with a lemma, proven once, saying that its piece of the traced program means that construct,
  and `@[jit]` assembles these lemmas into a proof that the whole traced program means your
  function: the theorem `f.run_computes`. Lean's kernel checks it, so the reifier itself need not
  be trusted. If it made a mistake, the proof would not check, and `@[jit]` would fail.
- **Compiling.** `Expr.compile` turns the traced program into the typed model of StableHLO. That it
  keeps the meaning is a theorem, `Expr.compile_spec`, proven once for all programs.
- **Printing and running** are trusted: that the text is the typed program, and that XLA computes
  each StableHLO operation as specified, up to rounding. [Trust](trust.md) lists exactly what is
  assumed.

Together, `f.run_computes` and `jitReified_computes` say that the StableHLO `f.run` runs computes
`f` on exact values. So any theorem about `f` is a theorem about what XLA computes, up to rounding.

## Traced programs

A traced program (`Expr s`, for a result of shape `s`) is a tree of operations whose leaves are
the function's inputs. There are nine operations: constants, the identity matrix, entrywise
functions of one and two arrays, broadcasting, contraction (which covers matrix products and dot
products), transposition, sums over trailing dimensions, and reshaping. Besides operations, a
traced program can name a value computed once (from `let`), loop (from `f^[n]` and `Fin.foldl`),
and read entry `i` of an array at a loop's counter.

Each operation has three parts, each one total `match`, so adding an operation fails the build
until it has all three: its exact meaning (`FOp.meaning`), the StableHLO it compiles to
(`FOp.emit`), and the theorem that this StableHLO computes the meaning (`FOp.emit_spec`).

## Gradients

`∇ f x` compiles to the backward pass of reverse-mode differentiation over `f`'s traced program
(`back`), applied at `x`. The theorem `back_gradient` proves that the backward pass computes
Mathlib's gradient wherever every operation of the program has a derivative at its inputs. That
condition depends on the values, so `@[jit]` checks a sufficient one it can decide by computing:
no absolute value, square root or division by a non-constant (`Gradable`). Lean's kernel checks
that too, as part of `f.run_computes`.

## What XLA receives

`f.stablehlo` is the module `f.run` runs. For the function `M * x + b` of a 2 × 2 matrix and two
vectors it is

```
func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
```

The matrix–vector product is StableHLO's `dot_general` and the addition its `add`. A loop prints as
one `stablehlo.while`, whose counter runs from 0 to n − 1.
