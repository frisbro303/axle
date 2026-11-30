#import "@local/tdg:0.1.0": *
#import "diagrams/lowering.typ": lowering
#show: docs.doc.with("promise", title: "How Axle keeps its promise", order: 6,
  description: "Why what XLA runs computes the function you wrote.")

A function becomes a program, the program a StableHLO program, and that text XLA runs. Each form
computes a function on exact real values, and each step keeps that function the same.

#figure(lowering, caption: [Each form of the program computes the same function.])

- *Reifying*, proven per function. `@[jit]` builds the program with one rule per construct, each
  with a lemma proven once, and assembles them into a proof for your function, `f.run_computes`,
  which Lean's kernel checks when you declare it. The reifier is not trusted: a wrong rule fails the
  check.
- *Compiling*, proven for all programs. `Expr.compile_spec` says the StableHLO program computes what
  the program does.
- *Printing and running*, by the axioms. Axle's #link("/trust/")[axioms] say XLA computes what the
  printed program means. `f.run_spec` combines all three.

= Programs

An expression (`Expr s`) is a tree of nine operations: constants, the identity, entrywise
functions, broadcasting, batched contraction, batched transposition, sums and reshaping. It also has
shared values, loops, and reads at a loop counter. Each operation has a meaning (`FOp.meaning`), the
StableHLO it compiles to (`FOp.emit`), and a proof that they agree (`FOp.emit_spec`).

= Gradients

`∇ f x` compiles to the backward pass of reverse-mode differentiation (`back`). `back_gradient`
proves it computes Mathlib's gradient where every operation has a derivative. `@[jit]` checks a
decidable sufficient condition, `Gradable`, inside `f.run_computes`.

= What XLA receives

`f.stablehlo` for `M * x + b`:

```
func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
```
