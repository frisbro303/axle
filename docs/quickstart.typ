#import "@local/tdg:0.1.0": *
#show: docs.doc.with("quickstart", title: "Quickstart", order: 3,
  description: "One function, written, run on XLA, and proved about.")

This page writes one function, runs it, and proves something about it. The function measures how
far the columns of a 4 × 3 matrix are from orthonormal: the sum of the squared entries of
XᵀX − I.

= Write it

A numerical function is a Lean definition of real numbers, vectors and matrices, marked `@[jit]`.
`ℝ^[4, 3]` is Mathlib's `Matrix (Fin 4) (Fin 3) ℝ`, and `X[i, j]` its entry:

```lean
@[jit] def defect (X : ℝ^[4, 3]) : ℝ :=
  ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2
```

`Xᵀ` is the transpose, `*` the matrix product and `1` the identity matrix, all Mathlib's. Write
`open Axle` and `open scoped Matrix` at the top of the file for the notation.

= Run it

`@[jit]` declares `defect.run`, which runs the compiled function on XLA. It takes tensors, arrays
of floats in memory:

```
#eval do
  let X : Tensor [4, 3] := .fill 1
  IO.println (repr (← defect.run X))
```

This prints `[123.000000]`. Tensors hold `f32` numbers unless they are `Tensor s .f64`.
`defect.stablehlo` is the program XLA receives.

= Prove something about it

`defect` is a Mathlib function, so theorems about it are Mathlib theorems:

```lean
theorem defect_nonneg (X : ℝ^[4, 3]) : 0 ≤ defect X :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
```

This theorem is about what XLA runs, up to floating-point rounding. When `@[jit]` declared
`defect`, it also declared `defect.run_computes`, the statement that the compiled program computes
`defect`, and Lean's kernel checked it.

= Next

#link("/functions/")[Writing functions] lists everything `@[jit]` compiles: vectors and matrices,
entries and sums, loops and gradients. #link("/sharp-bits/")[Floats and other sharp bits] says
where results can surprise you.
