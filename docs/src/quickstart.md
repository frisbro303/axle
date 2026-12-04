# Quickstart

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
