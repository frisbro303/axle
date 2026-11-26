import Axle.Tensor.Shape

/-! # The operations

Programs are built from these operations, which follow StableHLO's. Everything about one
operation — its meaning, how it rounds, the StableHLO it becomes, its derivative — is in its own
file under `Axle/Operation/`, and `Axle/Operation/Table.lean` collects them; adding a constructor
here makes the build fail until every one of those is given.

Operations are stated in a canonical form (batch dimensions first, summed dimensions last, …);
the matrix operations (`triangle` and the factorizations) act on each matrix of a batch `b` of
leading dimensions, as XLA's do, so that `vmap` keeps them one XLA call;
general forms (any axes) are built from these with `swap` and `reshape`, which XLA fuses away. -/

namespace Axle

/-- The operations, with their input and output shapes. -/
inductive Op : List Shape → List Shape → Type
  /-- Every entry equal to the rational `c`. -/
  | constant (s : Shape) (c : ℚ) : Op [] [s]
  /-- The `n × n` identity matrix. -/
  | identity (n : ℕ) : Op [] [[n, n]]
  /-- Entrywise sum. -/
  | add (s : Shape) : Op [s, s] [s]
  /-- Entrywise product. -/
  | multiply (s : Shape) : Op [s, s] [s]
  /-- Entrywise negation. -/
  | negate (s : Shape) : Op [s] [s]
  /-- Entrywise quotient. -/
  | divide (s : Shape) : Op [s, s] [s]
  /-- Entrywise square root. -/
  | sqrt (s : Shape) : Op [s] [s]
  /-- Entrywise absolute value. -/
  | abs (s : Shape) : Op [s] [s]
  /-- Entrywise sign, with `sign 0 = 1`. -/
  | sign (s : Shape) : Op [s] [s]
  /-- `out[b, i, j] = Σₖ x[b, i, k] · y[b, k, j]`: batched contraction (`dot_general`). Matrix
  products, inner and outer products, and every `einsum` reduce to it. -/
  | contract (b m k n : Shape) : Op [b ++ m ++ k, b ++ k ++ n] [b ++ m ++ n]
  /-- `out[i] = Σⱼ x[i, j]`: sum over the trailing dimensions. -/
  | sum (s t : Shape) : Op [s ++ t] [s]
  /-- Exchange the last two groups of dimensions: `[a, x, y] → [a, y, x]`. With `reshape`, every
  transpose is a sequence of these. -/
  | swap (a x y : Shape) : Op [a ++ x ++ y] [a ++ y ++ x]
  /-- The same entries, row-major, in another shape. -/
  | reshape (s t : Shape) (h : s.size = t.size) : Op [s] [t]
  /-- `out[p, i] = x[i]`: copies along new leading dimensions. -/
  | broadcast (p s : Shape) : Op [s] [p ++ s]
  /-- The lower (`lower = true`: entries `j ≤ i`) or upper (`i ≤ j`) triangle of each square
  matrix of a batch `b`; the other entries are `0`. -/
  | triangle (b : Shape) (n : ℕ) (lower : Bool) : Op [b ++ [n, n]] [b ++ [n, n]]
  /-- Concatenation along the leading dimension. -/
  | concat (a b : ℕ) (s : Shape) : Op [a :: s, b :: s] [(a + b) :: s]
  /-- The block of width `w` along the leading dimension, starting at a run-time offset
  (clamped to fit). -/
  | slice (n w : ℕ) (s : Shape) (h : w ≤ n) : Op [n :: s] [w :: s]
  /-- `x` with the block starting at a run-time offset (clamped) replaced by `y`. -/
  | updateSlice (n w : ℕ) (s : Shape) (h : w ≤ n) : Op [n :: s, w :: s] [n :: s]
  /-- The Cholesky factor `L` (lower triangular, `L Lᵀ = A`) of each symmetric matrix of a batch
  `b` (XLA). -/
  | cholesky (b : Shape) (n : ℕ) : Op [b ++ [n, n]] [b ++ [n, n]]
  /-- `X` with `L X = B` for lower triangular `L`, for each pair of a batch (XLA's
  `triangular_solve`). -/
  | solveLower (b : Shape) (n k : ℕ) : Op [b ++ [n, n], b ++ [n, k]] [b ++ [n, k]]
  /-- `X` with `U X = B` for upper triangular `U`, for each pair of a batch. -/
  | solveUpper (b : Shape) (n k : ℕ) : Op [b ++ [n, n], b ++ [n, k]] [b ++ [n, k]]
  /-- A QR factorization `A = Q R` of each matrix of a batch (XLA's `Qr`), `Q` with orthonormal
  columns. -/
  | qr (b : Shape) (m n : ℕ) (h : n ≤ m) : Op [b ++ [m, n]] [b ++ [m, n], b ++ [n, n]]
  /-- An eigendecomposition `A = V diag(λ) Vᵀ` of each symmetric matrix of a batch (XLA's
  `Eigh`). -/
  | eigh (b : Shape) (n : ℕ) : Op [b ++ [n, n]] [b ++ [n, n], b ++ [n]]

/-- How many run-time indices (offsets) an operation takes: one for `slice` and `updateSlice`. -/
def Op.indices {ins outs : List Shape} : Op ins outs → ℕ
  | .slice _ _ _ _ => 1
  | .updateSlice _ _ _ _ => 1
  | _ => 0

/-- The exact values of a list of tensors. -/
def Values : List Shape → Type
  | [] => Unit
  | s :: ss => Value s × Values ss

end Axle
