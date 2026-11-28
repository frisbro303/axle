import Axle.Tensor.Shape

/-! # StableHLO's operations, as Axle models them

The operations programs are made of, each on concrete shapes. Each is one StableHLO operation, or
a short sequence of them (`identity`, `scale`, `sum`), and each has an exact meaning on real tensors
(`Axle/StableHLO/Meaning.lean`). That the StableHLO printed for an operation computes its meaning is
the central trusted assumption (`Axle/Trusted/EmitOp.lean`).

An operation has two aspects, each one total `match` over this type, so adding a constructor makes
the build fail until the new operation has both: its meaning (`Op.meaning`) and its StableHLO
(`Backend.emitOp`). Entrywise functions are grouped in `UnOp` and `BinOp`, so adding one is one
constructor there. -/

namespace Axle

/-- Entrywise functions of one argument. -/
inductive UnOp where
  /-- `-x`. -/
  | neg
  /-- `|x|`. -/
  | abs
  /-- `√x` (`0` for negative `x`). -/
  | sqrt
  /-- `eˣ`. -/
  | exp
  deriving DecidableEq, Repr

/-- Entrywise functions of two arguments. -/
inductive BinOp where
  /-- `x + y`. -/
  | add
  /-- `x - y`. -/
  | sub
  /-- `x * y`. -/
  | mul
  /-- `x / y` (`0` where `y = 0`). -/
  | div
  deriving DecidableEq, Repr

/-- The operations, with the shapes of their inputs and of their results. -/
inductive Op : List Shape → List Shape → Type
  /-- Every entry the rational `c`. -/
  | const (s : Shape) (c : ℚ) : Op [] [s]
  /-- The `n × n` identity matrix. -/
  | identity (n : ℕ) : Op [] [[n, n]]
  /-- An entrywise function of one tensor. -/
  | unary (f : UnOp) (s : Shape) : Op [s] [s]
  /-- An entrywise function of two tensors of the same shape. -/
  | binary (f : BinOp) (s : Shape) : Op [s, s] [s]
  /-- A scalar times a tensor. -/
  | scale (s : Shape) : Op [[], s] [s]
  /-- The matrix product. -/
  | matmul (m k n : ℕ) : Op [[m, k], [k, n]] [[m, n]]
  /-- A matrix times a vector. -/
  | mulVec (m n : ℕ) : Op [[m, n], [n]] [[m]]
  /-- The dot product of two vectors. -/
  | dot (n : ℕ) : Op [[n], [n]] [[]]
  /-- The transpose of a matrix. -/
  | transpose (m n : ℕ) : Op [[m, n]] [[n, m]]
  /-- The sum of the entries of a vector. -/
  | sum (n : ℕ) : Op [[n]] [[]]

end Axle
