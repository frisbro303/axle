import Mathlib.Data.Matrix.Mul
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Exp

/-! # StableHLO's primitives, in Mathlib

**Everything in `Axle/Trusted/` is assumed, not proven.** A tensor of shape `[d₀, d₁, …]` is
Mathlib's `Fin d₀ → Fin d₁ → … → ℝ` (`View`): a number, a vector, a matrix (`Matrix (Fin m) (Fin n) ℝ`
is `Fin m → Fin n → ℝ`), and so on. Each StableHLO operation Axle uses is a definition here, in
Mathlib's terms: `add` adds entry by entry, `matmul` is Mathlib's matrix product, `dot` is
`dotProduct`. There is no other representation of programs: a program is a Lean term built from these
definitions, and `Axle/Trusted/Lower.lean` prints it as StableHLO.

Operations that act on whole tensors take leading batch dimensions `q`, and act at every position of
them (`lift1`, `lift2`), as StableHLO's batching dimensions do.

What is trusted: each definition is what its StableHLO operation, named in its docstring, computes,
read over the real numbers (the [StableHLO specification](https://openxla.org/stablehlo/spec)), and
`Lower.lean` prints it as that operation. -/

namespace Axle

/-- The dimensions of a tensor, outermost first. -/
abbrev Shape := List Nat

/-- The number of entries of a tensor of shape `s`. -/
abbrev Shape.size (s : Shape) : Nat := s.prod

/-- **A tensor of shape `s`**, in Mathlib's types: `ℝ`, `Fin n → ℝ`, `Fin m → Fin n → ℝ`, … -/
@[reducible] def View : Shape → Type
  | [] => ℝ
  | n :: s => Fin n → View s

namespace HLO

/-- `f` at every entry. -/
def map (f : ℝ → ℝ) : (s : Shape) → View s → View s
  | [], x => f x
  | _ :: s, x => fun i => map f s (x i)

/-- `f` at every entry, of two tensors. -/
def zip (f : ℝ → ℝ → ℝ) : (s : Shape) → View s → View s → View s
  | [], x, y => f x y
  | _ :: s, x, y => fun i => zip f s (x i) (y i)

/-- `f` at every position of the leading dimensions `q`. -/
def lift1 {s t : Shape} : (q : Shape) → (View s → View t) → View (q ++ s) → View (q ++ t)
  | [], f => f
  | _ :: q, f => fun x i => lift1 q f (x i)

/-- `f` at every position of the leading dimensions `q`, of two tensors. -/
def lift2 {s t u : Shape} : (q : Shape) → (View s → View t → View u) → View (q ++ s) →
    View (q ++ t) → View (q ++ u)
  | [], f => f
  | _ :: q, f => fun x y i => lift2 q f (x i) (y i)

/-- The sum of `n` tensors, entry by entry. -/
noncomputable def sumN (n : Nat) : (s : Shape) → (Fin n → View s) → View s
  | [], x => ∑ i, x i
  | _ :: s, x => fun j => sumN n s fun i => x i j

/-- Every entry `c`. -/
def fill (c : ℝ) : (s : Shape) → View s
  | [] => c
  | _ :: s => fun _ => fill c s

/-- `stablehlo.constant`: every entry the numeral `c`. -/
def constant (s : Shape) (c : ℝ) : View s := fill c s

/-- `stablehlo.constant`: the identity matrix. -/
def eye (n : Nat) : View [n, n] := (1 : Matrix (Fin n) (Fin n) ℝ)

/-- `stablehlo.negate`. -/
def negate (s : Shape) (x : View s) : View s := map (fun a => -a) s x

/-- `stablehlo.exponential`. -/
noncomputable def exponential (s : Shape) (x : View s) : View s := map Real.exp s x

/-- `stablehlo.sqrt`. -/
noncomputable def sqrt (s : Shape) (x : View s) : View s := map Real.sqrt s x

/-- `stablehlo.abs`. -/
def abs (s : Shape) (x : View s) : View s := map (fun a => |a|) s x

/-- `stablehlo.multiply` of a tensor with itself. -/
def square (s : Shape) (x : View s) : View s := map (fun a => a ^ 2) s x

/-- `stablehlo.add`. -/
def add (s : Shape) (x y : View s) : View s := zip (· + ·) s x y

/-- `stablehlo.subtract`. -/
def subtract (s : Shape) (x y : View s) : View s := zip (· - ·) s x y

/-- `stablehlo.multiply`. -/
def multiply (s : Shape) (x y : View s) : View s := zip (· * ·) s x y

/-- `stablehlo.divide`. -/
noncomputable def divide (s : Shape) (x y : View s) : View s := zip (· / ·) s x y

/-- `stablehlo.broadcast_in_dim`: a new dimension `n` after the batch dimensions `q`. -/
def broadcast (q : Shape) (n : Nat) (s : Shape) : View (q ++ s) → View (q ++ n :: s) :=
  lift1 q fun x _ => x

/-- `stablehlo.transpose`: the two dimensions after the batch dimensions `q` swapped. -/
def transpose (q : Shape) (m n : Nat) (s : Shape) : View (q ++ m :: n :: s) → View (q ++ n :: m :: s) :=
  lift1 q fun x j i => x i j

/-- `stablehlo.dot_general` with a vector of ones: the sum over the dimension after the batch
dimensions `q`. -/
noncomputable def reduce (q : Shape) (n : Nat) (s : Shape) : View (q ++ n :: s) → View (q ++ s) :=
  lift1 q (sumN n s)

/-- `stablehlo.dot_general`, batched over `q`: the dot product of two vectors. -/
noncomputable def dot (q : Shape) (k : Nat) : View (q ++ [k]) → View (q ++ [k]) → View (q ++ []) :=
  lift2 q fun x y => dotProduct x y

/-- `stablehlo.dot_general`, batched over `q`: a matrix times a vector. -/
noncomputable def mulVec (q : Shape) (m k : Nat) :
    View (q ++ [m, k]) → View (q ++ [k]) → View (q ++ [m]) :=
  lift2 q fun (A : Matrix (Fin m) (Fin k) ℝ) x => A.mulVec x

/-- `stablehlo.dot_general`, batched over `q`: the product of two matrices. -/
noncomputable def matmul (q : Shape) (m k n : Nat) :
    View (q ++ [m, k]) → View (q ++ [k, n]) → View (q ++ [m, n]) :=
  lift2 q fun (A : Matrix (Fin m) (Fin k) ℝ) (B : Matrix (Fin k) (Fin n) ℝ) => A * B

end HLO

end Axle
