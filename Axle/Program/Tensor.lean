import Axle.Trusted.Runtime.PJRT

/-! # Making and reading tensors

Conveniences for `Tensor`, built on the bridge's `Tensor.ofFn` and `Tensor.get`
(`Axle/Trusted/Runtime/PJRT.lean`), so they are plain Lean and outside the trusted base. -/

namespace Axle

open StableHLO

/-- A float as a `Float` (exact). -/
def StableHLO.FloatType.toFloat : (ft : FloatType) → ft.Scalar → Float
  | .f32, x => x.toFloat
  | .f64, x => x

/-- The float of type `ft` nearest to a `Float`. -/
def StableHLO.FloatType.ofFloat : (ft : FloatType) → Float → ft.Scalar
  | .f32, x => x.toFloat32
  | .f64, x => x

namespace Tensor

variable {s : Shape} {ft : FloatType}

/-- The tensor with every entry `x`. -/
def fill (x : ft.Scalar) : Tensor s ft := ofFn fun _ => x

/-- The tensor with entries `xs` in row-major order (missing entries `0`). -/
def ofList (xs : List Float) : Tensor s ft :=
  ofFn fun i => ft.ofFloat (xs.getD (Index.equivFin s i).val 0)

/-- All entries in row-major order, as `Float`s. -/
def toList (t : Tensor s ft) : List Float := (List.finRange s.size).map (ft.toFloat <| t.getFlat ·)

/-- A matrix as its list of rows, as `Float`s. -/
def rows {m n : ℕ} (t : Tensor [m, n] ft) : List (List Float) :=
  (List.finRange m).map fun i => (List.finRange n).map fun j => ft.toFloat (t.get (i, j, ()))

instance : Repr (Tensor s ft) where
  reprPrec t _ := match s with
    | [_, _] => repr t.rows
    | _ => repr t.toList

end Tensor

end Axle
