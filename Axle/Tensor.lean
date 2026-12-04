import Axle.Trusted.Runtime.PJRT

/-! # Making and reading tensors

Conveniences for `Tensor`, built on the bridge's `Tensor.ofFn` and `Tensor.get`
(`Axle/Trusted/Runtime/PJRT.lean`), so they are plain Lean and outside the trusted base. -/

namespace Axle

open HLO

/-- A float as a `Float` (exact). -/
def HLO.FloatType.toFloat : (ft : FloatType) → ft.Scalar → Float
  | .f32, x => x.toFloat
  | .f64, x => x

/-- The float of type `ft` nearest to a `Float`. -/
def HLO.FloatType.ofFloat : (ft : FloatType) → Float → ft.Scalar
  | .f32, x => x.toFloat32
  | .f64, x => x

/-- The float types functions run in. `f32` is the default, chosen when nothing else fixes the
float type. -/
class RunsIn (ft : FloatType) : Prop

@[default_instance] instance : RunsIn .f32 := ⟨⟩

instance : RunsIn .f64 := ⟨⟩

namespace Tensor

variable {s : Shape} {ft : FloatType}

/-- The tensor with every entry `x`. -/
def fill (x : Float) : Tensor s ft := ofFn fun _ => ft.ofFloat x

/-- The tensor with entries `xs` in row-major order (missing entries `0`). -/
def ofList (xs : List Float) : Tensor s ft := ofFn fun k => ft.ofFloat (xs.getD k.val 0)

/-- All entries in row-major order, as `Float`s. -/
def toList (t : Tensor s ft) : List Float := (List.finRange s.size).map (ft.toFloat <| t.get ·)

instance : Repr (Tensor s ft) where
  reprPrec t _ := repr t.toList

end Tensor

end Axle
