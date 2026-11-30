/-! # StableHLO's types

The types of StableHLO values Axle uses: ranked tensors with static shapes, of 32- or 64-bit floats,
booleans (`i1`) or 32-bit integers. This is the foundation of Axle and imports nothing but Lean's
core library.

What is trusted: each type is the StableHLO type it is printed as, `tensor<…xf32>` and so on. -/

namespace Axle

/-- The dimensions of a tensor, outermost first. -/
abbrev Shape := List Nat

/-- The number of entries of a tensor of shape `s`. -/
abbrev Shape.size (s : Shape) : Nat := s.prod

namespace StableHLO

/-- The floating-point types. -/
inductive FloatType where
  /-- 32-bit IEEE floats. -/
  | f32
  /-- 64-bit IEEE floats. -/
  | f64
  deriving DecidableEq, Repr

/-- The element types of tensors. -/
inductive ElemType where
  /-- Floats. -/
  | float (ft : FloatType)
  /-- Booleans. -/
  | i1
  /-- 32-bit signed integers. -/
  | i32
  deriving DecidableEq, Repr

/-- A float literal: the rational number `num / den`. It prints as the nearest float of the
tensor's type. -/
structure FloatLit where
  /-- The numerator. -/
  num : Int
  /-- The denominator. -/
  den : Nat
  deriving DecidableEq, Repr

/-- A literal of element type `e`. -/
@[reducible] def ElemType.Lit : ElemType → Type
  | .float _ => FloatLit
  | .i1 => Bool
  | .i32 => Int

/-- The type of a tensor: its shape and its element type. -/
structure TensorType where
  /-- The dimensions. -/
  shape : Shape
  /-- The type of the entries. -/
  elem : ElemType
  deriving DecidableEq, Repr

/-- The type of a scalar of element type `e` (a tensor of shape `[]`). -/
abbrev TensorType.scalar (e : ElemType) : TensorType := ⟨[], e⟩

/-- The type of a float tensor of shape `s`. -/
abbrev ty (ft : FloatType) (s : Shape) : TensorType := ⟨s, .float ft⟩

end StableHLO

end Axle
