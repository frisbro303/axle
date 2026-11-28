/-! # StableHLO's types

The types of StableHLO values Axle uses: ranked tensors with static shapes, of 32- or 64-bit floats,
booleans (`i1`) or 32-bit integers. This is the foundation of Axle and imports nothing but Lean's
core library. -/

namespace Axle

/-- The dimensions of a tensor, outermost first. -/
abbrev Shape := List Nat

/-- The number of entries of a tensor of shape `s`. -/
abbrev Shape.size (s : Shape) : Nat := s.prod

namespace StableHLO

/-- The element types of tensors. -/
inductive ElemType where
  /-- 32-bit IEEE floats. -/
  | f32
  /-- 64-bit IEEE floats. -/
  | f64
  /-- Booleans. -/
  | i1
  /-- 32-bit signed integers. -/
  | i32
  deriving DecidableEq, Repr

/-- A literal of element type `e`, as Lean represents it. -/
@[reducible] def ElemType.Lit : ElemType → Type
  | .f32 => Float32
  | .f64 => Float
  | .i1 => Bool
  | .i32 => Int32

/-- The floating-point element types, in which Axle's programs compute. -/
inductive FloatType where
  /-- 32-bit IEEE floats. -/
  | f32
  /-- 64-bit IEEE floats. -/
  | f64
  deriving DecidableEq, Repr

/-- The element type of a floating-point type. -/
def FloatType.elem : FloatType → ElemType
  | .f32 => .f32
  | .f64 => .f64

/-- The type of a tensor: its shape and its element type. -/
structure TensorType where
  /-- The dimensions. -/
  shape : Shape
  /-- The type of the entries. -/
  elem : ElemType
  deriving DecidableEq, Repr

/-- The type of a scalar of element type `e` (a tensor of shape `[]`). -/
abbrev TensorType.scalar (e : ElemType) : TensorType := ⟨[], e⟩

end StableHLO

end Axle
