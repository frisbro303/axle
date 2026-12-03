import Axle

/-! # The StableHLO Axle prints, as golden tests

Compiling is proven correct, but printing the typed StableHLO as text is trusted, so this file shows
exactly what is printed for every operation, for loops and for shared values, in `f32` and `f64`,
and the build fails if the printed text changes. Review each expected text against the StableHLO
specification. The programs are built directly, so these tests do not depend on `@[jit]`. No PJRT
plugin is needed. -/

open Axle StableHLO

namespace Axle.Tests

/-- The innermost variable: input `0`, or the value `share` binds. -/
def v0 {Γ : Ctx} {s : Shape} : Expr (.tensor s :: Γ) s := .var .here

/-- The second variable: input `1`, or a loop's state. -/
def v1 {Γ : Ctx} {k : Kind} {s : Shape} : Expr (k :: .tensor s :: Γ) s := .var (.there .here)

/-- The third variable: input `2`, or input `0` in a loop's step. -/
def v2 {Γ : Ctx} {k k' : Kind} {s : Shape} : Expr (k :: k' :: .tensor s :: Γ) s :=
  .var (.there (.there .here))

def opConst : Program [] [[2]] := .one (.cst [2] (1 / 2))
def opEye : Program [] [[2, 2]] := .one (.op (.eye 2) .nil)
def opNeg : Program [[2]] [[2]] := .one (.un .negate v0)
def opAbs : Program [[2]] [[2]] := .one (.un .abs v0)
def opSqrt : Program [[2]] [[2]] := .one (.un .sqrt v0)
def opExp : Program [[2]] [[2]] := .one (.un .exponential v0)
def opSign : Program [[2]] [[2]] := .one (.un .sign v0)
def opAdd : Program [[2], [2]] [[2]] := .one (.bin .add v0 v1)
def opSub : Program [[2], [2]] [[2]] := .one (.bin .subtract v0 v1)
def opMul : Program [[2], [2]] [[2]] := .one (.bin .multiply v0 v1)
def opDiv : Program [[2], [2]] [[2]] := .one (.bin .divide v0 v1)
def opScale : Program [[], [2]] [[2]] :=
  .one (.bin .multiply (.op (.broadcast [2] []) (.cons v0 .nil)) v1)
def opMatmul : Program [[2, 3], [3, 4]] [[2, 4]] :=
  .one (.op (.contract [] [2] [3] [4] false false) (.cons v0 (.cons v1 .nil)))
def opMulVec : Program [[2, 3], [3]] [[2]] :=
  .one (.op (.contract [] [2] [3] [] false false) (.cons v0 (.cons v1 .nil)))
def opDot : Program [[3], [3]] [[]] := .one (.op (.contract [] [] [3] [] false false) (.cons v0 (.cons v1 .nil)))
def opTranspose : Program [[2, 3]] [[3, 2]] := .one (.op (.transpose [] [2] [3]) (.cons v0 .nil))
def opSum : Program [[2, 3]] [[]] := .one (.op (.sum [] [2, 3]) (.cons v0 .nil))
def opReshape : Program [[2, 3]] [[6]] := .one (.op (.reshape [2, 3] [6] rfl) (.cons v0 .nil))

/-- Matrix products of two batches of matrices, one per batch position. -/
def opBatchMatmul : Program [[5, 2, 3], [5, 3, 4]] [[5, 2, 4]] :=
  .one (.op (.contract [5] [2] [3] [4] false false) (.cons v0 (.cons v1 .nil)))

/-- `Aᵀ B`: the first operand holds its contracting dimension first. -/
def opMatmulTN : Program [[3, 2], [3, 4]] [[2, 4]] :=
  .one (.op (.contract [] [2] [3] [4] true false) (.cons v0 (.cons v1 .nil)))

/-- `A Bᵀ`: the second operand holds its contracting dimension last. -/
def opMatmulNT : Program [[2, 3], [4, 3]] [[2, 4]] :=
  .one (.op (.contract [] [2] [3] [4] false true) (.cons v0 (.cons v1 .nil)))

/-- `Aᵀ Bᵀ` for each of a batch of pairs of matrices. -/
def opBatchMatmulTT : Program [[5, 3, 2], [5, 4, 3]] [[5, 2, 4]] :=
  .one (.op (.contract [5] [2] [3] [4] true true) (.cons v0 (.cons v1 .nil)))

/-- A batch of matrices, each transposed. -/
def opBatchTranspose : Program [[5, 2, 3]] [[5, 3, 2]] := .one (.op (.transpose [5] [2] [3]) (.cons v0 .nil))

/-- `M x + b`. -/
def affine : Program [[2, 2], [2], [2]] [[2]] :=
  .one (.bin .add (.op (.contract [] [2] [2] [] false false) (.cons v0 (.cons v1 .nil))) v2)

/-- `y ← y + Xᵢ`: a loop over the rows of a matrix. -/
def rowSum : Program [[3, 2]] [[2]] :=
  .one (.loop 3 (.cst [2] 0) (.bin .add v1 (.index (v2 (s := [3, 2])) .here)))

/-- `y ← y + tᵢ`: a loop over the entries of a vector. -/
def runningSum : Program [[5], []] [[]] :=
  .one (.loop 5 v1 (.bin .add v1 (.index (v2 (s := [5])) .here)))

/-- `v ⊙ v` computed once and used twice. -/
def shared : Program [[3]] [[]] :=
  .one (.share (t := [3]) (.bin .multiply v0 v0)
    (.bin .add (.op (.sum [] [3]) (.cons v0 .nil)) (.op (.contract [] [] [3] [] false false) (.cons v0 (.cons v0 .nil)))))

/-! ## Each operation -/

/--
info: func.func @main() -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3f000000> : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opConst.stablehlo (ft := .f32))

/--
info: func.func @main() -> (tensor<2x2xf32>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3f800000> : tensor<2x2xf32>
  %4 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32>
  %5 = stablehlo.select %2, %3, %4 : tensor<2x2xi1>, tensor<2x2xf32>
  return %5 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval IO.println (opEye.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.negate %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opNeg.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.abs %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opAbs.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.sqrt %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opSqrt.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.exponential %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opExp.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.sign %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opSign.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.add %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opAdd.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opSub.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opMul.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opDiv.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<f32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %1 = stablehlo.multiply %0, %arg1 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opScale.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> (tensor<2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
-/
#guard_msgs in #eval IO.println (opMatmul.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opMulVec.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %0 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (opDot.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}
-/
#guard_msgs in #eval IO.println (opTranspose.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x3f800000> : tensor<2x3xf32>
  %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [0, 1] x [0, 1] : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<f32>
  %2 = stablehlo.reshape %1 : (tensor<f32>) -> tensor<f32>
  return %2 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (opSum.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<6xf32>) {
  %0 = stablehlo.reshape %arg0 : (tensor<2x3xf32>) -> tensor<6xf32>
  return %0 : tensor<6xf32>
}
-/
#guard_msgs in #eval IO.println (opReshape.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<5x2x3xf32>, %arg1: tensor<5x3x4xf32>) -> (tensor<5x2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<5x2x3xf32>, tensor<5x3x4xf32>) -> tensor<5x2x4xf32>
  return %0 : tensor<5x2x4xf32>
}
-/
#guard_msgs in #eval IO.println (opBatchMatmul.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3x4xf32>) -> (tensor<2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [0] : (tensor<3x2xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
-/
#guard_msgs in #eval IO.println (opMatmulTN.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<4x3xf32>) -> (tensor<2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [1] : (tensor<2x3xf32>, tensor<4x3xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
-/
#guard_msgs in #eval IO.println (opMatmulNT.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<5x3x2xf32>, %arg1: tensor<5x4x3xf32>) -> (tensor<5x2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [1] x [2] : (tensor<5x3x2xf32>, tensor<5x4x3xf32>) -> tensor<5x2x4xf32>
  return %0 : tensor<5x2x4xf32>
}
-/
#guard_msgs in #eval IO.println (opBatchMatmulTT.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<5x2x3xf32>) -> (tensor<5x3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<5x2x3xf32>) -> tensor<5x3x2xf32>
  return %0 : tensor<5x3x2xf32>
}
-/
#guard_msgs in #eval IO.println (opBatchTranspose.stablehlo (ft := .f32))

/-! ## In `f64` -/

/--
info: func.func @main() -> (tensor<2xf64>) {
  %0 = stablehlo.constant dense<0x3fe0000000000000> : tensor<2xf64>
  return %0 : tensor<2xf64>
}
-/
#guard_msgs in #eval IO.println (opConst.stablehlo (ft := .f64))

/--
info: func.func @main() -> (tensor<2x2xf64>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3ff0000000000000> : tensor<2x2xf64>
  %4 = stablehlo.constant dense<0x0000000000000000> : tensor<2x2xf64>
  %5 = stablehlo.select %2, %3, %4 : tensor<2x2xi1>, tensor<2x2xf64>
  return %5 : tensor<2x2xf64>
}
-/
#guard_msgs in #eval IO.println (opEye.stablehlo (ft := .f64))

/--
info: func.func @main(%arg0: tensor<2x3xf64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0x3ff0000000000000> : tensor<2x3xf64>
  %1 = stablehlo.dot_general %arg0, %0, contracting_dims = [0, 1] x [0, 1] : (tensor<2x3xf64>, tensor<2x3xf64>) -> tensor<f64>
  %2 = stablehlo.reshape %1 : (tensor<f64>) -> tensor<f64>
  return %2 : tensor<f64>
}
-/
#guard_msgs in #eval IO.println (opSum.stablehlo (ft := .f64))

/-! ## Programs, loops and sharing -/

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (affine.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<3x2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.constant dense<0> : tensor<i32>
  %2:2 = stablehlo.while(%3 = %1, %4 = %0) : tensor<i32>, tensor<2xf32>
  cond {
    %5 = stablehlo.constant dense<3> : tensor<i32>
    %6 = stablehlo.compare LT, %3, %5, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %6 : tensor<i1>
  } do {
    %7 = stablehlo.constant dense<0> : tensor<i32>
    %8 = stablehlo.dynamic_slice %arg0, %3, %7, sizes = [1, 2] : (tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %9 = stablehlo.reshape %8 : (tensor<1x2xf32>) -> tensor<2xf32>
    %10 = stablehlo.add %4, %9 : tensor<2xf32>
    %11 = stablehlo.constant dense<1> : tensor<i32>
    %12 = stablehlo.add %3, %11 : tensor<i32>
    stablehlo.return %12, %10 : tensor<i32>, tensor<2xf32>
  }
  return %2#1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (rowSum.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<5xf32>, %arg1: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f32>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.constant dense<0> : tensor<i32>
    %7 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf32>, tensor<i32>) -> tensor<1xf32>
    %8 = stablehlo.reshape %7 : (tensor<1xf32>) -> tensor<f32>
    %9 = stablehlo.add %3, %8 : tensor<f32>
    %10 = stablehlo.constant dense<1> : tensor<i32>
    %11 = stablehlo.add %2, %10 : tensor<i32>
    stablehlo.return %11, %9 : tensor<i32>, tensor<f32>
  }
  return %1#1 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (runningSum.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
  %1 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %2 = stablehlo.dot_general %0, %1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %3 = stablehlo.reshape %2 : (tensor<f32>) -> tensor<f32>
  %4 = stablehlo.dot_general %0, %0, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %5 = stablehlo.add %3, %4 : tensor<f32>
  return %5 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (shared.stablehlo (ft := .f32))

/--
info: func.func @main(%arg0: tensor<5xf64>, %arg1: tensor<f64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f64>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.constant dense<0> : tensor<i32>
    %7 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf64>, tensor<i32>) -> tensor<1xf64>
    %8 = stablehlo.reshape %7 : (tensor<1xf64>) -> tensor<f64>
    %9 = stablehlo.add %3, %8 : tensor<f64>
    %10 = stablehlo.constant dense<1> : tensor<i32>
    %11 = stablehlo.add %2, %10 : tensor<i32>
    stablehlo.return %11, %9 : tensor<i32>, tensor<f64>
  }
  return %1#1 : tensor<f64>
}
-/
#guard_msgs in #eval IO.println (runningSum.stablehlo (ft := .f64))

/-! ## Every operation is printed

The printer is trusted, so every operation it can print is reviewed here: the build fails if an
operation of the model of StableHLO (`Op`), with each entrywise function, comparison and reduction,
or an operation of programs (`FOp`), is in no program above. An operation nothing prints should be
removed from the trusted base instead. -/

/-- The kind of an operation of the model: its constructor, and which function it applies. -/
def opKind {ins : List TensorType} {t : TensorType} : Op ins t → String
  | .constant .. => "constant"
  | .iota .. => "iota"
  | .unary f .. => s!"unary {reprStr f}"
  | .binary f .. => s!"binary {reprStr f}"
  | .compare d .. => s!"compare {reprStr d}"
  | .select .. => "select"
  | .broadcast .. => "broadcast"
  | .dotGeneral .. => "dotGeneral"
  | .transpose .. => "transpose"
  | .dynamicSlice .. => "dynamicSlice"
  | .reshape .. => "reshape"

/-- The kinds of operations a StableHLO program applies. -/
def progKinds {Γ : Scope} {r : List TensorType} : Prog Γ r → List String
  | .ret _ => []
  | .op o _ body => opKind o :: progKinds body
  | .loop _ _ step body => progKinds step ++ progKinds body

/-- The kind of an operation of programs. -/
def fopKind {ins : List Shape} {t : Shape} : FOp ins t → String
  | .const .. => "const"
  | .eye .. => "eye"
  | .unary f .. => s!"unary {reprStr f}"
  | .binary f .. => s!"binary {reprStr f}"
  | .broadcast .. => "broadcast"
  | .contract .. => "contract"
  | .transpose .. => "transpose"
  | .sum .. => "sum"
  | .reshape .. => "reshape"

mutual

/-- The kinds of operations, loops, shared values and reads an expression has. -/
def exprKinds {Γ : Ctx} {s : Shape} : Expr Γ s → List String
  | .var _ => []
  | .op o args => fopKind o :: exprsKinds args
  | .index a _ => "index" :: exprKinds a
  | .share v body => "share" :: exprKinds v ++ exprKinds body
  | .loop _ init step => "loop" :: exprKinds init ++ exprKinds step

/-- The kinds in several expressions. -/
def exprsKinds {Γ : Ctx} {ss : List Shape} : Exprs Γ ss → List String
  | .nil => []
  | .cons e es => exprKinds e ++ exprsKinds es

end

/-- The kinds in a body. -/
def bodyKinds {Γ : Ctx} {outs : List Shape} : Body Γ outs → List String
  | .ret es => exprsKinds es
  | .share v b => "share" :: exprKinds v ++ bodyKinds b

/-- The kinds of a program, as an expression and, compiled, in StableHLO. -/
def kinds {ins outs : List Shape} (P : Program ins outs) : List String × List String :=
  (bodyKinds P.body, match P.compile .f32 with | some p => progKinds p | none => [])

/-- Every program above. -/
def golden : List (List String × List String) :=
  [kinds opConst, kinds opEye, kinds opNeg, kinds opAbs, kinds opSqrt, kinds opExp, kinds opSign,
   kinds opAdd, kinds opSub, kinds opMul, kinds opDiv, kinds opScale, kinds opMatmul,
   kinds opMulVec, kinds opDot, kinds opTranspose, kinds opSum, kinds opReshape, kinds affine,
   kinds rowSum, kinds runningSum, kinds shared, kinds opBatchMatmul, kinds opBatchTranspose,
   kinds opMatmulTN, kinds opMatmulNT, kinds opBatchMatmulTT]

open Lean in
/-- The constructors of an inductive type, as `reprStr` writes them. -/
def ctors (ty : Name) : CoreM (List String) := do
  let .inductInfo i ← getConstInfo ty | throwError "{ty} is not an inductive type"
  return i.ctors.map toString

open Lean in
/-- Each kind of constructor of `ty`, with the constructors of the type `expand` names for it. -/
def kindsOf (ty : Name) (expand : String → Option Name) : CoreM (List String) := do
  let mut out := []
  for c in ← ctors ty do
    let c := (c.splitOn ".").getLast!
    match expand c with
    | some t =>
      let cs ← ctors t
      out := out ++ cs.map (c ++ " " ++ ·)
    | none => out := out ++ [c]
  return out

/-- The type whose constructors an operation of the model is applied to, if any. -/
def primitiveArg : String → Option Lean.Name
  | "unary" => some ``UnaryFn
  | "binary" => some ``BinaryFn
  | "compare" => some ``CompareDir
  | _ => none

open Lean in
/-- **The primitives of the model**: every operation of StableHLO, with each entrywise function and
comparison, as `opKind` names them. -/
def primitives : CoreM (List String) := kindsOf ``Op primitiveArg

open Lean in
/-- Every kind of operation, of the model and of programs, that no program above has. -/
def unprinted : CoreM (List String) := do
  let fns (c : String) (ty : Name) := return (← ctors ty).map (c ++ " " ++ ·)
  let named (ty : Name) (expand : String → CoreM (List String)) : CoreM (List String) := do
    let mut out := []
    for c in ← ctors ty do
      out := out ++ (← expand (c.splitOn ".").getLast!)
    return out
  let ops ← primitives
  let fops ← named ``FOp fun c => match c with
    | "unary" => fns c ``UnaryFn | "binary" => fns c ``BinaryFn | _ => return [c]
  let exprs := ["index", "share", "loop"]
  let seenOps := golden.flatMap (·.2)
  let seenExprs := golden.flatMap (·.1)
  return (ops.filter (!seenOps.contains ·)).map ("StableHLO " ++ ·) ++
    ((fops ++ exprs).filter (!seenExprs.contains ·)).map ("program " ++ ·)

/-- info: [] -/
#guard_msgs in #eval unprinted

end Axle.Tests
