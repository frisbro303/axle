import Tests.Run

/-! # The StableHLO Axle prints, as golden tests

That `f.hlo` is `f` is proven, but printing it as StableHLO is trusted (`Axle/Trusted/Lower.lean`),
so this file shows exactly what is printed for the functions of `Tests/Run.lean`, which together use
every primitive, and the build fails if the printed text changes. Review each expected text against
the StableHLO specification.

`printed` also checks that `f.stablehlo`, the text `f.run` runs, is the lowering of `f.hlo`, the
term `f.hlo_eq` is about, since `@[axle]` declares the text as a string. -/

open Lean Meta

namespace Axle.Tests.Ops

/-- The StableHLO module of the `@[axle]` function `f` in `ft`, checked to be `f.stablehlo ft`. -/
def printed (f : Name) (ft : HLO.FloatType := .f32) : MetaM Unit := do
  let d ← getConstInfoDefn (f ++ `hlo)
  let p := d.value
  let (ins, out) ← Axle.Compile.arity d.type
  let text ← HLO.lowerModule ft ins out p
  let ftE := mkConst (if ft matches .f32 then ``HLO.FloatType.f32 else ``HLO.FloatType.f64)
  let .lit (.strVal stored) ← whnf (mkApp (mkConst (f ++ `stablehlo)) ftE)
    | throwError "{f}.stablehlo is not a string"
  unless stored == text do
    throwError "{f}.stablehlo is not the lowering of {f}.hlo:\n{stored}\nbut\n{text}"
  IO.println text

end Axle.Tests.Ops

open Axle.Tests.Ops

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %1 = stablehlo.subtract %0, %arg2 : tensor<3xf32>
  %2 = stablehlo.dot_general %1, %1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %2 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.loss

/--
info: func.func @main(%arg0: tensor<4x3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0] : (tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<3x3xf32>
  %1 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %2 = stablehlo.subtract %0, %1 : tensor<3x3xf32>
  %3 = stablehlo.multiply %2, %2 : tensor<3x3xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %5 = stablehlo.dot_general %3, %4, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %6 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %7 = stablehlo.dot_general %5, %6, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %7 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.defect

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<3xf32>) -> (tensor<3x2xf32>) {
  %0 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<3xf32>) -> tensor<2x3xf32>
  %1 = stablehlo.transpose %0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %2 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<2xf32>) -> tensor<3x2xf32>
  %3 = stablehlo.multiply %1, %2 : tensor<3x2xf32>
  %4 = stablehlo.constant dense<0x3f000000> : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %6 = stablehlo.broadcast_in_dim %5, dims = [1] : (tensor<2xf32>) -> tensor<3x2xf32>
  %7 = stablehlo.add %3, %6 : tensor<3x2xf32>
  return %7 : tensor<3x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.outer

/--
info: func.func @main(%arg0: tensor<2x2x2xf32>, %arg1: tensor<2x2x2xf32>) -> (tensor<2x2x2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, batching_dims = [0] x [0], contracting_dims = [2] x [1] : (tensor<2x2x2xf32>, tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  return %0 : tensor<2x2x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.batched

/--
info: func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<f32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %1 = stablehlo.exponential %arg0 : tensor<3xf32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %3 = stablehlo.dot_general %1, %2, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %4 = stablehlo.divide %0, %3 : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %6 = stablehlo.multiply %5, %1 : tensor<3xf32>
  %7 = stablehlo.broadcast_in_dim %arg1, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %8 = stablehlo.multiply %7, %arg0 : tensor<3xf32>
  %9 = stablehlo.add %6, %8 : tensor<3xf32>
  return %9 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.soft

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.abs %arg0 : tensor<3xf32>
  %1 = stablehlo.sqrt %0 : tensor<3xf32>
  %2 = stablehlo.negate %arg0 : tensor<3xf32>
  %3 = stablehlo.subtract %1, %2 : tensor<3xf32>
  return %3 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.entrywise

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<3xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3e800000> : tensor<f32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %2 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %3 = stablehlo.subtract %2, %arg2 : tensor<3xf32>
  %4 = stablehlo.dot_general %arg0, %3, contracting_dims = [0] x [0] : (tensor<3x2xf32>, tensor<3xf32>) -> tensor<2xf32>
  %5 = stablehlo.add %4, %4 : tensor<2xf32>
  %6 = stablehlo.multiply %1, %5 : tensor<2xf32>
  %7 = stablehlo.subtract %arg1, %6 : tensor<2xf32>
  return %7 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.descend

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %1 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.exponential %1 : tensor<3x3xf32>
  %3 = stablehlo.multiply %0, %2 : tensor<3x3xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %5 = stablehlo.dot_general %3, %4, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  return %5 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradExp

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>) -> (tensor<2x2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %3 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %4 = stablehlo.multiply %2, %3 : tensor<2x2xf32>
  %5 = stablehlo.add %4, %4 : tensor<2x2xf32>
  return %5 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradW

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %1 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %2 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %3 = stablehlo.add %2, %0 : tensor<f32>
  %4 = stablehlo.sqrt %3 : tensor<f32>
  %5 = stablehlo.multiply %1, %4 : tensor<f32>
  %6 = stablehlo.divide %0, %5 : tensor<f32>
  %7 = stablehlo.broadcast_in_dim %6, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %8 = stablehlo.multiply %7, %arg0 : tensor<2xf32>
  %9 = stablehlo.add %8, %8 : tensor<2xf32>
  return %9 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradNorm

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %1 = stablehlo.exponential %arg0 : tensor<f32>
  %2 = stablehlo.add %0, %1 : tensor<f32>
  %3 = stablehlo.divide %0, %2 : tensor<f32>
  %4 = stablehlo.multiply %3, %1 : tensor<f32>
  %5 = stablehlo.multiply %2, %2 : tensor<f32>
  %6 = stablehlo.divide %1, %5 : tensor<f32>
  %7 = stablehlo.multiply %6, %1 : tensor<f32>
  %8 = stablehlo.negate %7 : tensor<f32>
  %9 = stablehlo.add %4, %8 : tensor<f32>
  return %9 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradDiv

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<[[0x3f800000, 0x00000000], [0x00000000, 0x3f800000]]> : tensor<2x2xf32>
  %1 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %2 = stablehlo.multiply %1, %1 : tensor<2x2xf32>
  %3 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %6 = stablehlo.add %2, %5 : tensor<2x2xf32>
  %7 = stablehlo.abs %6 : tensor<2x2xf32>
  %8 = stablehlo.divide %6, %7 : tensor<2x2xf32>
  %9 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %10 = stablehlo.broadcast_in_dim %9, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %11 = stablehlo.broadcast_in_dim %10, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %12 = stablehlo.multiply %11, %1 : tensor<2x2xf32>
  %13 = stablehlo.multiply %8, %12 : tensor<2x2xf32>
  %14 = stablehlo.multiply %0, %13 : tensor<2x2xf32>
  %15 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %16 = stablehlo.dot_general %14, %15, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  return %16 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradAbs

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %2 = stablehlo.broadcast_in_dim %1, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %3 = stablehlo.transpose %2, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %4 = stablehlo.transpose %3, dims = [0, 1, 3, 2] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %5 = stablehlo.transpose %4, dims = [1, 0, 2, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %6 = stablehlo.transpose %5, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %7 = stablehlo.constant dense<[[0x3f800000, 0x00000000], [0x00000000, 0x3f800000]]> : tensor<2x2xf32>
  %8 = stablehlo.broadcast_in_dim %7, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %9 = stablehlo.broadcast_in_dim %8, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %10 = stablehlo.broadcast_in_dim %9, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %11 = stablehlo.transpose %10, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %12 = stablehlo.transpose %11, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %13 = stablehlo.transpose %12, dims = [0, 2, 1, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %14 = stablehlo.transpose %13, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %15 = stablehlo.transpose %14, dims = [1, 0, 2, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %16 = stablehlo.transpose %10, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %17 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %18 = stablehlo.broadcast_in_dim %17, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %19 = stablehlo.broadcast_in_dim %18, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %20 = stablehlo.broadcast_in_dim %19, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %21 = stablehlo.broadcast_in_dim %20, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %22 = stablehlo.broadcast_in_dim %21, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %23 = stablehlo.multiply %16, %22 : tensor<2x2x2x2x2xf32>
  %24 = stablehlo.multiply %15, %23 : tensor<2x2x2x2x2xf32>
  %25 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %26 = stablehlo.broadcast_in_dim %25, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %27 = stablehlo.broadcast_in_dim %26, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %28 = stablehlo.broadcast_in_dim %27, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %29 = stablehlo.transpose %28, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %30 = stablehlo.transpose %29, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %31 = stablehlo.transpose %30, dims = [0, 2, 1, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %32 = stablehlo.dot_general %24, %31, batching_dims = [0, 1, 2, 3] x [0, 1, 2, 3], contracting_dims = [4] x [4] : (tensor<2x2x2x2x2xf32>, tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %33 = stablehlo.add %6, %32 : tensor<2x2x2x2xf32>
  %34 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %35 = stablehlo.dot_general %33, %34, contracting_dims = [3] x [0] : (tensor<2x2x2x2xf32>, tensor<2xf32>) -> tensor<2x2x2xf32>
  %36 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %37 = stablehlo.dot_general %35, %36, contracting_dims = [2] x [0] : (tensor<2x2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  return %37 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradMul

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %2 = stablehlo.multiply %1, %arg0 : tensor<3xf32>
  %3 = stablehlo.add %2, %2 : tensor<3xf32>
  return %3 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradScale

/--
info: func.func @main(%arg0: tensor<f64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0x3fb999999999999a> : tensor<f64>
  %1 = stablehlo.multiply %arg0, %0 : tensor<f64>
  return %1 : tensor<f64>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.tenth .f64

/--
info: func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0, 2] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %3 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %4 = stablehlo.broadcast_in_dim %3, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %5 = stablehlo.transpose %4, dims = [0, 2, 1] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %6 = stablehlo.multiply %1, %5 : tensor<3x3x3xf32>
  %7 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %8 = stablehlo.broadcast_in_dim %7, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %9 = stablehlo.exponential %8 : tensor<3x3x3xf32>
  %10 = stablehlo.multiply %6, %9 : tensor<3x3x3xf32>
  %11 = stablehlo.multiply %2, %10 : tensor<3x3x3xf32>
  %12 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %13 = stablehlo.dot_general %11, %12, contracting_dims = [2] x [0] : (tensor<3x3x3xf32>, tensor<3xf32>) -> tensor<3x3xf32>
  %14 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %15 = stablehlo.dot_general %13, %14, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  return %15 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpExp

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
  %1 = stablehlo.dot_general %0, %arg3, contracting_dims = [0] x [0] : (tensor<2x3xf32>, tensor<2xf32>) -> tensor<3xf32>
  %2 = stablehlo.dot_general %arg0, %1, contracting_dims = [0] x [0] : (tensor<3x2xf32>, tensor<3xf32>) -> tensor<2xf32>
  %3 = stablehlo.add %2, %2 : tensor<2xf32>
  return %3 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpLsq

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %1 = stablehlo.multiply %arg0, %arg1 : tensor<2xf32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %3 = stablehlo.dot_general %1, %2, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %4 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %5 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %6 = stablehlo.add %4, %5 : tensor<f32>
  %7 = stablehlo.sqrt %6 : tensor<f32>
  %8 = stablehlo.multiply %0, %7 : tensor<f32>
  %9 = stablehlo.multiply %8, %8 : tensor<f32>
  %10 = stablehlo.divide %3, %9 : tensor<f32>
  %11 = stablehlo.negate %10 : tensor<f32>
  %12 = stablehlo.multiply %0, %11 : tensor<f32>
  %13 = stablehlo.divide %12, %8 : tensor<f32>
  %14 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %15 = stablehlo.multiply %14, %arg0 : tensor<2xf32>
  %16 = stablehlo.add %15, %15 : tensor<2xf32>
  %17 = stablehlo.divide %5, %8 : tensor<f32>
  %18 = stablehlo.broadcast_in_dim %17, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %19 = stablehlo.multiply %18, %arg1 : tensor<2xf32>
  %20 = stablehlo.add %16, %19 : tensor<2xf32>
  %21 = stablehlo.add %20, %15 : tensor<2xf32>
  %22 = stablehlo.add %21, %15 : tensor<2xf32>
  %23 = stablehlo.add %22, %19 : tensor<2xf32>
  return %23 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpNorm

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %1 = stablehlo.multiply %arg0, %arg0 : tensor<f32>
  %2 = stablehlo.exponential %1 : tensor<f32>
  %3 = stablehlo.multiply %0, %arg0 : tensor<f32>
  %4 = stablehlo.multiply %2, %3 : tensor<f32>
  %5 = stablehlo.multiply %0, %4 : tensor<f32>
  %6 = stablehlo.multiply %3, %3 : tensor<f32>
  %7 = stablehlo.multiply %6, %2 : tensor<f32>
  %8 = stablehlo.multiply %7, %3 : tensor<f32>
  %9 = stablehlo.add %5, %8 : tensor<f32>
  %10 = stablehlo.multiply %3, %2 : tensor<f32>
  %11 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %12 = stablehlo.multiply %10, %11 : tensor<f32>
  %13 = stablehlo.multiply %0, %12 : tensor<f32>
  %14 = stablehlo.add %9, %13 : tensor<f32>
  %15 = stablehlo.multiply %0, %11 : tensor<f32>
  %16 = stablehlo.multiply %15, %2 : tensor<f32>
  %17 = stablehlo.multiply %16, %3 : tensor<f32>
  %18 = stablehlo.add %14, %17 : tensor<f32>
  return %18 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.third


/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.multiply %arg0, %arg0 : tensor<3xf32>
  %1 = stablehlo.multiply %0, %arg0 : tensor<3xf32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %3 = stablehlo.dot_general %1, %2, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %3 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.cube

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %2 = stablehlo.add %arg0, %1 : tensor<3xf32>
  %3 = stablehlo.multiply %2, %2 : tensor<3xf32>
  %4 = stablehlo.multiply %3, %2 : tensor<3xf32>
  return %4 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.powers

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<3xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<3x3xf32>) -> tensor<3x3xf32>
  %3 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %6 = stablehlo.broadcast_in_dim %5, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %7 = stablehlo.constant dense<0x40400000> : tensor<f32>
  %8 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %9 = stablehlo.broadcast_in_dim %8, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %10 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %11 = stablehlo.multiply %10, %10 : tensor<3x3xf32>
  %12 = stablehlo.multiply %9, %11 : tensor<3x3xf32>
  %13 = stablehlo.multiply %6, %12 : tensor<3x3xf32>
  %14 = stablehlo.multiply %3, %13 : tensor<3x3xf32>
  %15 = stablehlo.add %2, %14 : tensor<3x3xf32>
  %16 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %17 = stablehlo.dot_general %15, %16, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %18 = stablehlo.add %0, %17 : tensor<3xf32>
  return %18 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradCube

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %2 = stablehlo.constant dense<0x40a00000> : tensor<f32>
  %3 = stablehlo.multiply %arg0, %arg0 : tensor<f32>
  %4 = stablehlo.multiply %3, %arg0 : tensor<f32>
  %5 = stablehlo.multiply %4, %arg0 : tensor<f32>
  %6 = stablehlo.multiply %2, %5 : tensor<f32>
  %7 = stablehlo.multiply %1, %6 : tensor<f32>
  %8 = stablehlo.add %0, %7 : tensor<f32>
  %9 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %10 = stablehlo.negate %1 : tensor<f32>
  %11 = stablehlo.multiply %9, %10 : tensor<f32>
  %12 = stablehlo.constant dense<0x40800000> : tensor<f32>
  %13 = stablehlo.multiply %12, %4 : tensor<f32>
  %14 = stablehlo.multiply %11, %13 : tensor<f32>
  %15 = stablehlo.add %8, %14 : tensor<f32>
  return %15 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradFifth

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.constant dense<0x40800000> : tensor<f32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %3 = stablehlo.multiply %2, %2 : tensor<f32>
  %4 = stablehlo.multiply %1, %3 : tensor<f32>
  %5 = stablehlo.constant dense<0x40400000> : tensor<f32>
  %6 = stablehlo.multiply %arg0, %arg0 : tensor<f32>
  %7 = stablehlo.multiply %5, %6 : tensor<f32>
  %8 = stablehlo.multiply %4, %7 : tensor<f32>
  %9 = stablehlo.add %0, %8 : tensor<f32>
  return %9 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.secondQuartic
