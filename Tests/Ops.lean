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
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<4x3xf32>) -> tensor<3x4xf32>
  %1 = stablehlo.dot_general %0, %arg0, contracting_dims = [1] x [0] : (tensor<3x4xf32>, tensor<4x3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %3 = stablehlo.subtract %1, %2 : tensor<3x3xf32>
  %4 = stablehlo.multiply %3, %3 : tensor<3x3xf32>
  %5 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %6 = stablehlo.dot_general %4, %5, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %7 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %8 = stablehlo.dot_general %6, %7, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %8 : tensor<f32>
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
  %2 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %3 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %6 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %7 = stablehlo.subtract %6, %arg2 : tensor<3xf32>
  %8 = stablehlo.multiply %5, %7 : tensor<3xf32>
  %9 = stablehlo.dot_general %3, %8, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32>
  %10 = stablehlo.add %2, %9 : tensor<2xf32>
  %11 = stablehlo.add %10, %9 : tensor<2xf32>
  %12 = stablehlo.multiply %1, %11 : tensor<2xf32>
  %13 = stablehlo.subtract %arg1, %12 : tensor<2xf32>
  return %13 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.descend

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<3xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<3x3xf32>) -> tensor<3x3xf32>
  %3 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %6 = stablehlo.broadcast_in_dim %5, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %7 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %8 = stablehlo.exponential %7 : tensor<3x3xf32>
  %9 = stablehlo.multiply %6, %8 : tensor<3x3xf32>
  %10 = stablehlo.multiply %3, %9 : tensor<3x3xf32>
  %11 = stablehlo.add %2, %10 : tensor<3x3xf32>
  %12 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %13 = stablehlo.dot_general %11, %12, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %14 = stablehlo.add %0, %13 : tensor<3xf32>
  return %14 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradExp

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>) -> (tensor<2x2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32>
  %1 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %2 = stablehlo.broadcast_in_dim %1, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %3 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %4 = stablehlo.multiply %2, %3 : tensor<2xf32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %6 = stablehlo.transpose %5, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %7 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %8 = stablehlo.multiply %6, %7 : tensor<2x2xf32>
  %9 = stablehlo.add %0, %8 : tensor<2x2xf32>
  %10 = stablehlo.add %9, %8 : tensor<2x2xf32>
  return %10 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradW

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %2 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %3 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %4 = stablehlo.add %3, %1 : tensor<f32>
  %5 = stablehlo.sqrt %4 : tensor<f32>
  %6 = stablehlo.multiply %2, %5 : tensor<f32>
  %7 = stablehlo.divide %1, %6 : tensor<f32>
  %8 = stablehlo.broadcast_in_dim %7, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %9 = stablehlo.multiply %8, %arg0 : tensor<2xf32>
  %10 = stablehlo.add %0, %9 : tensor<2xf32>
  %11 = stablehlo.add %10, %9 : tensor<2xf32>
  return %11 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradNorm

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %2 = stablehlo.exponential %arg0 : tensor<f32>
  %3 = stablehlo.add %1, %2 : tensor<f32>
  %4 = stablehlo.divide %1, %3 : tensor<f32>
  %5 = stablehlo.multiply %4, %2 : tensor<f32>
  %6 = stablehlo.add %0, %5 : tensor<f32>
  %7 = stablehlo.multiply %1, %2 : tensor<f32>
  %8 = stablehlo.multiply %3, %3 : tensor<f32>
  %9 = stablehlo.divide %7, %8 : tensor<f32>
  %10 = stablehlo.negate %9 : tensor<f32>
  %11 = stablehlo.multiply %10, %2 : tensor<f32>
  %12 = stablehlo.add %6, %11 : tensor<f32>
  return %12 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradDiv

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %3 = stablehlo.constant dense<[[0x3f800000, 0x00000000], [0x00000000, 0x3f800000]]> : tensor<2x2xf32>
  %4 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %5 = stablehlo.broadcast_in_dim %4, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %6 = stablehlo.broadcast_in_dim %5, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %7 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %8 = stablehlo.multiply %7, %7 : tensor<2x2xf32>
  %9 = stablehlo.add %8, %6 : tensor<2x2xf32>
  %10 = stablehlo.abs %9 : tensor<2x2xf32>
  %11 = stablehlo.divide %9, %10 : tensor<2x2xf32>
  %12 = stablehlo.multiply %6, %11 : tensor<2x2xf32>
  %13 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %14 = stablehlo.broadcast_in_dim %13, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %15 = stablehlo.broadcast_in_dim %14, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %16 = stablehlo.multiply %15, %7 : tensor<2x2xf32>
  %17 = stablehlo.multiply %12, %16 : tensor<2x2xf32>
  %18 = stablehlo.multiply %3, %17 : tensor<2x2xf32>
  %19 = stablehlo.add %2, %18 : tensor<2x2xf32>
  %20 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %21 = stablehlo.dot_general %19, %20, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %22 = stablehlo.add %0, %21 : tensor<2xf32>
  return %22 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradAbs

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xf32>) -> (tensor<2x2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0, 2] : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  %3 = stablehlo.transpose %2, dims = [0, 2, 1] : (tensor<2x2x2xf32>) -> tensor<2x2x2xf32>
  %4 = stablehlo.broadcast_in_dim %1, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %5 = stablehlo.transpose %4, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %6 = stablehlo.transpose %5, dims = [0, 1, 3, 2] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %7 = stablehlo.transpose %6, dims = [1, 0, 2, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %8 = stablehlo.transpose %7, dims = [0, 2, 1, 3] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %9 = stablehlo.constant dense<[[0x3f800000, 0x00000000], [0x00000000, 0x3f800000]]> : tensor<2x2xf32>
  %10 = stablehlo.broadcast_in_dim %9, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %11 = stablehlo.broadcast_in_dim %10, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %12 = stablehlo.broadcast_in_dim %11, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %13 = stablehlo.transpose %12, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %14 = stablehlo.transpose %13, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %15 = stablehlo.transpose %14, dims = [0, 2, 1, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %16 = stablehlo.transpose %15, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %17 = stablehlo.transpose %16, dims = [1, 0, 2, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %18 = stablehlo.transpose %12, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %19 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %20 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %21 = stablehlo.broadcast_in_dim %20, dims = [1] : (tensor<2xf32>) -> tensor<2x2xf32>
  %22 = stablehlo.broadcast_in_dim %21, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %23 = stablehlo.broadcast_in_dim %22, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %24 = stablehlo.broadcast_in_dim %23, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %25 = stablehlo.multiply %18, %24 : tensor<2x2x2x2x2xf32>
  %26 = stablehlo.multiply %17, %25 : tensor<2x2x2x2x2xf32>
  %27 = stablehlo.transpose %arg1, dims = [1, 0] : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %28 = stablehlo.broadcast_in_dim %27, dims = [1, 2] : (tensor<2x2xf32>) -> tensor<2x2x2xf32>
  %29 = stablehlo.broadcast_in_dim %28, dims = [1, 2, 3] : (tensor<2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %30 = stablehlo.broadcast_in_dim %29, dims = [1, 2, 3, 4] : (tensor<2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %31 = stablehlo.transpose %30, dims = [0, 1, 2, 4, 3] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %32 = stablehlo.transpose %31, dims = [0, 1, 3, 2, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %33 = stablehlo.transpose %32, dims = [0, 2, 1, 3, 4] : (tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2x2xf32>
  %34 = stablehlo.dot_general %26, %33, batching_dims = [0, 1, 2, 3] x [0, 1, 2, 3], contracting_dims = [4] x [4] : (tensor<2x2x2x2x2xf32>, tensor<2x2x2x2x2xf32>) -> tensor<2x2x2x2xf32>
  %35 = stablehlo.add %8, %34 : tensor<2x2x2x2xf32>
  %36 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %37 = stablehlo.dot_general %35, %36, contracting_dims = [3] x [0] : (tensor<2x2x2x2xf32>, tensor<2xf32>) -> tensor<2x2x2xf32>
  %38 = stablehlo.add %3, %37 : tensor<2x2x2xf32>
  %39 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %40 = stablehlo.dot_general %38, %39, contracting_dims = [2] x [0] : (tensor<2x2x2xf32>, tensor<2xf32>) -> tensor<2x2xf32>
  %41 = stablehlo.add %0, %40 : tensor<2x2xf32>
  return %41 : tensor<2x2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.gradMul

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<3xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<3xf32>
  %1 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %3 = stablehlo.multiply %1, %2 : tensor<f32>
  %4 = stablehlo.broadcast_in_dim %3, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %5 = stablehlo.multiply %4, %arg0 : tensor<3xf32>
  %6 = stablehlo.add %0, %5 : tensor<3xf32>
  %7 = stablehlo.add %6, %5 : tensor<3xf32>
  return %7 : tensor<3xf32>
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
  %0 = stablehlo.constant dense<0x00000000> : tensor<3xf32>
  %1 = stablehlo.broadcast_in_dim %0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %2 = stablehlo.transpose %1, dims = [1, 0] : (tensor<3x3xf32>) -> tensor<3x3xf32>
  %3 = stablehlo.broadcast_in_dim %1, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %4 = stablehlo.transpose %3, dims = [0, 2, 1] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %5 = stablehlo.transpose %4, dims = [1, 0, 2] : (tensor<3x3x3xf32>) -> tensor<3x3x3xf32>
  %6 = stablehlo.broadcast_in_dim %3, dims = [1, 2, 3] : (tensor<3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %7 = stablehlo.transpose %6, dims = [0, 1, 3, 2] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %8 = stablehlo.transpose %7, dims = [0, 2, 1, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %9 = stablehlo.transpose %8, dims = [1, 0, 2, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %10 = stablehlo.constant dense<[[0x3f800000, 0x00000000, 0x00000000], [0x00000000, 0x3f800000, 0x00000000], [0x00000000, 0x00000000, 0x3f800000]]> : tensor<3x3xf32>
  %11 = stablehlo.broadcast_in_dim %10, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %12 = stablehlo.broadcast_in_dim %11, dims = [1, 2, 3] : (tensor<3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %13 = stablehlo.transpose %12, dims = [0, 2, 1, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %14 = stablehlo.transpose %13, dims = [0, 1, 3, 2] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %15 = stablehlo.transpose %14, dims = [1, 0, 2, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %16 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %17 = stablehlo.broadcast_in_dim %16, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %18 = stablehlo.broadcast_in_dim %17, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %19 = stablehlo.broadcast_in_dim %18, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %20 = stablehlo.broadcast_in_dim %19, dims = [1, 2, 3] : (tensor<3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %21 = stablehlo.transpose %12, dims = [0, 1, 3, 2] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %22 = stablehlo.transpose %21, dims = [0, 2, 1, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %23 = stablehlo.multiply %17, %arg1 : tensor<3xf32>
  %24 = stablehlo.broadcast_in_dim %23, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %25 = stablehlo.broadcast_in_dim %24, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %26 = stablehlo.broadcast_in_dim %25, dims = [1, 2, 3] : (tensor<3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %27 = stablehlo.transpose %26, dims = [0, 1, 3, 2] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %28 = stablehlo.transpose %27, dims = [0, 2, 1, 3] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %29 = stablehlo.multiply %22, %28 : tensor<3x3x3x3xf32>
  %30 = stablehlo.multiply %21, %29 : tensor<3x3x3x3xf32>
  %31 = stablehlo.multiply %20, %30 : tensor<3x3x3x3xf32>
  %32 = stablehlo.broadcast_in_dim %arg0, dims = [1] : (tensor<3xf32>) -> tensor<3x3xf32>
  %33 = stablehlo.broadcast_in_dim %32, dims = [1, 2] : (tensor<3x3xf32>) -> tensor<3x3x3xf32>
  %34 = stablehlo.broadcast_in_dim %33, dims = [1, 2, 3] : (tensor<3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %35 = stablehlo.transpose %34, dims = [0, 1, 3, 2] : (tensor<3x3x3x3xf32>) -> tensor<3x3x3x3xf32>
  %36 = stablehlo.exponential %35 : tensor<3x3x3x3xf32>
  %37 = stablehlo.multiply %31, %36 : tensor<3x3x3x3xf32>
  %38 = stablehlo.multiply %15, %37 : tensor<3x3x3x3xf32>
  %39 = stablehlo.add %9, %38 : tensor<3x3x3x3xf32>
  %40 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %41 = stablehlo.dot_general %39, %40, contracting_dims = [3] x [0] : (tensor<3x3x3x3xf32>, tensor<3xf32>) -> tensor<3x3x3xf32>
  %42 = stablehlo.add %5, %41 : tensor<3x3x3xf32>
  %43 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %44 = stablehlo.dot_general %42, %43, contracting_dims = [2] x [0] : (tensor<3x3x3xf32>, tensor<3xf32>) -> tensor<3x3xf32>
  %45 = stablehlo.add %2, %44 : tensor<3x3xf32>
  %46 = stablehlo.constant dense<0x3f800000> : tensor<3xf32>
  %47 = stablehlo.dot_general %45, %46, contracting_dims = [1] x [0] : (tensor<3x3xf32>, tensor<3xf32>) -> tensor<3xf32>
  %48 = stablehlo.add %0, %47 : tensor<3xf32>
  return %48 : tensor<3xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpExp

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<3xf32>, %arg2: tensor<2xf32>, %arg3: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<3x2xf32>) -> tensor<2x3xf32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<3xf32>
  %4 = stablehlo.transpose %1, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  %5 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %6 = stablehlo.multiply %5, %arg3 : tensor<2xf32>
  %7 = stablehlo.dot_general %4, %6, contracting_dims = [1] x [0] : (tensor<3x2xf32>, tensor<2xf32>) -> tensor<3xf32>
  %8 = stablehlo.multiply %3, %7 : tensor<3xf32>
  %9 = stablehlo.dot_general %1, %8, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32>
  %10 = stablehlo.add %0, %9 : tensor<2xf32>
  %11 = stablehlo.add %10, %9 : tensor<2xf32>
  return %11 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpLsq

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32>
  %1 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %3 = stablehlo.broadcast_in_dim %2, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %4 = stablehlo.multiply %3, %arg1 : tensor<2xf32>
  %5 = stablehlo.multiply %arg0, %4 : tensor<2xf32>
  %6 = stablehlo.constant dense<0x3f800000> : tensor<2xf32>
  %7 = stablehlo.dot_general %5, %6, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %8 = stablehlo.multiply %7, %2 : tensor<f32>
  %9 = stablehlo.dot_general %arg0, %arg0, contracting_dims = [0] x [0] : (tensor<2xf32>, tensor<2xf32>) -> tensor<f32>
  %10 = stablehlo.add %9, %2 : tensor<f32>
  %11 = stablehlo.sqrt %10 : tensor<f32>
  %12 = stablehlo.multiply %1, %11 : tensor<f32>
  %13 = stablehlo.multiply %12, %12 : tensor<f32>
  %14 = stablehlo.divide %8, %13 : tensor<f32>
  %15 = stablehlo.negate %14 : tensor<f32>
  %16 = stablehlo.multiply %1, %15 : tensor<f32>
  %17 = stablehlo.divide %16, %12 : tensor<f32>
  %18 = stablehlo.broadcast_in_dim %17, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %19 = stablehlo.multiply %18, %arg0 : tensor<2xf32>
  %20 = stablehlo.add %0, %19 : tensor<2xf32>
  %21 = stablehlo.add %20, %19 : tensor<2xf32>
  %22 = stablehlo.divide %2, %12 : tensor<f32>
  %23 = stablehlo.broadcast_in_dim %22, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %24 = stablehlo.multiply %23, %4 : tensor<2xf32>
  %25 = stablehlo.add %21, %24 : tensor<2xf32>
  %26 = stablehlo.add %25, %19 : tensor<2xf32>
  %27 = stablehlo.add %26, %19 : tensor<2xf32>
  %28 = stablehlo.add %27, %24 : tensor<2xf32>
  return %28 : tensor<2xf32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.hvpNorm

/--
info: func.func @main(%arg0: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.constant dense<0x40000000> : tensor<f32>
  %2 = stablehlo.constant dense<0x3f800000> : tensor<f32>
  %3 = stablehlo.multiply %arg0, %arg0 : tensor<f32>
  %4 = stablehlo.exponential %3 : tensor<f32>
  %5 = stablehlo.multiply %1, %arg0 : tensor<f32>
  %6 = stablehlo.multiply %5, %2 : tensor<f32>
  %7 = stablehlo.multiply %4, %6 : tensor<f32>
  %8 = stablehlo.multiply %2, %7 : tensor<f32>
  %9 = stablehlo.multiply %2, %8 : tensor<f32>
  %10 = stablehlo.multiply %1, %9 : tensor<f32>
  %11 = stablehlo.add %0, %10 : tensor<f32>
  %12 = stablehlo.multiply %2, %6 : tensor<f32>
  %13 = stablehlo.multiply %12, %6 : tensor<f32>
  %14 = stablehlo.multiply %13, %4 : tensor<f32>
  %15 = stablehlo.multiply %14, %5 : tensor<f32>
  %16 = stablehlo.add %11, %15 : tensor<f32>
  %17 = stablehlo.multiply %12, %4 : tensor<f32>
  %18 = stablehlo.multiply %17, %2 : tensor<f32>
  %19 = stablehlo.multiply %1, %18 : tensor<f32>
  %20 = stablehlo.add %16, %19 : tensor<f32>
  %21 = stablehlo.multiply %1, %2 : tensor<f32>
  %22 = stablehlo.multiply %2, %21 : tensor<f32>
  %23 = stablehlo.multiply %2, %22 : tensor<f32>
  %24 = stablehlo.multiply %23, %4 : tensor<f32>
  %25 = stablehlo.multiply %24, %5 : tensor<f32>
  %26 = stablehlo.add %20, %25 : tensor<f32>
  return %26 : tensor<f32>
}
-/
#guard_msgs in #eval printed ``Axle.Tests.third

