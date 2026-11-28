import Axle

/-! # The StableHLO Axle prints, as golden tests

Lowering each operation to StableHLO is the central trusted assumption, so this file shows exactly
what is printed for every operation, and for programs and loops, in `f32` and `f64`, and the build
fails if the printed text changes. Review each expected text against the StableHLO specification.
No PJRT plugin is needed. -/

open Axle

/-- The StableHLO module of one operation applied to its inputs, computing in `ft`. -/
def emit {ins outs : List Shape} (o : Op ins outs) (ft : StableHLO.FloatType := .f32) : IO Unit :=
  IO.println (StableHLO.Prog.toModule (Lower.op ft o (.front _ (Γ := [])) fun _ ys => .ret ys))

/-! ## Each operation -/

/--
info: func.func @main() -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3f000000> : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.const [2] (1/2))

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
#guard_msgs in #eval emit (.identity 2)

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.negate %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.unary .neg [2])

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.abs %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.unary .abs [2])

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.sqrt %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.unary .sqrt [2])

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.exponential %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.unary .exp [2])

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.add %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.binary .add [2])

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.subtract %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.binary .sub [2])

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.multiply %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.binary .mul [2])

/--
info: func.func @main(%arg0: tensor<2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.divide %arg0, %arg1 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.binary .div [2])

/--
info: func.func @main(%arg0: tensor<f32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.broadcast_in_dim %arg0, dims = [] : (tensor<f32>) -> tensor<2xf32>
  %1 = stablehlo.multiply %0, %arg1 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.scale [2])

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3x4xf32>) -> (tensor<2x4xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}
-/
#guard_msgs in #eval emit (.matmul 2 3 4)

/--
info: func.func @main(%arg0: tensor<2x3xf32>, %arg1: tensor<3xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.mulVec 2 3)

/--
info: func.func @main(%arg0: tensor<3xf32>, %arg1: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  return %0 : tensor<f32>
}
-/
#guard_msgs in #eval emit (.dot 3)

/--
info: func.func @main(%arg0: tensor<2x3xf32>) -> (tensor<3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
  return %0 : tensor<3x2xf32>
}
-/
#guard_msgs in #eval emit (.transpose 2 3)

/--
info: func.func @main(%arg0: tensor<3xf32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
}
-/
#guard_msgs in #eval emit (.sum 3)

/-! ## In `f64` -/

/--
info: func.func @main() -> (tensor<2xf64>) {
  %0 = stablehlo.constant dense<0x3fe0000000000000> : tensor<2xf64>
  return %0 : tensor<2xf64>
}
-/
#guard_msgs in #eval emit (.const [2] (1/2)) .f64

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
#guard_msgs in #eval emit (.identity 2) .f64

/--
info: func.func @main(%arg0: tensor<3xf64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0x0000000000000000> : tensor<f64>
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0] : (tensor<3xf64>, tensor<f64>) -> tensor<f64>
  return %1 : tensor<f64>
}
-/
#guard_msgs in #eval emit (.sum 3) .f64

/-! ## Programs -/

/-- `A x + b`: two steps, in order, each reading the right variables. -/
def affine : Term [[2, 2], [2], [2]] [[2]] :=
  .op (.mulVec 2 2) (.cons .here (.cons (.there .here) .nil))
    (.op (.binary .add [2]) (.cons .here (.cons (.there (.there (.there .here))) .nil))
      (.ret (.cons .here .nil)))

/--
info: func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (affine.toModule)

/-- `x ← x + vₖ`: a loop over an array of 3 vectors, step `k` reading row `k`. -/
def addRows : Term [[3, 2], [2]] [[2]] :=
  .loop 3 (as := [[2]]) (.cons .here .nil) (.cons (.there .here) .nil)
    (.op (.binary .add [2]) (.cons (.there .here) (.cons .here .nil)) (.ret (.cons .here .nil)))
    (.ret (.cons .here .nil))

/--
info: func.func @main(%arg0: tensor<3x2xf32>, %arg1: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<2xf32>
  cond {
    %4 = stablehlo.constant dense<3> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.constant dense<0> : tensor<i32>
    %7 = stablehlo.dynamic_slice %arg0, %2, %6, sizes = [1, 2] : (tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
    %8 = stablehlo.reshape %7 : (tensor<1x2xf32>) -> tensor<2xf32>
    %9 = stablehlo.add %3, %8 : tensor<2xf32>
    %10 = stablehlo.constant dense<1> : tensor<i32>
    %11 = stablehlo.add %2, %10 : tensor<i32>
    stablehlo.return %11, %9 : tensor<i32>, tensor<2xf32>
  }
  return %1#1 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (addRows.toModule)

/-- `x ← x + tₖ`: a loop over an array of 5 numbers. -/
def runningSum : Term [[5], []] [[]] :=
  .loop 5 (as := [[]]) (.cons .here .nil) (.cons (.there .here) .nil)
    (.op (.binary .add []) (.cons (.there .here) (.cons .here .nil)) (.ret (.cons .here .nil)))
    (.ret (.cons .here .nil))

/--
info: func.func @main(%arg0: tensor<5xf32>, %arg1: tensor<f32>) -> (tensor<f32>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f32>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf32>, tensor<i32>) -> tensor<1xf32>
    %7 = stablehlo.reshape %6 : (tensor<1xf32>) -> tensor<f32>
    %8 = stablehlo.add %3, %7 : tensor<f32>
    %9 = stablehlo.constant dense<1> : tensor<i32>
    %10 = stablehlo.add %2, %9 : tensor<i32>
    stablehlo.return %10, %8 : tensor<i32>, tensor<f32>
  }
  return %1#1 : tensor<f32>
}
-/
#guard_msgs in #eval IO.println (runningSum.toModule)

/-! The same loop in `f64`. -/

/--
info: func.func @main(%arg0: tensor<5xf64>, %arg1: tensor<f64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0> : tensor<i32>
  %1:2 = stablehlo.while(%2 = %0, %3 = %arg1) : tensor<i32>, tensor<f64>
  cond {
    %4 = stablehlo.constant dense<5> : tensor<i32>
    %5 = stablehlo.compare LT, %2, %4, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %5 : tensor<i1>
  } do {
    %6 = stablehlo.dynamic_slice %arg0, %2, sizes = [1] : (tensor<5xf64>, tensor<i32>) -> tensor<1xf64>
    %7 = stablehlo.reshape %6 : (tensor<1xf64>) -> tensor<f64>
    %8 = stablehlo.add %3, %7 : tensor<f64>
    %9 = stablehlo.constant dense<1> : tensor<i32>
    %10 = stablehlo.add %2, %9 : tensor<i32>
    stablehlo.return %10, %8 : tensor<i32>, tensor<f64>
  }
  return %1#1 : tensor<f64>
}
-/
#guard_msgs in #eval IO.println (runningSum.toModule .f64)
