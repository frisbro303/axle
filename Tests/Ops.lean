import Axle

/-! # The StableHLO Axle prints, as golden tests

Each operation's StableHLO is the central trusted assumption, so this file shows exactly what is
printed for every operation, and for programs and loops, and the build fails if the printed text
changes. Review each expected text against the StableHLO specification. No PJRT plugin is needed. -/

open Axle

/-- The lines printed for one operation, with result `%r` and arguments `args`. -/
def emit {ins outs : List Shape} (o : Op ins outs) (args : List String) : IO Unit :=
  IO.println ("\n".intercalate (Backend.emitOp o "%r" args).1)

/-! ## Each operation -/

/-- info: %r = stablehlo.constant dense<0x3f000000> : tensor<2xf32> -/
#guard_msgs in #eval emit (.const [2] (1/2)) []

/--
info: %rr = stablehlo.iota dim = 0 : tensor<2x2xi32>
%rc = stablehlo.iota dim = 1 : tensor<2x2xi32>
%re = stablehlo.compare EQ, %rr, %rc, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
%ro = stablehlo.constant dense<1.000000e+00> : tensor<2x2xf32>
%rz = stablehlo.constant dense<0.000000e+00> : tensor<2x2xf32>
%r = stablehlo.select %re, %ro, %rz : tensor<2x2xi1>, tensor<2x2xf32>
-/
#guard_msgs in #eval emit (.identity 2) []

/-- info: %r = stablehlo.negate %a : tensor<2xf32> -/
#guard_msgs in #eval emit (.unary .neg [2]) ["%a"]

/-- info: %r = stablehlo.abs %a : tensor<2xf32> -/
#guard_msgs in #eval emit (.unary .abs [2]) ["%a"]

/-- info: %r = stablehlo.sqrt %a : tensor<2xf32> -/
#guard_msgs in #eval emit (.unary .sqrt [2]) ["%a"]

/-- info: %r = stablehlo.exponential %a : tensor<2xf32> -/
#guard_msgs in #eval emit (.unary .exp [2]) ["%a"]

/-- info: %r = stablehlo.add %a, %b : tensor<2xf32> -/
#guard_msgs in #eval emit (.binary .add [2]) ["%a", "%b"]

/-- info: %r = stablehlo.subtract %a, %b : tensor<2xf32> -/
#guard_msgs in #eval emit (.binary .sub [2]) ["%a", "%b"]

/-- info: %r = stablehlo.multiply %a, %b : tensor<2xf32> -/
#guard_msgs in #eval emit (.binary .mul [2]) ["%a", "%b"]

/-- info: %r = stablehlo.divide %a, %b : tensor<2xf32> -/
#guard_msgs in #eval emit (.binary .div [2]) ["%a", "%b"]

/--
info: %rb = stablehlo.broadcast_in_dim %c, dims = [] : (tensor<f32>) -> tensor<2xf32>
%r = stablehlo.multiply %rb, %a : tensor<2xf32>
-/
#guard_msgs in #eval emit (.scale [2]) ["%c", "%a"]

/-- info: %r = stablehlo.dot_general %a, %b, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32> -/
#guard_msgs in #eval emit (.matmul 2 3 4) ["%a", "%b"]

/-- info: %r = stablehlo.dot_general %a, %v, contracting_dims = [1] x [0] : (tensor<2x3xf32>, tensor<3xf32>) -> tensor<2xf32> -/
#guard_msgs in #eval emit (.mulVec 2 3) ["%a", "%v"]

/-- info: %r = stablehlo.dot_general %v, %w, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32> -/
#guard_msgs in #eval emit (.dot 3) ["%v", "%w"]

/-- info: %r = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32> -/
#guard_msgs in #eval emit (.transpose 2 3) ["%a"]

/--
info: %rz = stablehlo.constant dense<0.000000e+00> : tensor<f32>
%r = stablehlo.reduce(%v init: %rz) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
-/
#guard_msgs in #eval emit (.sum 3) ["%v"]

/-! ## Programs -/

/-- `A x + b`: two steps, in order, each reading the right variables. -/
def affine : Term [[2, 2], [2], [2]] [[2]] :=
  .op (.mulVec 2 2) (.cons .here (.cons (.there .here) .nil))
    (.op (.binary .add [2]) (.cons .here (.cons (.there (.there (.there .here))) .nil))
      (.ret (.cons .here .nil)))

/--
info: func.func @main(%x0: tensor<2x2xf32>, %x1: tensor<2xf32>, %x2: tensor<2xf32>) -> (tensor<2xf32>) {
    %vo = stablehlo.dot_general %x0, %x1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %vno = stablehlo.add %vo, %x2 : tensor<2xf32>
    return %vno : tensor<2xf32>
}
-/
#guard_msgs (whitespace := lax) in #eval IO.println (Backend.toModule affine)

/-- `x ← x + vₖ`: a loop over an array of 3 vectors, step `k` reading row `k`. -/
def addRows : Term [[3, 2], [2]] [[2]] :=
  .loop 3 (as := [[2]]) (.cons .here .nil) (.cons (.there .here) .nil)
    (.op (.binary .add [2]) (.cons (.there .here) (.cons .here .nil)) (.ret (.cons .here .nil)))
    (.ret (.cons .here .nil))

/--
info: func.func @main(%x0: tensor<3x2xf32>, %x1: tensor<2xf32>) -> (tensor<2xf32>) {
    %vwz = stablehlo.constant dense<0> : tensor<i32>
    %vwr:2 = stablehlo.while(%vwi = %vwz, %vws0 = %x1) : tensor<i32>, tensor<2xf32>
     cond {
      %vwn = stablehlo.constant dense<3> : tensor<i32>
      %vwc = stablehlo.compare LT, %vwi, %vwn, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %vwc : tensor<i1>
    } do {
      %vwe0z = stablehlo.constant dense<0> : tensor<i32>
      %vwe0s = stablehlo.dynamic_slice %x0, %vwi, %vwe0z, sizes = [1, 2] : (tensor<3x2xf32>, tensor<i32>, tensor<i32>) -> tensor<1x2xf32>
      %vwe0 = stablehlo.reshape %vwe0s : (tensor<1x2xf32>) -> tensor<2xf32>
      %vbo = stablehlo.add %vws0, %vwe0 : tensor<2xf32>
      %vwo = stablehlo.constant dense<1> : tensor<i32>
      %vwx = stablehlo.add %vwi, %vwo : tensor<i32>
      stablehlo.return %vwx, %vbo : tensor<i32>, tensor<2xf32>
    }
    return %vwr#1 : tensor<2xf32>
}
-/
#guard_msgs (whitespace := lax) in #eval IO.println (Backend.toModule addRows)

/-- `x ← x + tₖ`: a loop over an array of 5 numbers. -/
def runningSum : Term [[5], []] [[]] :=
  .loop 5 (as := [[]]) (.cons .here .nil) (.cons (.there .here) .nil)
    (.op (.binary .add []) (.cons (.there .here) (.cons .here .nil)) (.ret (.cons .here .nil)))
    (.ret (.cons .here .nil))

/--
info: func.func @main(%x0: tensor<5xf32>, %x1: tensor<f32>) -> (tensor<f32>) {
    %vwz = stablehlo.constant dense<0> : tensor<i32>
    %vwr:2 = stablehlo.while(%vwi = %vwz, %vws0 = %x1) : tensor<i32>, tensor<f32>
     cond {
      %vwn = stablehlo.constant dense<5> : tensor<i32>
      %vwc = stablehlo.compare LT, %vwi, %vwn, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
      stablehlo.return %vwc : tensor<i1>
    } do {
      %vwe0s = stablehlo.dynamic_slice %x0, %vwi, sizes = [1] : (tensor<5xf32>, tensor<i32>) -> tensor<1xf32>
      %vwe0 = stablehlo.reshape %vwe0s : (tensor<1xf32>) -> tensor<f32>
      %vbo = stablehlo.add %vws0, %vwe0 : tensor<f32>
      %vwo = stablehlo.constant dense<1> : tensor<i32>
      %vwx = stablehlo.add %vwi, %vwo : tensor<i32>
      stablehlo.return %vwx, %vbo : tensor<i32>, tensor<f32>
    }
    return %vwr#1 : tensor<f32>
}
-/
#guard_msgs (whitespace := lax) in #eval IO.println (Backend.toModule runningSum)
