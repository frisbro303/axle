import Axle

/-! # The StableHLO Axle prints, as golden tests

Compiling is proven correct, but printing the typed StableHLO as text is trusted, so this file shows
exactly what is printed for every operation, for loops and for shared values, in `f32` and `f64`,
and the build fails if the printed text changes. Review each expected text against the StableHLO
specification. The programs are built directly, so these tests do not depend on `@[jit]`. No PJRT
plugin is needed. -/

open Axle StableHLO

namespace Axle.Tests

/-- Input `k` of a program. -/
def x {s : Shape} (k : ℕ) : Expr s := .arg (.input k)

/-- The name a loop or a shared value binds. -/
def y {s : Shape} : Expr s := .arg (.local 1)

def opConst : Program [] [2] := ⟨.cst [2] (1 / 2)⟩
def opEye : Program [] [2, 2] := ⟨.op (.eye 2) .nil⟩
def opNeg : Program [[2]] [2] := ⟨.un .negate (x 0)⟩
def opAbs : Program [[2]] [2] := ⟨.un .abs (x 0)⟩
def opSqrt : Program [[2]] [2] := ⟨.un .sqrt (x 0)⟩
def opExp : Program [[2]] [2] := ⟨.un .exponential (x 0)⟩
def opSign : Program [[2]] [2] := ⟨.un .sign (x 0)⟩
def opAdd : Program [[2], [2]] [2] := ⟨.bin .add (x 0) (x 1)⟩
def opSub : Program [[2], [2]] [2] := ⟨.bin .subtract (x 0) (x 1)⟩
def opMul : Program [[2], [2]] [2] := ⟨.bin .multiply (x 0) (x 1)⟩
def opDiv : Program [[2], [2]] [2] := ⟨.bin .divide (x 0) (x 1)⟩
def opScale : Program [[], [2]] [2] :=
  ⟨.bin .multiply (.op (.broadcast [2] []) (.cons (x 0) .nil)) (x 1)⟩
def opMatmul : Program [[2, 3], [3, 4]] [2, 4] :=
  ⟨.op (.contract [] [2] [3] [4]) (.cons (x 0) (.cons (x 1) .nil))⟩
def opMulVec : Program [[2, 3], [3]] [2] :=
  ⟨.op (.contract [] [2] [3] []) (.cons (x 0) (.cons (x 1) .nil))⟩
def opDot : Program [[3], [3]] [] := ⟨.op (.contract [] [] [3] []) (.cons (x 0) (.cons (x 1) .nil))⟩
def opTranspose : Program [[2, 3]] [3, 2] := ⟨.op (.transpose [] [2] [3]) (.cons (x 0) .nil)⟩
def opSum : Program [[2, 3]] [] := ⟨.op (.sum [] [2, 3]) (.cons (x 0) .nil)⟩
def opReshape : Program [[2, 3]] [6] := ⟨.op (.reshape [2, 3] [6] rfl) (.cons (x 0) .nil)⟩

/-- Matrix products of two batches of matrices, one per batch position. -/
def opBatchMatmul : Program [[5, 2, 3], [5, 3, 4]] [5, 2, 4] :=
  ⟨.op (.contract [5] [2] [3] [4]) (.cons (x 0) (.cons (x 1) .nil))⟩

/-- A batch of matrices, each transposed. -/
def opBatchTranspose : Program [[5, 2, 3]] [5, 3, 2] := ⟨.op (.transpose [5] [2] [3]) (.cons (x 0) .nil)⟩

/-- `M x + b`. -/
def affine : Program [[2, 2], [2], [2]] [2] :=
  ⟨.bin .add (.op (.contract [] [2] [2] []) (.cons (x 0) (.cons (x 1) .nil))) (x 2)⟩

/-- `y ← y + Xᵢ`: a loop over the rows of a matrix. -/
def rowSum : Program [[3, 2]] [2] :=
  ⟨.loop 3 (.local 1) (.cst [2] 0) (.bin .add y (.index (x (s := [3, 2]) 0) (.local 1)))⟩

/-- `y ← y + tᵢ`: a loop over the entries of a vector. -/
def runningSum : Program [[5], []] [] :=
  ⟨.loop 5 (.local 1) (x 1) (.bin .add y (.index (x (s := [5]) 0) (.local 1)))⟩

/-- `v ⊙ v` computed once and used twice. -/
def shared : Program [[3]] [] :=
  ⟨.share (t := [3]) (.local 1) (.bin .multiply (x 0) (x 0))
    (.bin .add (.op (.sum [] [3]) (.cons y .nil)) (.op (.contract [] [] [3] []) (.cons y (.cons y .nil))))⟩

/-! ## Each operation -/

/--
info: func.func @main() -> (tensor<2xf32>) {
  %0 = stablehlo.constant dense<0x3f000000> : tensor<2xf32> loc("1/2")
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (opConst.stablehlo (ft := .f32))

/--
info: func.func @main() -> (tensor<2x2xf32>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3f800000> : tensor<2x2xf32> loc("1/1")
  %4 = stablehlo.constant dense<0x00000000> : tensor<2x2xf32> loc("0/1")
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
  %0 = stablehlo.constant dense<0x00000000> : tensor<f32> loc("0/1")
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf32>, tensor<f32>) -> tensor<f32>
  return %1 : tensor<f32>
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
info: func.func @main(%arg0: tensor<5x2x3xf32>) -> (tensor<5x3x2xf32>) {
  %0 = stablehlo.transpose %arg0, dims = [0, 2, 1] : (tensor<5x2x3xf32>) -> tensor<5x3x2xf32>
  return %0 : tensor<5x3x2xf32>
}
-/
#guard_msgs in #eval IO.println (opBatchTranspose.stablehlo (ft := .f32))

/-! ## In `f64` -/

/--
info: func.func @main() -> (tensor<2xf64>) {
  %0 = stablehlo.constant dense<0x3fe0000000000000> : tensor<2xf64> loc("1/2")
  return %0 : tensor<2xf64>
}
-/
#guard_msgs in #eval IO.println (opConst.stablehlo (ft := .f64))

/--
info: func.func @main() -> (tensor<2x2xf64>) {
  %0 = stablehlo.iota dim = 0 : tensor<2x2xi32>
  %1 = stablehlo.iota dim = 1 : tensor<2x2xi32>
  %2 = stablehlo.compare EQ, %0, %1, SIGNED : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %3 = stablehlo.constant dense<0x3ff0000000000000> : tensor<2x2xf64> loc("1/1")
  %4 = stablehlo.constant dense<0x0000000000000000> : tensor<2x2xf64> loc("0/1")
  %5 = stablehlo.select %2, %3, %4 : tensor<2x2xi1>, tensor<2x2xf64>
  return %5 : tensor<2x2xf64>
}
-/
#guard_msgs in #eval IO.println (opEye.stablehlo (ft := .f64))

/--
info: func.func @main(%arg0: tensor<2x3xf64>) -> (tensor<f64>) {
  %0 = stablehlo.constant dense<0x0000000000000000> : tensor<f64> loc("0/1")
  %1 = stablehlo.reduce(%arg0 init: %0) applies stablehlo.add across dimensions = [0, 1] : (tensor<2x3xf64>, tensor<f64>) -> tensor<f64>
  return %1 : tensor<f64>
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
  %0 = stablehlo.constant dense<0x00000000> : tensor<2xf32> loc("0/1")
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
  %1 = stablehlo.constant dense<0x00000000> : tensor<f32> loc("0/1")
  %2 = stablehlo.reduce(%0 init: %1) applies stablehlo.add across dimensions = [0] : (tensor<3xf32>, tensor<f32>) -> tensor<f32>
  %3 = stablehlo.dot_general %0, %0, contracting_dims = [0] x [0] : (tensor<3xf32>, tensor<3xf32>) -> tensor<f32>
  %4 = stablehlo.add %2, %3 : tensor<f32>
  return %4 : tensor<f32>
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
  | .reduce f .. => s!"reduce {reprStr f}"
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
def exprKinds {s : Shape} : Expr s → List String
  | .arg _ => []
  | .op o args => fopKind o :: exprsKinds args
  | .index a _ => "index" :: exprKinds a
  | .share _ v body => "share" :: exprKinds v ++ exprKinds body
  | .loop _ _ init step => "loop" :: exprKinds init ++ exprKinds step

/-- The kinds in several expressions. -/
def exprsKinds {ss : List Shape} : Exprs ss → List String
  | .nil => []
  | .cons e es => exprKinds e ++ exprsKinds es

end

/-- The kinds of a program, as an expression and, compiled, in StableHLO. -/
def kinds {ins : List Shape} {out : Shape} (P : Program ins out) : List String × List String :=
  (exprKinds P.body, match P.compile .f32 with | some p => progKinds p | none => [])

/-- Every program above. -/
def golden : List (List String × List String) :=
  [kinds opConst, kinds opEye, kinds opNeg, kinds opAbs, kinds opSqrt, kinds opExp, kinds opSign,
   kinds opAdd, kinds opSub, kinds opMul, kinds opDiv, kinds opScale, kinds opMatmul,
   kinds opMulVec, kinds opDot, kinds opTranspose, kinds opSum, kinds opReshape, kinds affine,
   kinds rowSum, kinds runningSum, kinds shared, kinds opBatchMatmul, kinds opBatchTranspose]

open Lean in
/-- The constructors of an inductive type, as `reprStr` writes them. -/
def ctors (ty : Name) : CoreM (List String) := do
  let .inductInfo i ← getConstInfo ty | throwError "{ty} is not an inductive type"
  return i.ctors.map toString

open Lean in
/-- Every kind of operation, of the model and of programs, that no program above has. -/
def unprinted : CoreM (List String) := do
  let fns (c : String) (ty : Name) := return (← ctors ty).map (c ++ " " ++ ·)
  let named (ty : Name) (expand : String → CoreM (List String)) : CoreM (List String) := do
    let mut out := []
    for c in ← ctors ty do
      out := out ++ (← expand (c.splitOn ".").getLast!)
    return out
  let ops ← named ``Op fun c => match c with
    | "unary" => fns c ``UnaryFn | "binary" => fns c ``BinaryFn
    | "compare" => fns c ``CompareDir | "reduce" => fns c ``ReduceFn | _ => return [c]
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
