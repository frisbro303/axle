import Tests.Check
import Tests.Ops
import Tests.Trust

/-! # Running programs on XLA

Runs the programs of `Tests.Ops` through PJRT, in `f32` and `f64`, and checks their results: the
runtime, independently of `@[jit]`, whose functions `Tests.Jit` runs. It uses the CPU plugin the
build fetches (or the one `AXLE_PJRT_PLUGIN` names), so it needs no setup. Every input is a small
integer or a short binary fraction, so most results are exact; the `f64` runs check results that
`f32` would round. -/

open Axle Axle.Tests

/-- info: [13.000000, 27.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← affine.run (.ofList [1, 2, 3, 4]) (.ofList [1, 1]) (.ofList [10, 20])))

/-- info: [3.100000, 7.200000] -/
#guard_msgs in #eval do
  IO.println (repr (← affine.run (ft := .f64) (.ofList [1, 2, 3, 4]) (.ofList [1, 1])
    (.ofList [0.1, 0.2])))

/-- info: [9.000000, 12.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← rowSum.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [15.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← runningSum.run (.ofList [1, 2, 3, 4, 5]) (.ofList [0])))

/-- info: [112.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← shared.run (.ofList [1, 2, 3])))

/-! Operations that compile to several StableHLO operations, or to constants. -/

/-- info: [[1.000000, 0.000000], [0.000000, 1.000000]] -/
#guard_msgs in #eval do IO.println (repr (← opEye.run (ft := .f32)))

/-- info: [0.500000, 0.500000] -/
#guard_msgs in #eval do IO.println (repr (← opConst.run (ft := .f32)))

/-- info: [2.000000, 6.000000] -/
#guard_msgs in #eval do IO.println (repr (← opScale.run (.ofList [2]) (.ofList [1, 3])))

/-- info: [21.000000] -/
#guard_msgs in #eval do IO.println (repr (← opSum.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [[1.000000, 4.000000], [2.000000, 5.000000], [3.000000, 6.000000]] -/
#guard_msgs in #eval do IO.println (repr (← opTranspose.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000] -/
#guard_msgs in #eval do IO.println (repr (← opReshape.run (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [0.500000, 4.000000] -/
#guard_msgs in #eval do IO.println (repr (← opDiv.run (.ofList [1, 8]) (.ofList [2, 2])))

/-! Each entrywise function, alone. -/

/-- info: [-1.000000, 2.000000] -/
#guard_msgs in #eval do IO.println (repr (← opNeg.run (.ofList [1, -2])))

/-- info: [1.000000, 2.000000] -/
#guard_msgs in #eval do IO.println (repr (← opAbs.run (.ofList [-1, 2])))

/-- info: [2.000000, 3.000000] -/
#guard_msgs in #eval do IO.println (repr (← opSqrt.run (.ofList [4, 9])))

/-- info: [1.000000, 2.718282] -/
#guard_msgs in #eval do IO.println (repr (← opExp.run (.ofList [0, 1])))

/-- info: [-1.000000, 1.000000] -/
#guard_msgs in #eval do IO.println (repr (← opSign.run (.ofList [-3, 2])))

/-- info: [-2.000000, 3.000000] -/
#guard_msgs in #eval do IO.println (repr (← opSub.run (.ofList [1, 5]) (.ofList [3, 2])))

/-- info: [3.000000, -8.000000] -/
#guard_msgs in #eval do IO.println (repr (← opMul.run (.ofList [1, 4]) (.ofList [3, -2])))

/-! The same program in `f32` and `f64`: `1/3` is the nearest float of each type. -/

def third : Program [] [[2]] := .one (.cst [2] (1 / 3))

#eval do
  let r : Tensor [2] .f32 ← third.run
  expect "1/3 in f32" (r.toList == [((1 : Float) / 3).toFloat32.toFloat, ((1 : Float) / 3).toFloat32.toFloat])

#eval do
  let r : Tensor [2] .f64 ← third.run
  expect "1/3 in f64" (r.toList == [(1 : Float) / 3, (1 : Float) / 3])

/-! `rowSum` on random inputs agrees with the same sum computed in Lean, in both float types. -/

#eval do
  let X : Tensor [3, 2] := random [3, 2] 1
  let r ← rowSum.run X
  let expected := (List.finRange 2).map fun j =>
    X.get (0, j, ()) + X.get (1, j, ()) + X.get (2, j, ())
  expect "rowSum f32" (maxAbsDiff r.toList (expected.map Float32.toFloat) < 1e-5)

#eval do
  let X : Tensor [3, 2] .f64 := random [3, 2] 1
  let r ← rowSum.run X
  let expected := (List.finRange 2).map fun j =>
    X.get (0, j, ()) + X.get (1, j, ()) + X.get (2, j, ())
  expect "rowSum f64" (maxAbsDiff r.toList expected < 1e-12)

/-! Results stay with XLA: they are read in place, and passed to the next program without
copying, alone or together with tensors from the host. -/

def twice : Program [[3], [3]] [[3]] := .one (.bin .add v0 v1)

#eval do
  let x : Tensor [3] := .ofList [1, 2, 3]
  let f := twice.run
  let y ← f x x
  let z ← f y y
  let w ← f z x
  expect "results as inputs" (y.toList == [2, 4, 6] && z.toList == [4, 8, 12] &&
    w.toList == [5, 10, 15])
  expect "a result read twice" (w.toList == w.toList)

#eval do
  let x : Tensor [3] .f64 := .ofList [0.1, 0.2, 0.3]
  let f := twice.run
  let y ← f x x
  let z ← f y x
  expect "f64 results as inputs" (z.toList == [0.1 + 0.1 + 0.1, 0.2 + 0.2 + 0.2, 0.3 + 0.3 + 0.3])

def doubleBig : Program [[1000000]] [[1000000]] := .one (.bin .add v0 v0)

#eval do
  let x : Tensor [1000000] := .ofFn fun i => ((Index.equivFin _ i).val % 7 : ℕ).toFloat32
  let f := doubleBig.run
  let y ← f x
  let z ← f y
  let ok := (List.range 1000).all fun k =>
    let i := (k * 997) % 1000000
    z.get ((Index.equivFin [1000000]).symm ⟨i, by simp [Shape.size]; omega⟩) ==
      4 * (i % 7 : ℕ).toFloat32
  expect "a million entries, twice" ok

/-! Batched operations agree with the same computation in Lean, entry by entry. -/

#eval do
  let a : Tensor [5, 2, 3] .f64 := random [5, 2, 3] 3
  let b : Tensor [5, 3, 4] .f64 := random [5, 3, 4] 4
  let r ← opBatchMatmul.run a b
  let expected := (List.finRange 5).flatMap fun p => (List.finRange 2).flatMap fun i =>
    (List.finRange 4).map fun j => (List.finRange 3).foldl (fun acc k =>
      acc + a.get (p, i, k, ()) * b.get (p, k, j, ())) 0
  expect "batched matrix product" (maxAbsDiff r.toList expected < 1e-12)

#eval do
  let a : Tensor [3, 2] .f64 := random [3, 2] 6
  let b : Tensor [3, 4] .f64 := random [3, 4] 7
  let r ← opMatmulTN.run a b
  let expected := (List.finRange 2).flatMap fun i => (List.finRange 4).map fun j =>
    (List.finRange 3).foldl (fun acc k => acc + a.get (k, i, ()) * b.get (k, j, ())) 0
  expect "a transposed matrix times a matrix" (maxAbsDiff r.toList expected < 1e-12)

#eval do
  let a : Tensor [2, 3] .f64 := random [2, 3] 8
  let b : Tensor [4, 3] .f64 := random [4, 3] 9
  let r ← opMatmulNT.run a b
  let expected := (List.finRange 2).flatMap fun i => (List.finRange 4).map fun j =>
    (List.finRange 3).foldl (fun acc k => acc + a.get (i, k, ()) * b.get (j, k, ())) 0
  expect "a matrix times a transposed matrix" (maxAbsDiff r.toList expected < 1e-12)

#eval do
  let a : Tensor [5, 3, 2] .f64 := random [5, 3, 2] 10
  let b : Tensor [5, 4, 3] .f64 := random [5, 4, 3] 11
  let r ← opBatchMatmulTT.run a b
  let expected := (List.finRange 5).flatMap fun p => (List.finRange 2).flatMap fun i =>
    (List.finRange 4).map fun j => (List.finRange 3).foldl (fun acc k =>
      acc + a.get (p, k, i, ()) * b.get (p, j, k, ())) 0
  expect "batched transposed matrix products" (maxAbsDiff r.toList expected < 1e-12)

#eval do
  let a : Tensor [5, 2, 3] .f64 := random [5, 2, 3] 5
  let r ← opBatchTranspose.run a
  let expected := (List.finRange 5).flatMap fun p => (List.finRange 3).flatMap fun i =>
    (List.finRange 2).map fun j => a.get (p, j, i, ())
  expect "batched transpose" (r.toList == expected)

/-! ## Every axiom is run

Each of Axle's axioms is evidenced by a run whose result is checked above: an operation's axiom
by a program that applies the operation, `spec_module` by one with a loop, and
`xla_implements_spec` by any. The build fails if an axiom has no evidence, or its evidence is
in no program run above. -/

namespace Axle.Tests

open StableHLO

/-- Whether a StableHLO program has a loop. -/
def hasLoop {Γ : Scope} {r : List TensorType} : Prog Γ r → Bool
  | .ret _ => false
  | .op _ _ body => hasLoop body
  | .loop .. => true

/-- What a program run above exercises: its operations, compiled, and `"while"` if it loops. -/
def runKinds {ins outs : List Shape} (P : Program ins outs) : List String :=
  match P.compile .f32 with
  | some p => progKinds p ++ (if hasLoop p then ["while"] else []) ++ ["run"]
  | none => []

/-- Every program whose results are checked above. -/
def checkedRuns : List String :=
  [runKinds affine, runKinds opNeg, runKinds opAbs, runKinds opSqrt, runKinds opExp,
    runKinds opSign, runKinds opSub, runKinds opMul, runKinds opDiv, runKinds opScale,
    runKinds opBatchMatmul, runKinds opMatmulTN, runKinds opMatmulNT, runKinds opBatchMatmulTT,
    runKinds opTranspose, runKinds opBatchTranspose, runKinds opSum,
    runKinds opReshape, runKinds rowSum, runKinds runningSum, runKinds shared, runKinds opEye,
    runKinds opConst, runKinds third, runKinds twice].flatten

/-- What each axiom needs a run of. -/
def evidence : List (Lean.Name × String) :=
  [ (``spec_constant, opKind (Op.constant (.scalar (.float .f32)) ⟨0, 1⟩)),
    (``spec_iota, opKind (Op.iota [1] ⟨0, by decide⟩)),
    (``spec_negate, opKind (Op.unary .negate .f32 [])),
    (``spec_abs, opKind (Op.unary .abs .f32 [])),
    (``spec_sqrt, opKind (Op.unary .sqrt .f32 [])),
    (``spec_exponential, opKind (Op.unary .exponential .f32 [])),
    (``spec_sign, opKind (Op.unary .sign .f32 [])),
    (``spec_add, opKind (Op.binary .add .f32 [])),
    (``spec_subtract, opKind (Op.binary .subtract .f32 [])),
    (``spec_multiply, opKind (Op.binary .multiply .f32 [])),
    (``spec_divide, opKind (Op.binary .divide .f32 [])),
    (``spec_compare_eq, opKind (Op.compare .eq (.scalar .i32))),
    (``spec_select, opKind (Op.select (.scalar (.float .f32)))),
    (``spec_broadcast, opKind (Op.broadcast (.float .f32) [] [])),
    (``spec_dotGeneral, opKind (Op.dotGeneral .f32 [] [] [] [] false false)),
    (``spec_transpose, opKind (Op.transpose (.float .f32) [] [] [])),
    (``spec_dynamicSlice, opKind (Op.dynamicSlice (.float .f32) 1 [])),
    (``spec_reshape, opKind (Op.reshape (.scalar (.float .f32)) [] rfl)),
    (``spec_module, "while"),
    (``xla_implements_spec, "run") ]

open Lean in
/-- Axle's axioms without evidence, or whose evidence no checked run has. -/
def unrun : CoreM (List String) := do
  let mut out := []
  for ax in (axleAxioms (← getEnv)).qsort (·.toString < ·.toString) do
    match evidence.lookup ax with
    | none => out := out ++ [s!"{ax}: no evidence named"]
    | some k => unless checkedRuns.contains k do out := out ++ [s!"{ax}: no run applies {k}"]
  return out

/-- info: [] -/
#guard_msgs in #eval unrun

end Axle.Tests
