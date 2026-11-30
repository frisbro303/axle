import Tests.Check
import Tests.Ops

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

/-! The same program in `f32` and `f64`: `1/3` is the nearest float of each type. -/

def third : Program [] [2] := ⟨.cst [2] (1 / 3)⟩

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

def twice : Program [[3], [3]] [3] := ⟨.bin .add (x 0) (x 1)⟩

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

def doubleBig : Program [[1000000]] [1000000] := ⟨.bin .add (x 0) (x 0)⟩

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
  let a : Tensor [5, 2, 3] .f64 := random [5, 2, 3] 5
  let r ← opBatchTranspose.run a
  let expected := (List.finRange 5).flatMap fun p => (List.finRange 3).flatMap fun i =>
    (List.finRange 2).map fun j => a.get (p, j, i, ())
  expect "batched transpose" (r.toList == expected)
