import Tests.Check
import Tests.Ops

/-! # Running programs on XLA

Runs the programs of `Tests.Ops` through PJRT, in `f32` and `f64`, and checks their results. It uses
the CPU plugin the build fetches (or the one `AXLE_PJRT_PLUGIN` names), so it needs no setup. Every
input is a small integer or a short binary fraction, so most results are exact; the `f64` runs
check results that `f32` would round. -/

open Axle Axle.Tests

/-- info: [13.000000, 27.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit affine (.ofList [1, 2, 3, 4]) (.ofList [1, 1]) (.ofList [10, 20])))

/-- info: [3.100000, 7.200000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit (ft := .f64) affine (.ofList [1, 2, 3, 4]) (.ofList [1, 1])
    (.ofList [0.1, 0.2])))

/-- info: [9.000000, 12.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit rowSum (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [15.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit runningSum (.ofList [1, 2, 3, 4, 5]) (.ofList [0])))

/-- info: [112.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit shared (.ofList [1, 2, 3])))

/-! Gradients, by reverse-mode differentiation. -/

/-- info: [0.500000, 3.359141, 7.694528] -/
#guard_msgs in #eval do
  IO.println (repr (← jit (ft := .f64) dEnergy (.ofList [0, 1, 2])))

/-- info: [4.000000, 6.000000] -/
#guard_msgs in #eval do
  IO.println (repr (← jit dLoss (.ofList [1, 2]) (.ofList [1, 0, 0, 1, 1, 1]) (.ofList [1, 1, 1])))

/-! Operations that compile to several StableHLO operations, or to constants. -/

/-- info: [[1.000000, 0.000000], [0.000000, 1.000000]] -/
#guard_msgs in #eval do IO.println (repr (← jit (ft := .f32) opEye))

/-- info: [0.500000, 0.500000] -/
#guard_msgs in #eval do IO.println (repr (← jit (ft := .f32) opConst))

/-- info: [2.000000, 6.000000] -/
#guard_msgs in #eval do IO.println (repr (← jit opScale (.ofList [2]) (.ofList [1, 3])))

/-- info: [21.000000] -/
#guard_msgs in #eval do IO.println (repr (← jit opSum (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [[1.000000, 4.000000], [2.000000, 5.000000], [3.000000, 6.000000]] -/
#guard_msgs in #eval do IO.println (repr (← jit opTranspose (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [1.000000, 2.000000, 3.000000, 4.000000, 5.000000, 6.000000] -/
#guard_msgs in #eval do IO.println (repr (← jit opReshape (.ofList [1, 2, 3, 4, 5, 6])))

/-- info: [0.500000, 4.000000] -/
#guard_msgs in #eval do IO.println (repr (← jit opDiv (.ofList [1, 8]) (.ofList [2, 2])))

/-! The same program in `f32` and `f64`: `1/3` is the nearest float of each type. -/

def third {A : Shape → Type} [ArrayOps A] : A [2] := Arr.const [2] (1/3)

#eval do
  let r : Tensor [2] .f32 ← jit third
  expect "1/3 in f32" (r.toList == [((1 : Float) / 3).toFloat32.toFloat, ((1 : Float) / 3).toFloat32.toFloat])

#eval do
  let r : Tensor [2] .f64 ← jit third
  expect "1/3 in f64" (r.toList == [(1 : Float) / 3, (1 : Float) / 3])

/-! `rowSum` on random inputs agrees with the same sum computed in Lean, in both float types. -/

#eval do
  let X : Tensor [3, 2] := random [3, 2] 1
  let r ← jit rowSum X
  let expected := (List.finRange 2).map fun j =>
    X.get (0, j, ()) + X.get (1, j, ()) + X.get (2, j, ())
  expect "rowSum f32" (maxAbsDiff r.toList (expected.map Float32.toFloat) < 1e-5)

#eval do
  let X : Tensor [3, 2] .f64 := random [3, 2] 1
  let r ← jit rowSum X
  let expected := (List.finRange 2).map fun j =>
    X.get (0, j, ()) + X.get (1, j, ()) + X.get (2, j, ())
  expect "rowSum f64" (maxAbsDiff r.toList expected < 1e-12)

/-! Results stay with XLA: they are read in place, and passed to the next program without
copying, alone or together with tensors from the host. -/

def twice {A : Shape → Type} [ArrayOps A] (a b : A [3]) : A [3] := a + b

#eval do
  let x : Tensor [3] := .ofList [1, 2, 3]
  let f := jit twice
  let y ← f x x
  let z ← f y y
  let w ← f z x
  expect "results as inputs" (y.toList == [2, 4, 6] && z.toList == [4, 8, 12] &&
    w.toList == [5, 10, 15])
  expect "a result read twice" (w.toList == w.toList)

#eval do
  let x : Tensor [3] .f64 := .ofList [0.1, 0.2, 0.3]
  let f := jit twice
  let y ← f x x
  let z ← f y x
  expect "f64 results as inputs" (z.toList == [0.1 + 0.1 + 0.1, 0.2 + 0.2 + 0.2, 0.3 + 0.3 + 0.3])

def doubleBig {A : Shape → Type} [ArrayOps A] (a : A [1000000]) : A [1000000] := a + a

#eval do
  let x : Tensor [1000000] := .ofFn fun i => ((Index.equivFin _ i).val % 7 : ℕ).toFloat32
  let f := jit doubleBig
  let y ← f x
  let z ← f y
  let ok := (List.range 1000).all fun k =>
    let i := (k * 997) % 1000000
    z.get ((Index.equivFin [1000000]).symm ⟨i, by simp [Shape.size]; omega⟩) ==
      4 * (i % 7 : ℕ).toFloat32
  expect "a million entries, twice" ok
