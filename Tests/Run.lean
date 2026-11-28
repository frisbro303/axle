import Tests.Check
import Tests.Ops

/-! # Running programs on XLA

Runs the programs of `Tests.Ops` through PJRT and checks their results. It uses the CPU plugin the
build fetches (or the one `AXLE_PJRT_PLUGIN` names), so it needs no setup. Every input is a small
integer, so every result is exact in `Float32`. -/

open Axle Axle.Tests

/-- The tensor with entries `xs` in row-major order. -/
def ofList (s : Shape) (xs : List Float32) : Tensor s :=
  .ofFn fun i => xs.getD (Index.equivFin s i).val 0

/-- info: [13.000000, 27.000000] -/
#guard_msgs in #eval do
  let (r, ()) ← affine.run
    (ofList [2, 2] [1, 2, 3, 4], ofList [2] [1, 1], ofList [2] [10, 20], ())
  IO.println (repr r)

/-- info: [9.500000, 12.500000] -/
#guard_msgs in #eval do
  let (r, ()) ← addRows.run (ofList [3, 2] [1, 2, 3, 4, 5, 6], ofList [2] [0.5, 0.5], ())
  IO.println (repr r)

/-- info: [15.000000] -/
#guard_msgs in #eval do
  let (r, ()) ← runningSum.run (ofList [5] [1, 2, 3, 4, 5], ofList [] [0], ())
  IO.println (repr r)

/-! Operations that lower to several StableHLO operations, or to constants. -/

/-- info: [[1.000000, 0.000000], [0.000000, 1.000000]] -/
#guard_msgs in #eval do
  let t : Term [] [[2, 2]] := .op (.identity 2) .nil (.ret (.cons .here .nil))
  let (r, ()) ← t.run ()
  IO.println (repr r)

/-- info: [0.500000, 0.500000] -/
#guard_msgs in #eval do
  let t : Term [] [[2]] := .op (.const [2] (1/2)) .nil (.ret (.cons .here .nil))
  let (r, ()) ← t.run ()
  IO.println (repr r)

/-- info: [2.000000, 6.000000] -/
#guard_msgs in #eval do
  let t : Term [[], [2]] [[2]] :=
    .op (.scale [2]) (.cons .here (.cons (.there .here) .nil)) (.ret (.cons .here .nil))
  let (r, ()) ← t.run (ofList [] [2], ofList [2] [1, 3], ())
  IO.println (repr r)

/-- info: [6.000000] -/
#guard_msgs in #eval do
  let t : Term [[3]] [[]] := .op (.sum 3) (.cons .here .nil) (.ret (.cons .here .nil))
  let (r, ()) ← t.run (ofList [3] [1, 2, 3], ())
  IO.println (repr r)

/-- info: [[1.000000, 4.000000], [2.000000, 5.000000], [3.000000, 6.000000]] -/
#guard_msgs in #eval do
  let t : Term [[2, 3]] [[3, 2]] := .op (.transpose 2 3) (.cons .here .nil) (.ret (.cons .here .nil))
  let (r, ()) ← t.run (ofList [2, 3] [1, 2, 3, 4, 5, 6], ())
  IO.println (repr r)

/-! `addRows` on random inputs agrees with the same sum computed in Lean. -/
#eval do
  let rows := random [3, 2] 1
  let x := random [2] 2
  let (r, ()) ← addRows.run (rows, x, ())
  let expected : Tensor [2] := .ofFn fun (j, ()) =>
    x.get (j, ()) + rows.get (0, j, ()) + rows.get (1, j, ()) + rows.get (2, j, ())
  expect "addRows on random inputs" (maxAbsDiff r expected < 1e-5)
