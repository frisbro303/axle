import Axle

/-! # The overhead of a call

`lake exe axle-overhead` measures the median time of a call that does almost nothing, and of one
that moves a million entries in and out, so the cost of calling XLA through PJRT can be seen. -/

open Axle

@[axle] def tiny (x : ℝ^[2]) : ℝ^[2] := x + x
@[axle] def big (x : ℝ^[1000000]) : ℝ^[1000000] := x + x

def timeMany {s : Shape} (n : ℕ) (run : IO (Tensor s)) : IO Float := do
  let _ ← run
  let mut ts := #[]
  for _ in [0:n] do
    let a ← IO.monoNanosNow
    let _ ← run
    let b ← IO.monoNanosNow
    ts := ts.push ((b - a).toFloat / 1e3)
  let s := ts.qsort (· < ·)
  return s[s.size / 2]!

def main : IO Unit := do
  let x : Tensor [2] := .ofList [1, 2]
  let f := tiny.run
  IO.println s!"axle tiny: {← timeMany 2000 (f x)} us"
  let y : Tensor [1000000] := .ofFn fun _ => 1
  let g := big.run
  IO.println s!"axle 1M in, 1M out: {← timeMany 200 (g y)} us"
