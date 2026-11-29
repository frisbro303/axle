import Axle
open Axle Arr

def tiny {A : Shape → Type} [ArrayOps A] (x : A [2]) : A [2] := x + x
def big {A : Shape → Type} [ArrayOps A] (x : A [1000000]) : A [1000000] := x + x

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
  let f := jit tiny
  IO.println s!"axle tiny: {← timeMany 2000 (f x)} us"
  let y : Tensor [1000000] := .ofFn fun _ => 1
  let g := jit big
  IO.println s!"axle 1M in, 1M out: {← timeMany 200 (g y)} us"
