import Axle

/-! # Benchmarks

`lake exe axle-bench` runs each benchmark program with `jit` and prints one JSON object per program:
the time of the first call (which includes compiling), the median time of later calls, and a
checksum of the result. `Bench/bench.py` runs the same programs, on the same inputs, with NumPy
and JAX, and `Bench/render.py` turns both into the documentation's page on performance. Inputs are
deterministic: entry `k` of an input with seed `c` is `((7k + c) mod 11 - 5) / d`. -/

open Axle Arr

namespace Axle.Bench

variable {A : Shape → Type} [ArrayOps A]

/-- A 512 × 512 matrix product. -/
def matmul512 (a b : A [512, 512]) : A [512, 512] := matmul a b

/-- A 2048 × 2048 matrix times a vector. -/
def mulVec2048 (a : A [2048, 2048]) (v : A [2048]) : A [2048] := mulVec a v

/-- How far the 256 columns of a 1024 × 256 matrix are from orthonormal. -/
def defect (X : A [1024, 256]) : A [] :=
  share (matmul (transpose X) X - eye 256) fun G => sum (G * G)

/-- A chain of entrywise operations over a million entries, summed. -/
def chain (x : A [1000000]) : A [] := sum (exp x * sqrt (abs x) + x)

/-- A thousand steps of explicit Euler for `x' = M x`, with `M` 64 × 64. -/
def euler (M : A [64, 64]) (x₀ : A [64]) : A [64] :=
  loop 1000 x₀ fun _ x => x + (0.01 : A []) • mulVec M x

/-- The deterministic input of shape `s` with seed `c` and divisor `d`. -/
def input (s : Shape) (c : ℕ) (d : Float) : Tensor s :=
  .ofFn fun i => (((((Index.equivFin s i).val * 7 + c) % 11 : ℕ).toFloat - 5) / d).toFloat32

/-- The median of some times. -/
def median (xs : Array Float) : Float :=
  let s := xs.qsort (· < ·)
  s[s.size / 2]!

/-- Time `run`: the first call, and the median of `reps` later ones, in milliseconds. -/
def time {s : Shape} (reps : ℕ) (run : IO (Tensor s)) : IO (Float × Float × Float) := do
  let t0 ← IO.monoNanosNow
  let r ← run
  let t1 ← IO.monoNanosNow
  let mut ts := #[]
  for _ in [0:reps] do
    let a ← IO.monoNanosNow
    let _ ← run
    let b ← IO.monoNanosNow
    ts := ts.push ((b - a).toFloat / 1e6)
  return ((t1 - t0).toFloat / 1e6, median ts, r.toList.foldl (· + ·) 0)

/-- One result as a JSON object. -/
def json (name : String) (r : Float × Float × Float) : String :=
  s!"\{\"bench\": \"{name}\", \"impl\": \"axle\", \"first_ms\": {r.1}, \"median_ms\": {r.2.1}, \"checksum\": {r.2.2}}"

end Axle.Bench

open Axle.Bench in
def main : IO Unit := do
  let reps := 20
  let a := input [512, 512] 1 8
  let b := input [512, 512] 2 8
  let f := jit matmul512
  IO.println (json "matmul512" (← time reps (f a b)))
  let m := input [2048, 2048] 3 8
  let v := input [2048] 4 8
  let f := jit mulVec2048
  IO.println (json "mulVec2048" (← time reps (f m v)))
  let x := input [1024, 256] 5 16
  let f := jit defect
  IO.println (json "defect" (← time reps (f x)))
  let y := input [1000000] 6 8
  let f := jit chain
  IO.println (json "chain" (← time reps (f y)))
  let mm := input [64, 64] 7 512
  let x0 := input [64] 8 8
  let f := jit euler
  IO.println (json "euler" (← time reps (f mm x0)))
