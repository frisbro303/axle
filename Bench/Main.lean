import Axle

/-! # Benchmarks

`lake exe axle-bench` runs each benchmark function, declared with `@[jit]`, and prints one JSON
object per function: the time of the first call (which includes compiling), the median time of
later calls, and a checksum of the result. `Bench/bench.py` runs the same functions, on the same
inputs, with NumPy and JAX, and `Bench/render.py` turns both into the documentation's page on
performance. Inputs are deterministic: entry `k` of an input with seed `c` is
`((7k + c) mod 11 - 5) / d`. -/

open Axle
open scoped Matrix

namespace Axle.Bench

/-- A 512 × 512 matrix product. -/
@[jit] def matmul512 (a b : ℝ^[512, 512]) : ℝ^[512, 512] := a * b

/-- A 2048 × 2048 matrix times a vector. -/
@[jit] def mulVec2048 (a : ℝ^[2048, 2048]) (v : ℝ^[2048]) : ℝ^[2048] := a * v

/-- How far the 256 columns of a 1024 × 256 matrix are from orthonormal. -/
@[jit] def defect (X : ℝ^[1024, 256]) : ℝ := ∑ i, ∑ j, (Xᵀ * X - 1)[i, j] ^ 2

/-- A chain of entrywise operations over a million entries, summed. -/
@[jit] def chain (x : ℝ^[1000000]) : ℝ := ∑ i, (Real.exp (x i) * Real.sqrt |x i| + x i)

/-- A thousand steps of explicit Euler for `x' = M x`, with `M` 64 × 64. -/
@[jit] def euler (M : ℝ^[64, 64]) (x₀ : ℝ^[64]) : ℝ^[64] :=
  (fun (x : ℝ^[64]) => x + (0.01 : ℝ) • (M * x))^[1000] x₀

/-- The gradient of a least-squares loss, over a 1024 × 256 matrix. -/
@[jit] def lsqGrad (X : ℝ^[1024, 256]) (w : ℝ^[256]) (y : ℝ^[1024]) : ℝ^[256] :=
  ∇ (fun w => ‖X * w - y‖₂²) w

/-- A smooth activation, `√(z² + 1)` at each entry. -/
noncomputable def act (Z : ℝ^[256, 64]) : ℝ^[256, 64] := ⊞ i j => Real.sqrt (Z[i, j] ^ 2 + 1)

/-- The gradient of a two-layer network's squared error with respect to its first layer. -/
@[jit] def mlpGrad (X : ℝ^[256, 64]) (W V Y : ℝ^[64, 64]) : ℝ^[64, 64] :=
  ∇ (fun W => ∑ i, ∑ j, (act (X * W) * V - X * Y)[i, j] ^ 2) W

/-- One layer of a deep network, `√((W x)² + 1)` at each entry. -/
noncomputable def layer (W : ℝ^[64, 64]) (x : ℝ^[64]) : ℝ^[64] :=
  ⊞ i => Real.sqrt ((W * x) i ^ 2 + 1)

/-- The gradient of eight layers with the same weights, summed, with respect to the weights. -/
@[jit] def deepGrad (W : ℝ^[64, 64]) (x : ℝ^[64]) : ℝ^[64, 64] :=
  ∇ (fun W => ∑ i, layer W (layer W (layer W (layer W (layer W (layer W (layer W (layer W x)))))))
    i) W

/-- The deterministic input of shape `s` with seed `c` and divisor `d`. -/
def input (s : Shape) (c : ℕ) (d : Float) : Tensor s :=
  .ofFn fun i => (((((Index.equivFin s i).val * 7 + c) % 11 : ℕ).toFloat - 5) / d).toFloat32

/-- The median of some times. -/
def median (xs : Array Float) : Float :=
  let s := xs.qsort (· < ·)
  s[s.size / 2]!

/-- Time `run`: the first call, and the median of the later ones, in milliseconds. Later calls run
for at least `budget` milliseconds and at least `minCalls` times, at most `maxCalls`. -/
def time {s : Shape} (run : IO (Tensor s)) (budget : Float := 1000) (minCalls : ℕ := 10)
    (maxCalls : ℕ := 2000) : IO (Float × Float × Float) := do
  let t0 ← IO.monoNanosNow
  let r ← run
  let t1 ← IO.monoNanosNow
  let mut ts := #[]
  let mut total := 0.0
  for _ in [0:maxCalls] do
    if ts.size ≥ minCalls && total ≥ budget then break
    let a ← IO.monoNanosNow
    let _ ← run
    let b ← IO.monoNanosNow
    let t := (b - a).toFloat / 1e6
    ts := ts.push t
    total := total + t
  return ((t1 - t0).toFloat / 1e6, median ts, r.toList.foldl (· + ·) 0)

/-- One result as a JSON object. -/
def json (name : String) (r : Float × Float × Float) : String :=
  s!"\{\"bench\": \"{name}\", \"impl\": \"axle\", \"first_ms\": {r.1}, \"median_ms\": {r.2.1}, \"checksum\": {r.2.2}}"

end Axle.Bench

open Axle.Bench in
def main : IO Unit := do
  let a := input [512, 512] 1 8
  let b := input [512, 512] 2 8
  let f := matmul512.run
  IO.println (json "matmul512" (← time (f a b)))
  let m := input [2048, 2048] 3 8
  let v := input [2048] 4 8
  let f := mulVec2048.run
  IO.println (json "mulVec2048" (← time (f m v)))
  let x := input [1024, 256] 5 16
  let f := defect.run
  IO.println (json "defect" (← time (f x)))
  let y := input [1000000] 6 8
  let f := chain.run
  IO.println (json "chain" (← time (f y)))
  let mm := input [64, 64] 7 512
  let x0 := input [64] 8 8
  let f := euler.run
  IO.println (json "euler" (← time (f mm x0)))
  let X := input [1024, 256] 9 64
  let w := input [256] 10 8
  let y := input [1024] 11 8
  let f := lsqGrad.run
  IO.println (json "lsqGrad" (← time (f X w y)))
  let X := input [256, 64] 12 8
  let W := input [64, 64] 13 64
  let V := input [64, 64] 14 64
  let Y := input [64, 64] 15 64
  let f := mlpGrad.run
  IO.println (json "mlpGrad" (← time (f X W V Y)))
  let W := input [64, 64] 16 256
  let x := input [64] 17 8
  let f := deepGrad.run
  IO.println (json "deepGrad" (← time (f W x)))
