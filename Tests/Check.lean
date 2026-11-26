import Axle

/-! Shared helpers. Each test is an `#eval` that throws on failure, so a failing check fails
`lake build Tests` (which needs `AXLE_PJRT_PLUGIN`). -/

namespace Axle.Tests

def expect (name : String) (ok : Bool) : IO Unit :=
  unless ok do throw (IO.userError s!"FAILED: {name}")

/-- A deterministic pseudo-random tensor with entries in `[-1, 1)`. -/
def random (s : Shape) (seed : ℕ) : Tensor s :=
  .ofFn fun i =>
    let k := (Index.equivFin s i).val
    let x : UInt64 := (seed.toUInt64 * 0x9E3779B97F4A7C15) ^^^ (k.toUInt64 * 0xBF58476D1CE4E5B9)
    let x := (x ^^^ (x >>> 30)) * 0xBF58476D1CE4E5B9
    let x := (x ^^^ (x >>> 27)) * 0x94D049BB133111EB
    let x := x ^^^ (x >>> 31)
    ((x >>> 40).toFloat.toFloat32 / 8388608.0) - 1.0

/-- A tensor of small integers (all sums and products exact in `Float32`). -/
def ints (s : Shape) (seed : ℕ) : Tensor s :=
  .ofFn fun i => (((Index.equivFin s i).val * 7 + seed) % 11 : ℕ).toFloat32 - 5

def maxAbsDiff {s : Shape} (a b : Tensor s) : Float :=
  (a.toList.zip b.toList).foldl (fun m (x, y) => max m (Float.abs (x.toFloat - y.toFloat))) 0

end Axle.Tests
