import Tests.Check

/-! Certified QR at the sizes of the restructuring plan: the certified bounds on `|QR - A|`,
`|QᵀQ - I|` and `R` below the diagonal, and the time taken (`lake build Bench`). -/

open Axle Axle.Tests

def qrAt (m n : ℕ) (h : n ≤ m) : IO String := do
  let a := random [m, n] 7
  let t0 ← IO.monoMsNow
  let (_, _, c1, c2, c3) ← qrCertified a h
  let t1 ← IO.monoMsNow
  expect s!"QR {m}×{n}: bounds cover the computed residuals"
    (c1.computed ≤ c1.bound && c2.computed ≤ c2.bound && c3.computed ≤ c3.bound)
  return s!"{m}×{n}: |QR - A| ≤ {c1.bound} (computed {c1.computed}), |QᵀQ - I| ≤ {c2.bound} (computed {c2.computed}), |tril R| ≤ {c3.bound}; {t1 - t0} ms"

#eval qrAt 4 3 (by omega)
#eval qrAt 256 128 (by omega)
#eval qrAt 1024 512 (by omega)
