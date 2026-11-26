import Tests.Check

/-! XLA's factorizations with certificates: the certified bounds are small, cover the computed
residuals, and a corrupted result fails its certificate. -/

open Axle Axle.Tests

def runCertified : IO String := do
  let a := random [64, 32] 3
  let (q, r, c1, c2, c3) ← qrCertified a (by omega)
  expect s!"QR: bounds cover the computed residuals"
    (c1.computed ≤ c1.bound && c2.computed ≤ c2.bound && c3.computed ≤ c3.bound)
  expect s!"QR: |QR - A| ≤ {c1.bound} ≤ 1e-4" (c1.bound ≤ 1e-4)
  expect s!"QR: |QᵀQ - I| ≤ {c2.bound} ≤ 1e-4" (c2.bound ≤ 1e-4)
  expect s!"QR: R upper triangular to {c3.bound}" (c3.bound ≤ 1e-4)
  -- A symmetric positive definite matrix: AᵀA + 32 I.
  let s ← jit (fun x : Matrix 64 32 => x.transpose * x + (32 : ℚ) • Expr.eye 32) a
  let (_, d1, d2) ← choleskyCertified s
  expect s!"Cholesky: |LLᵀ - S| ≤ {d1.bound}" (d1.computed ≤ d1.bound && d1.bound ≤ 1e-3)
  expect s!"Cholesky: L lower triangular to {d2.bound}" (d2.bound ≤ 1e-3)
  let (_, _, e1, e2) ← eighCertified s
  expect s!"eigh: |SV - V diag w| ≤ {e1.bound}" (e1.computed ≤ e1.bound && e1.bound ≤ 1e-2)
  expect s!"eigh: |VᵀV - I| ≤ {e2.bound}" (e2.bound ≤ 1e-4)
  -- Solves: a general square system (via QR) and a positive definite one (via Cholesky).
  let sq := random [32, 32] 5
  let rhs := random [32, 4] 6
  let (_, g1) ← solveCertified sq rhs
  expect s!"solve: |AX - B| ≤ {g1.bound}" (g1.computed ≤ g1.bound && g1.bound ≤ 1e-3)
  let (_, g2) ← solveSPDCertified s (random [32, 4] 8)
  expect s!"SPD solve: |SX - B| ≤ {g2.bound}" (g2.computed ≤ g2.bound && g2.bound ≤ 1e-3)
  let (l, _, _) ← choleskyCertified s
  let (_, g3) ← solveLowerCertified l rhs
  expect s!"triangular solve: |LX - B| ≤ {g3.bound}" (g3.computed ≤ g3.bound && g3.bound ≤ 1e-3)
  -- A corrupted Q fails: its computed residual is far above the honest bound.
  let q' : Tensor [64, 32] := .ofFn fun i => q.get i * (if (Index.equivFin _ i).val == 70 then 1.01 else 1)
  let bad ← certifyRun (fun (x q'' : Matrix 64 32) (r'' : Matrix 32 32) => qrResidual x q'' r'') a q' r
  expect s!"a corrupted Q is detected ({bad.computed} vs honest bound {c1.bound})"
    (bad.computed > 100 * c1.bound)
  return s!"QR {c1.bound} {c2.bound} {c3.bound}; Cholesky {d1.bound}; eigh {e1.bound} {e2.bound}; solve {g1.bound} {g2.bound} {g3.bound}"

#eval runCertified
