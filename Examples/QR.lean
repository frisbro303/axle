import Axle

/-! QR on XLA, with certified residuals. -/

open Axle

#eval do
  let a : Tensor [3, 2] := .ofFn fun ⟨i, j, _⟩ => (i.val + 2 * j.val + 1).toFloat32
  let (_, r, c1, c2, c3) ← qrCertified a (by omega)
  return s!"R = {repr r}\n|QR - A| ≤ {c1.bound}, |QᵀQ - I| ≤ {c2.bound}, |tril R| ≤ {c3.bound}"
