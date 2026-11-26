import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Linear algebra" =>

%%%
tag := "linear-algebra"
%%%

QR, Cholesky, triangular solves and symmetric eigendecompositions are XLA's own fast
implementations (`Expr.qrQ`, `Expr.qrR`, `Expr.cholesky`, `Expr.solveLower`,
`Expr.solveUpper`, `Expr.eighVectors`, `Expr.eighValues`). Nothing is assumed about their
floats: each result is checked by certificates.

{docstring Axle.qrCertified}

{docstring Axle.choleskyCertified}

{docstring Axle.eighCertified}

{docstring Axle.certifyRun}

```
#eval do
  let a : Tensor [3, 2] := .ofFn fun ⟨i, j, _⟩ => (i.val + 2 * j.val + 1).toFloat32
  let (_, r, c1, c2, c3) ← qrCertified a (by omega)
  return (c1.bound, c2.bound, c3.bound)   -- |QR - A| ≤ 3e-6, |QᵀQ - I| ≤ 1e-6, |tril R| ≤ 0
```

At 64 × 32 the certified bounds are about `7·10⁻⁶` for QR, `2·10⁻⁴` for Cholesky and the
eigendecomposition residual; a result corrupted in one entry by 1% fails its check.
