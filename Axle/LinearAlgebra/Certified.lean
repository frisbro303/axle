import Axle.Program.Api
import Axle.Term.Certificate

/-! # Linear algebra: computed by XLA, checked by certificates

QR, Cholesky, triangular solves and symmetric eigendecompositions are computed by XLA's own fast
implementations. Their floats are not described by a rounding rule; instead each comes with
checks — short programs such as `Q R - A` — whose exact values on the computed floats are bounded
by `certify` (`Term.certify`): nothing about how XLA computed the factorization is trusted, and
the bound does not degrade with its algorithm. -/

namespace Axle

/-! ## The operations -/

namespace Expr

variable {m n k : ℕ}

/-- `Q` of a thin QR factorization `A = Q R` (XLA). -/
def qrQ (a : Matrix m n) (h : n ≤ m := by omega) : Matrix m n :=
  .op (.qr [] m n h) ⟨0, by simp⟩ (fun j => absurd j.isLt (by simp [Op.indices])) (.cons a .nil)

/-- `R` of a thin QR factorization `A = Q R` (XLA). -/
def qrR (a : Matrix m n) (h : n ≤ m := by omega) : Matrix n n :=
  .op (.qr [] m n h) ⟨1, by simp⟩ (fun j => absurd j.isLt (by simp [Op.indices])) (.cons a .nil)

/-- The Cholesky factor `L` (`L Lᵀ = A`) of a symmetric positive definite matrix (XLA). -/
def cholesky (a : Matrix n n) : Matrix n n := apply (.cholesky [] n) rfl (.cons a .nil)

/-- `X` with `L X = B`, `L` lower triangular (XLA). -/
def solveLower (l : Matrix n n) (b : Matrix n k) : Matrix n k :=
  apply (.solveLower [] n k) rfl (.cons l (.cons b .nil))

/-- `X` with `U X = B`, `U` upper triangular (XLA). -/
def solveUpper (u : Matrix n n) (b : Matrix n k) : Matrix n k :=
  apply (.solveUpper [] n k) rfl (.cons u (.cons b .nil))

/-- Eigenvectors `V` (columns) of a symmetric matrix (XLA). -/
def eighVectors (a : Matrix n n) : Matrix n n :=
  .op (.eigh [] n) ⟨0, by simp⟩ (fun j => absurd j.isLt (by simp [Op.indices])) (.cons a .nil)

/-- Eigenvalues (ascending) of a symmetric matrix (XLA). -/
def eighValues (a : Matrix n n) : Vector n :=
  .op (.eigh [] n) ⟨1, by simp⟩ (fun j => absurd j.isLt (by simp [Op.indices])) (.cons a .nil)

end Expr

/-! ## Checks -/

/-- `Q R - A`. -/
def qrResidual {m n : ℕ} (a q : Matrix m n) (r : Matrix n n) : Matrix m n := q * r - a
/-- `Qᵀ Q - I`. -/
def orthResidual {m n : ℕ} (q : Matrix m n) : Matrix n n := q.transpose * q - Expr.eye n
/-- `X ⊙ M`: the entries of `X` where the 0/1 mask `M` is `1` (to check triangularity). -/
def maskedPart {m n : ℕ} (x mask : Matrix m n) : Matrix m n := x.hadamard mask
/-- `L Lᵀ - A`. -/
def choleskyResidual {n : ℕ} (a l : Matrix n n) : Matrix n n := l * l.transpose - a
/-- `A X - B`. -/
def solveResidual {n k : ℕ} (a : Matrix n n) (x b : Matrix n k) : Matrix n k := a * x - b
/-- `A V - V diag(w)`. -/
def eighResidual {n : ℕ} (a v : Matrix n n) (w : Vector n) : Matrix n n :=
  a * v - v.hadamard (Expr.broadcast [n] w)

/-! ## Certifying -/

/-- The unit roundoff of `Float32`, as a rational. -/
def u32Q : ℚ := 1 / 2 ^ 24

/-- **The certificate theorem for a check written as a program.** If the check `f` compiles to
`t` (a check of size within `Float32`'s range: `t.checkable`, `t.dimSafeQ u32Q`, amplification
`A < 2`), then for any float inputs `x` (as reals), any result `C` the hardware may return for
`t`, and any result `M` it may return for `t`'s majorant on `|x|`:
`|meaning f x| ≤ |C| + (A - 1) / (2 - A) · M`, entrywise. -/
theorem check_certify {F : Type} {ins : List Shape} {s : Shape} [Traceable F ins s] (f : F)
    {t : Term (Shape.kinds ins) [s]} (ht : compileFn f = some t) (hc : t.checkable)
    (hd : t.dimSafeQ u32Q) (hA : (t.ampQ u32Q (AEnvQ.one _)).1 < 2) (x : Values ins)
    {C M : Values [s]} (hC : t.Allowed (u32Q : ℝ) (Env.ofValues x) C)
    (hM : t.majorant.Allowed (u32Q : ℝ) (Env.abs _ (Env.ofValues x)) M) (i : Index s) :
    |meaning f x i| ≤ |C.1 i| + (((t.ampQ u32Q (AEnvQ.one _)).1 - 1) / (2 - (t.ampQ u32Q (AEnvQ.one _)).1) : ℚ) * M.1 i := by
  have hamp : (t.amp (u32Q : ℝ) (AEnv.one _)).1 = (((t.ampQ u32Q (AEnvQ.one _)).1 : ℚ) : ℝ) := by
    rw [← AEnvQ.one_cast, ← Term.ampQ_cast _ t _ hc]; rfl
  have h := t.certify (by norm_num [u32Q]) hc (t.dimSafe_of_dimSafeQ _ hd) (Env.ofValues x)
    (by rw [hamp]; exact_mod_cast hA) hC hM i
  rw [compileFn_meaning f ht, hamp] at h
  exact_mod_cast h

/-- The result of a certified check: the largest computed entry, and a bound on every exact
entry. -/
structure CertResult where
  /-- `maxᵢ |C i|`. -/
  computed : Float
  /-- An upper bound on every `|exact check i|`. -/
  bound : Float
  deriving Repr

/-- `|x|` of each entry (exact). -/
def Tensor.abs {s : Shape} (t : Tensor s) : Tensor s :=
  .ofFn fun i => let x := t.get i; if 0 ≤ x then x else -x

def Tensors.abs : {ss : List Shape} → Tensors ss → Tensors ss
  | [], _ => ()
  | _ :: _, (t, ts) => (t.abs, Tensors.abs ts)

/-- The certificate constant as a (slightly larger) `Float`. -/
def certConstFloat (q : ℚ) : Float := (Float.ofInt q.num / Float.ofNat q.den) * 1.000001

/-- **Run a check on XLA and certify it**: runs the check and its majorant, and combines them as
in `check_certify`. (The final maximum and scaling are `Float` arithmetic with a `10⁻⁶` margin.) -/
def certifyRun {F : Type} {ins : List Shape} {s : Shape} [Traceable F ins s] (f : F) :
    Curried ins (IO CertResult) := curry ins fun xs => do
  let some t := compileFn f | throw (IO.userError "axle: the check does not compile")
  unless t.checkable && t.dimSafeQ u32Q do throw (IO.userError "axle: not a certificate check")
  let A := (t.ampQ u32Q (AEnvQ.one _)).1
  unless A < 2 do throw (IO.userError "axle: certificate check too large for Float32")
  let κ := certConstFloat ((A - 1) / (2 - A))
  let c := (← t.run xs).1.toList
  let m := (← t.majorant.run (Tensors.abs xs)).1.toList
  let mut comp := 0.0
  let mut bnd := 0.0
  for (ci, mi) in c.zip m do
    let r := ci.toFloat.abs
    comp := max comp r
    bnd := max bnd ((r + κ * mi.toFloat) * 1.000001)
  return ⟨comp, bnd⟩

/-! ## Certified factorizations -/

/-- The strictly lower triangular 0/1 mask. -/
def lowerMask (n : ℕ) : Tensor [n, n] := .ofFn fun ⟨i, j, _⟩ => if j.val < i.val then 1 else 0
/-- The strictly upper triangular 0/1 mask. -/
def upperMask (n : ℕ) : Tensor [n, n] := .ofFn fun ⟨i, j, _⟩ => if i.val < j.val then 1 else 0

/-- QR on XLA, with certified bounds on `|QR - A|`, `|QᵀQ - I|` and `R` below the diagonal. -/
def qrCertified {m n : ℕ} (a : Tensor [m, n]) (h : n ≤ m) :
    IO (Tensor [m, n] × Tensor [n, n] × CertResult × CertResult × CertResult) := do
  let q ← jit (fun x : Matrix m n => x.qrQ h) a
  let r ← jit (fun x : Matrix m n => x.qrR h) a
  let c1 ← certifyRun (fun (x q' : Matrix m n) (r' : Matrix n n) => qrResidual x q' r') a q r
  let c2 ← certifyRun (fun q' : Matrix m n => orthResidual q') q
  let c3 ← certifyRun (fun (r' mk : Matrix n n) => maskedPart r' mk) r (lowerMask n)
  return (q, r, c1, c2, c3)

/-- Cholesky on XLA, with certified bounds on `|L Lᵀ - A|` and `L` above the diagonal. -/
def choleskyCertified {n : ℕ} (a : Tensor [n, n]) :
    IO (Tensor [n, n] × CertResult × CertResult) := do
  let l ← jit (fun x : Matrix n n => x.cholesky) a
  let c1 ← certifyRun (fun (x l' : Matrix n n) => choleskyResidual x l') a l
  let c2 ← certifyRun (fun (l' mk : Matrix n n) => maskedPart l' mk) l (upperMask n)
  return (l, c1, c2)

/-- Symmetric eigendecomposition on XLA, with certified bounds on `|A V - V diag(w)|` and
`|VᵀV - I|`. -/
def eighCertified {n : ℕ} (a : Tensor [n, n]) :
    IO (Tensor [n, n] × Tensor [n] × CertResult × CertResult) := do
  let v ← jit (fun x : Matrix n n => x.eighVectors) a
  let w ← jit (fun x : Matrix n n => x.eighValues) a
  let c1 ← certifyRun (fun (x v' : Matrix n n) (w' : Vector n) => eighResidual x v' w') a v w
  let c2 ← certifyRun (fun v' : Matrix n n => orthResidual v') v
  return (v, w, c1, c2)

/-! ## Certified solves -/

/-- `X` with `L X = B` for lower triangular `L` (XLA), with a certified bound on `|L X - B|`. -/
def solveLowerCertified {n k : ℕ} (l : Tensor [n, n]) (b : Tensor [n, k]) :
    IO (Tensor [n, k] × CertResult) := do
  let x ← jit (fun (l' : Matrix n n) (b' : Matrix n k) => Expr.solveLower l' b') l b
  let c ← certifyRun (fun (l' : Matrix n n) (x' b' : Matrix n k) => solveResidual l' x' b') l x b
  return (x, c)

/-- `X` with `U X = B` for upper triangular `U` (XLA), with a certified bound on `|U X - B|`. -/
def solveUpperCertified {n k : ℕ} (u : Tensor [n, n]) (b : Tensor [n, k]) :
    IO (Tensor [n, k] × CertResult) := do
  let x ← jit (fun (u' : Matrix n n) (b' : Matrix n k) => Expr.solveUpper u' b') u b
  let c ← certifyRun (fun (u' : Matrix n n) (x' b' : Matrix n k) => solveResidual u' x' b') u x b
  return (x, c)

/-- `X` with `A X = B` for a square matrix `A`: `X = R⁻¹ Qᵀ B` from XLA's QR, with a certified
bound on `|A X - B|`. The check is on the original `A`, so nothing about the QR is trusted. -/
def solveCertified {n k : ℕ} (a : Tensor [n, n]) (b : Tensor [n, k]) :
    IO (Tensor [n, k] × CertResult) := do
  let x ← jit (fun (a' : Matrix n n) (b' : Matrix n k) =>
    Expr.solveUpper (a'.qrR le_rfl) ((a'.qrQ le_rfl).transpose * b')) a b
  let c ← certifyRun (fun (a' : Matrix n n) (x' b' : Matrix n k) => solveResidual a' x' b') a x b
  return (x, c)

/-- `X` with `A X = B` for a symmetric positive definite `A`: `X = L⁻ᵀ L⁻¹ B` from XLA's
Cholesky, with a certified bound on `|A X - B|`. -/
def solveSPDCertified {n k : ℕ} (a : Tensor [n, n]) (b : Tensor [n, k]) :
    IO (Tensor [n, k] × CertResult) := do
  let x ← jit (fun (a' : Matrix n n) (b' : Matrix n k) =>
    share a'.cholesky fun l => Expr.solveUpper l.transpose (Expr.solveLower l b')) a b
  let c ← certifyRun (fun (a' : Matrix n n) (x' b' : Matrix n k) => solveResidual a' x' b') a x b
  return (x, c)

end Axle
