import Axle.Trace.Ops

/-! # Programs as mathematics

A program at `A := Value` is a function of exact real tensors. These `simp` lemmas turn it into
Mathlib's terms: entrywise arithmetic becomes arithmetic of functions, and matrix products,
matrix–vector products, dot products, transposes, sums and the identity become Mathlib's, read
through `Value.toMatrix`, `toVec` and `toReal`. For example:

```
def affine {A} [ArrayOps A] (M : A [2, 2]) (x b : A [2]) : A [2] := mulVec M x + b

example (M : Value [2, 2]) (x b : Value [2]) :
    (affine M x b).toVec = M.toMatrix *ᵥ x.toVec + b.toVec := by
  simp [affine]
```
-/

namespace Axle

open StableHLO Arr
open scoped Matrix

variable {A : Shape → Type} [ArrayOps A] {s t : Shape} {m n k : ℕ}

/-! ## The API, in terms of `ArrayOps` -/

namespace Arr

@[simp] theorem add_def (a b : A s) : a + b = ArrayOps.binary .add a b := rfl
@[simp] theorem sub_def (a b : A s) : a - b = ArrayOps.binary .subtract a b := rfl
@[simp] theorem mul_def (a b : A s) : a * b = ArrayOps.binary .multiply a b := rfl
@[simp] theorem div_def (a b : A s) : a / b = ArrayOps.binary .divide a b := rfl
@[simp] theorem neg_def (a : A s) : -a = ArrayOps.unary .negate a := rfl
@[simp] theorem ofNat_def (c : ℕ) : (OfNat.ofNat c : A s) = ArrayOps.const s c := rfl
@[simp] theorem smul_def (c : A []) (a : A s) : c • a = scale c a := rfl
@[simp] theorem getElem_def (a : A (n :: s)) (i : @ArrayOps.Ctr A _) : a[i] = ArrayOps.index a i := rfl

end Arr

/-! ## Exact values -/

section Value

variable (a b : Value s)

@[simp] theorem binary_add_value : ArrayOps.binary .add a b = a + b := rfl
@[simp] theorem binary_sub_value : ArrayOps.binary .subtract a b = a - b := rfl
@[simp] theorem binary_mul_value : ArrayOps.binary .multiply a b = a * b := rfl
@[simp] theorem binary_div_value : ArrayOps.binary .divide a b = a / b := rfl
@[simp] theorem unary_neg_value : ArrayOps.unary .negate a = -a := rfl
@[simp] theorem unary_abs_value : ArrayOps.unary .abs a = fun i => |a i| := rfl
@[simp] theorem unary_sqrt_value : ArrayOps.unary .sqrt a = fun i => Real.sqrt (a i) := rfl
@[simp] theorem unary_exp_value : ArrayOps.unary .exponential a = fun i => Real.exp (a i) := rfl

@[simp] theorem abs_value : Arr.abs a = fun i => |a i| := rfl
@[simp] theorem sqrt_value : Arr.sqrt a = fun i => Real.sqrt (a i) := rfl
@[simp] theorem exp_value : Arr.exp a = fun i => Real.exp (a i) := rfl
@[simp] theorem unary_sign_value : ArrayOps.unary .sign a = fun i => (SignType.sign (a i) : ℝ) := rfl
@[simp] theorem sign_value : Arr.sign a = fun i => (SignType.sign (a i) : ℝ) := rfl

@[simp] theorem const_value (c : ℚ) : (ArrayOps.const s c : Value s) = fun _ => (c : ℝ) := rfl
@[simp] theorem arr_const_value (c : ℚ) : (Arr.const s c : Value s) = fun _ => (c : ℝ) := rfl

@[simp] theorem share_value (v : Value t) (body : Value t → Value s) : share v body = body v := rfl

@[simp] theorem loop_value (n : ℕ) (init : Value s) (body : ℕ → Value s → Value s) :
    loop n init body = Fin.foldl n (fun M i => body i M) init := foldLoop_eq _ _ _

@[simp] theorem index_value (a : Value (n :: s)) (i : ℕ) :
    (ArrayOps.index a i : Value s) = fun j => if h : 0 < n then a (clampIndex n h i, j) else 0 :=
  rfl

@[simp] theorem clampIndex_fin (h : 0 < n) (i : Fin n) : clampIndex n h (i : ℕ) = i := by
  ext
  simp [clampIndex]
  omega

theorem Value.cast_apply {u : Shape} (h : u = s) (v : Value u) (i : Index s) :
    (h ▸ v : Value s) i = v (h ▸ i) := by
  subst h
  rfl

@[simp] theorem scale_value (c : Value []) : scale c a = fun i => c () * a i := by
  funext i
  show (List.append_nil s ▸ broadcast s c : Value s) i * a i = _
  rw [Value.cast_apply]
  rfl

@[simp] theorem toMatrix_matmul (a : Value [m, k]) (b : Value [k, n]) :
    (matmul a b).toMatrix = a.toMatrix * b.toMatrix := by
  ext i j
  simp only [Value.toMatrix, Matrix.of_apply, Matrix.mul_apply]
  exact (sumIdx_eq _).trans (Index.sum_vector _)

@[simp] theorem toVec_mulVec (a : Value [m, n]) (v : Value [n]) :
    (mulVec a v).toVec = a.toMatrix *ᵥ v.toVec := by
  ext i
  simp only [Value.toVec, Value.toMatrix, Matrix.mulVec, dotProduct, Matrix.of_apply]
  exact (sumIdx_eq _).trans (Index.sum_vector _)

@[simp] theorem toReal_dot (v w : Value [n]) : (dot v w).toReal = v.toVec ⬝ᵥ w.toVec := by
  simp only [Value.toReal, Value.toVec, dotProduct]
  exact (sumIdx_eq _).trans (Index.sum_vector _)

@[simp] theorem Value.toVec_const_zero : Value.toVec (fun _ => (0 : ℝ) : Value [n]) = 0 := rfl
@[simp] theorem Value.toMatrix_const_zero :
    Value.toMatrix (fun _ => (0 : ℝ) : Value [m, n]) = 0 := rfl

@[simp] theorem toMatrix_transpose (a : Value [m, n]) : (transpose a).toMatrix = a.toMatrixᵀ := rfl

@[simp] theorem toMatrix_eye : (eye n : Value [n, n]).toMatrix = 1 := by
  ext i j
  simp [Value.toMatrix, eye, ArrayOps.eye, Matrix.one_apply]

@[simp] theorem toReal_sum (a : Value s) : (sum a).toReal = ∑ i, a i := by
  simp [Value.toReal, sum, sumLast, ArrayOps.sumLast]
  rfl

end Value

end Axle
