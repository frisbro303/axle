import Axle.Program.Api

/-! # What programs mean, in Mathlib terms

`simp` lemmas turning `meaning f` into ordinary matrix algebra:

```
example (A X B : Value [2, 2]) :
    (meaning (ins := [[2, 2], [2, 2], [2, 2]]) (out := [2, 2]) affine (A, X, B, ())).toMatrix =
      A.toMatrix * X.toMatrix + B.toMatrix := by
  unfold meaning
  simp only [trace_fun, traceable_fun, traceable_expr, affine, eval_add, Value.toMatrix_add,
    toMatrix_eval_mul, eval_arg]
  rfl
```
(see `Examples/MatMul.lean`).
-/

namespace Axle

variable {s : Shape} {m n k : ℕ} (ρ : NEnv)

/-! ## Inputs -/

@[simp] theorem meaning_def {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (f : F) (xs : Values ins) : meaning f xs = (trace f).eval (inputEnv ins 0 xs) := rfl

@[simp] theorem trace_fun {s : Shape} {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (f : Expr s → F) : trace f = Traceable.trace (f (.arg (.input 0))) 1 := rfl

@[simp] theorem traceable_fun {s : Shape} {F : Type} {ins : List Shape} {out : Shape}
    [Traceable F ins out] (f : Expr s → F) (i : ℕ) :
    Traceable.trace f i = Traceable.trace (f (.arg (.input i))) (i + 1) := rfl

@[simp] theorem traceable_expr {s : Shape} (e : Expr s) (i : ℕ) : Traceable.trace e i = e := rfl

@[simp] theorem trace_expr {s : Shape} (e : Expr s) : trace e = e := rfl

@[simp] theorem eval_arg (n : Name) : (Expr.arg (s := s) n).eval ρ = ρ.val s n := rfl

@[simp] theorem NEnv.set_val_same (t : Shape) (x : Name) (v : Value t) : (ρ.set t x v).val t x = v := by
  simp [NEnv.set]

@[simp] theorem NEnv.set_val_ne {t : Shape} {x n : Name} (v : Value t) (h : n ≠ x) :
    (ρ.set t x v).val s n = ρ.val s n := by
  simp [NEnv.set, h]

@[simp] theorem inputEnv_cons (t : Shape) (ins : List Shape) (i : ℕ) (v : Value t) (vs : Values ins) :
    inputEnv (t :: ins) i (v, vs) = (inputEnv ins (i + 1) vs).set t (.input i) v := rfl

/-! ## Operations -/

@[simp] theorem eval_add (a b : Expr s) : (a + b).eval ρ = a.eval ρ + b.eval ρ := rfl
@[simp] theorem eval_neg (a : Expr s) : (-a).eval ρ = -a.eval ρ := rfl
@[simp] theorem eval_sub (a b : Expr s) : (a - b).eval ρ = a.eval ρ - b.eval ρ := by
  funext i; show a.eval ρ i + -b.eval ρ i = _; simp [sub_eq_add_neg]
@[simp] theorem eval_hadamard (a b : Expr s) :
    (a.hadamard b).eval ρ = fun i => a.eval ρ i * b.eval ρ i := rfl
@[simp] theorem eval_smul (c : ℚ) (a : Expr s) : (c • a).eval ρ = (c : ℝ) • a.eval ρ := by
  funext i; show (c : ℝ) * a.eval ρ i = _; simp
@[simp] theorem eval_const (c : ℚ) : (Expr.const s c).eval ρ = fun _ => (c : ℝ) := rfl
@[simp] theorem eval_sqrt (a : Expr s) : a.sqrt.eval ρ = fun i => Real.sqrt (a.eval ρ i) := rfl
@[simp] theorem eval_abs (a : Expr s) : a.abs.eval ρ = fun i => |a.eval ρ i| := rfl
@[simp] theorem eval_div (a b : Expr s) : (a.div b).eval ρ = fun i => a.eval ρ i / b.eval ρ i := rfl

@[simp] theorem eval_sum (a : Expr s) : a.sum.eval ρ (show Index [] from ()) = ∑ i, a.eval ρ i := by
  show ∑ j : Index s, a.eval ρ (Index.append s (show Index [] from ()) j) = _; rfl

@[simp] theorem eval_eye : (Expr.eye n).eval ρ = Value.ofMatrix 1 := rfl

/-! ## Matrices -/

theorem sum_index1 (f : Index [n] → ℝ) : ∑ l, f l = ∑ j : Fin n, f (j, ()) := by
  exact Fintype.sum_equiv (Equiv.prodPUnit (Fin n)) _ _ fun _ => rfl

@[simp] theorem toMatrix_eval_mul (a : Matrix m n) (b : Matrix n k) :
    ((a * b).eval ρ).toMatrix = (a.eval ρ).toMatrix * (b.eval ρ).toMatrix := by
  ext i j
  show ∑ l : Index [n], a.eval ρ (i, l) *
    b.eval ρ (Index.append [k] (Index.append [n] (show Index [] from ()) l) (j, ())) = _
  rw [sum_index1]
  rfl

@[simp] theorem toMatrix_eval_transpose (a : Matrix m n) :
    (a.transpose.eval ρ).toMatrix = (a.eval ρ).toMatrix.transpose := rfl

@[simp] theorem toMatrix_eval_eye : ((Expr.eye n).eval ρ).toMatrix = 1 := rfl

end Axle
