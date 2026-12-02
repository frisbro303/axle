import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Program.Derivative

/-! # Gradients of reified functions

The reifier compiles `∇ f x` to the backward pass of `f`'s expression (`back`), which computes
Mathlib's gradient wherever every operation is differentiable at its inputs (`back_gradient`).
Every operation is differentiable everywhere except `|x|` and `Real.sqrt x` where `x = 0`, and
`x / y` where `y = 0`. So for each of those in the function, the reifier asks that the user's own
term `x` or `y` is never zero, as a goal in Mathlib's terms that `positivity` or the user's
`differentiable_by` proves. The lemmas here turn those proofs into one that the program is
differentiable at its inputs (`DiffAt`), operation by operation. -/

namespace Axle

open StableHLO

/-- The gradient on values, read as Mathlib's types, is `gradView`, which `∇` is. -/
theorem view_gradientOf {s : Shape} (φ : View s → ℝ) (v : Value s) :
    (gradientOf (fun w : Value s => φ w.view) v).view = gradView φ v.view := by
  simp only [gradView, Value.ofView_view]
  rfl

/-- Every entry of a tensor, read as Mathlib's types, is nonzero: `x ≠ 0` for a number, and for
every `i`, the entries of `X i` for a tensor. -/
def View.AllNe : {s : Shape} → View s → Prop
  | [], x => x ≠ 0
  | _ :: _, X => ∀ i, View.AllNe (X i)

theorem View.allNe_value : {s : Shape} → (v : Value s) → View.AllNe v.view → ∀ i, v i ≠ 0
  | [], _, h, () => h
  | _ :: s, v, h, (j, i) => View.allNe_value (s := s) (fun is => v (j, is)) (h j) i

/-- `|a|` and `Real.sqrt a` are differentiable at every entry of `a` that the user's term `X` shows
is nonzero. -/
theorem unary_differentiableAt {Γ : Ctx} (ρ : Env Γ) (f : UnaryFn) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllNe X) :
    ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i) :=
  fun i => f.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hX) i

/-- `a / b` is differentiable at every entry where the user's term `Y` for `b` is nonzero. -/
theorem divide_differentiableAt {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a b : Expr Γ s) (Y : View s)
    (h : (b.eval ρ).view = Y) (hY : View.AllNe Y) :
    ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2) (a.eval ρ i, b.eval ρ i) :=
  fun i => BinaryFn.divide.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hY) i

/-- Every entry of a tensor, read as Mathlib's types, is positive. -/
def View.AllPos : {s : Shape} → View s → Prop
  | [], x => 0 < x
  | _ :: _, X => ∀ i, View.AllPos (X i)

theorem View.allPos_value : {s : Shape} → (v : Value s) → View.AllPos v.view → ∀ i, 0 < v i
  | [], _, h, () => h
  | _ :: s, v, h, (j, i) => View.allPos_value (s := s) (fun is => v (j, is)) (h j) i

/-- `Real.sqrt a` is differentiable at every entry of `a` that the user's term `X` shows is
positive. -/
theorem sqrt_differentiableAt {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllPos X) :
    ∀ i, DifferentiableAt ℝ UnaryFn.sqrt.eval (a.eval ρ i) :=
  fun i => UnaryFn.differentiableAt_of_twice .sqrt (View.allPos_value _ (h ▸ hX) i)

/-- `|a|` is differentiable twice over at every entry the user's term `X` shows is nonzero. -/
theorem abs_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllNe X) : ∀ i, UnaryFn.abs.Twice (a.eval ρ i) :=
  fun i => View.allNe_value _ (h ▸ hX) i

/-- `Real.sqrt a` is differentiable twice over at every entry the user's term `X` shows is
positive. -/
theorem sqrt_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (a : Expr Γ s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllPos X) : ∀ i, UnaryFn.sqrt.Twice (a.eval ρ i) :=
  fun i => View.allPos_value _ (h ▸ hX) i

/-- `a / b` is differentiable twice over at every entry where the user's term `Y` for `b` is
nonzero. -/
theorem divide_twice {Γ : Ctx} (ρ : Env Γ) {s : Shape} (b : Expr Γ s) (Y : View s)
    (h : (b.eval ρ).view = Y) (hY : View.AllNe Y) : ∀ i, BinaryFn.divide.Twice (b.eval ρ i) :=
  fun i => View.allNe_value _ (h ▸ hY) i


theorem normSq_nonneg {n : ℕ} (x : Fin n → ℝ) : 0 ≤ normSq x := by
  simp only [normSq, dotProduct]
  exact Finset.sum_nonneg fun i _ => mul_self_nonneg (x i)

namespace Reify

open Lean Meta Mathlib.Meta.Positivity Qq in
/-- `positivity` knows that `‖x‖₂²` is nonnegative. -/
@[positivity Axle.normSq _]
meta def evalNormSq : PositivityExt where eval {u α} _ pα? e :=
  match pα? with | none => pure .none | some _ => do
  match u, α, e with
  | 0, ~q(ℝ), ~q(@Axle.normSq $n $x) =>
    assertInstancesCommute
    pure (.nonnegative q(Axle.normSq_nonneg $x))
  | _, _, _ => throwError "not ‖x‖₂²"

theorem grad_view {Γ : Ctx} (ρ : Env Γ) (s : Shape) (a : Expr Γ s) (b : Expr (.tensor s :: Γ) [])
    (X : View s) (φ : View s → ℝ) (ha : (a.eval ρ).view = X)
    (hb : ∀ u : Value s, (b.eval (u, ρ)).view = φ u.view)
    (hd : DiffAt (a.eval ρ, ρ) b) :
    ((gradE s a b).eval ρ).view = gradView φ X := by
  rw [gradE_eval ρ s a b hd]
  have : (fun w : Value s => Expr.eval (w, ρ) b ()) = fun w => φ w.view := funext hb
  rw [this, view_gradientOf, ha]

theorem jvp_view {Γ : Ctx} (ρ : Env Γ) (s t : Shape) (a dv : Expr Γ s) (b : Expr (.tensor s :: Γ) t)
    (X V : View s) (φ : View s → View t) (ha : (a.eval ρ).view = X) (hv : (dv.eval ρ).view = V)
    (hb : ∀ u : Value s, (b.eval (u, ρ)).view = φ u.view)
    (hd : DiffAt (a.eval ρ, ρ) b) :
    ((jvpE s t a dv b).eval ρ).view = jvpView φ X V := by
  rw [jvpE_eval ρ s t a dv b hd]
  have hf : (fun w : Value s => Value.ofView (φ w.view)) = fun w => b.eval (w, ρ) := by
    funext w
    rw [← hb w, Value.ofView_view]
  unfold jvpView
  rw [hf, ← ha, ← hv, Value.ofView_view, Value.ofView_view]

end Reify

end Axle
