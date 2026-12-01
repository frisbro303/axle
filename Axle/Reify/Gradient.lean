import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Program.GradCorrect
import Axle.Program.Sign
import Axle.Program.Simp

/-! # Gradients of reified functions

The reifier compiles `∇ f x` to the backward pass of `f`'s expression (`back`), which computes
Mathlib's gradient wherever every operation is differentiable at its inputs (`back_gradient`).
That condition depends on the values, so the reifier checks a sufficient one it can decide: the
program is made of operations (`Supported`), and takes the absolute value, square root or sign
only of values, and divides only by values, that are never zero, whatever the inputs. A sign
analysis (`sgnOf`), proven sound (`sgnOf_holds`), shows that, from constants, `exp`, squares,
`‖x‖₂²`, and the sums, products and quotients of positive and nonnegative values (`Gradable`). -/

namespace Axle

open StableHLO

/-- A vector value as a vector of Mathlib's, linearly. -/
noncomputable def viewCLE (n : ℕ) : Value [n] ≃L[ℝ] (Fin n → ℝ) :=
  LinearEquiv.toContinuousLinearEquiv
    (LinearEquiv.funCongrLeft ℝ ℝ (Equiv.prodPUnit (Fin n)).symm)

theorem viewCLE_apply (n : ℕ) (v : Value [n]) : viewCLE n v = v.view := rfl

/-- The gradient on values, read as Mathlib's types, is `gradView`, which `∇` is. -/
theorem view_gradientOf {s : Shape} (φ : View s → ℝ) (v : Value s) :
    (gradientOf (fun w : Value s => φ w.view) v).view = gradView φ v.view := by
  simp only [gradView, Value.ofView_view]
  rfl

/-- On vectors, `∇ f x` at `j` is the derivative of `f` along the unit vector `j`, as Mathlib
writes it. -/
theorem nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) :
    ∇ f x = fun j => fderiv ℝ f x (Pi.single j 1) := by
  funext j
  show fderiv ℝ (f ∘ viewCLE n) (Value.ofView (s := [n]) x) (Pi.single (j, ()) 1) =
    fderiv ℝ f x (Pi.single j 1)
  rw [ContinuousLinearEquiv.comp_right_fderiv]
  have hx : viewCLE n (Value.ofView (s := [n]) x) = x := rfl
  rw [hx]
  show fderiv ℝ f x (viewCLE n (Pi.single (j, ()) 1)) = _
  congr 1
  funext k
  show (Pi.single (j, ()) (1 : ℝ) : Value [n]) (k, ()) = (Pi.single j (1 : ℝ) : Fin n → ℝ) k
  by_cases hk : k = j
  · subst hk
    rw [Pi.single_eq_same]
    exact Pi.single_eq_same (M := fun _ : Fin n × Unit => ℝ) (k, ()) 1
  · rw [Pi.single_eq_of_ne hk]
    exact Pi.single_eq_of_ne (show ((k, ()) : Fin n × Unit) ≠ (j, ()) from
      fun h => hk (congrArg Prod.fst h)) 1

namespace Reify

/-- What `@[jit]` checks before it compiles `∇` of the program `b` with respect to `k`: `b` is
`Gradable`, binds each shared value once and reads it only inside the `share` that binds it, and
does not bind `k`. -/
def gradCheck (s : Shape) (k : Ident) (b : Expr []) : Bool :=
  Gradable [] b && WellBound b && !(b.binders.contains (s, k))

/-- `∇ f a` compiled: `a` named `k`, and the backward pass of `f`'s expression `b`, in which
`k` names `f`'s argument, simplified (`Expr.simp`). -/
def gradE (s : Shape) (k : Ident) (a : Expr s) (b : Expr []) : Expr s :=
  Expr.share k a (back k s b (Expr.cst [] 1)).simp

theorem grad_view (ρ : NEnv) (s : Shape) (k : Ident) (a : Expr s) (b : Expr []) (X : View s)
    (φ : View s → ℝ) (ha : (a.eval ρ).view = X)
    (hb : ∀ u : Value s, (b.eval (ρ.set s k u)).view = φ u.view)
    (hg : gradCheck s k b = true) :
    ((gradE s k a b).eval ρ).view = gradView φ X := by
  simp only [gradCheck, Bool.and_eq_true, Bool.not_eq_true'] at hg
  have hk : (s, k) ∉ b.binders := fun h => by
    have := List.contains_iff_mem.2 h
    rw [hg.2] at this
    exact Bool.false_ne_true this
  have hsm := Gradable.supported_smooth [] (ρ.set s k (a.eval ρ)) (Signs.holds_nil _) b hg.1.1
  show (Expr.eval (ρ.set s k (a.eval ρ)) (back k s b (Expr.cst [] 1)).simp).view = _
  rw [Expr.simp_eval, back_gradient b hsm.1 hg.1.2 hk hsm.2]
  have : (fun w : Value s => Expr.eval (ρ.set s k w) b ()) = fun w => φ w.view :=
    funext hb
  rw [this, view_gradientOf, ha]

end Reify

end Axle
