import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Program.GradCorrect
import Axle.Program.Simp

/-! # Gradients of reified functions

The reifier compiles `∇ f x` to the backward pass of `f`'s expression (`back`), which computes
Mathlib's gradient wherever every operation is differentiable at its inputs (`back_gradient`).
That condition depends on the values, so the reifier checks a sufficient one it can decide: the
program is made of operations (`Supported`), with no absolute value, square root or sign, and
divides only by nonzero constants (`Gradable`). -/

namespace Axle

open StableHLO

mutual

/-- A nonzero constant, possibly repeated. -/
def nonzeroConst : {s : Shape} → Expr s → Bool
  | _, .op o args => nonzeroConstOp o args
  | _, .arg _ => false
  | _, .index .. => false
  | _, .share .. => false
  | _, .loop .. => false

/-- An operation that makes a nonzero constant, possibly repeated. -/
def nonzeroConstOp : {ins : List Shape} → {s : Shape} → FOp ins s → Exprs ins → Bool
  | _, _, .const _ q, .nil => q != 0
  | _, _, .broadcast .., .cons a .nil => nonzeroConst a
  | _, _, .eye _, .nil => false
  | _, _, .unary .., .cons _ .nil => false
  | _, _, .binary .., .cons _ (.cons _ .nil) => false
  | _, _, .contract .., .cons _ (.cons _ .nil) => false
  | _, _, .transpose .., .cons _ .nil => false
  | _, _, .sum .., .cons _ .nil => false
  | _, _, .reshape .., .cons _ .nil => false

end

mutual

theorem nonzeroConst_eval (ρ : NEnv) : {s : Shape} → (b : Expr s) → nonzeroConst b = true →
    ∀ i, b.eval ρ i ≠ 0
  | _, .op o args, h => nonzeroConstOp_eval ρ o args h
  | _, .arg _, h => by simp [nonzeroConst] at h
  | _, .index .., h => by simp [nonzeroConst] at h
  | _, .share .., h => by simp [nonzeroConst] at h
  | _, .loop .., h => by simp [nonzeroConst] at h

theorem nonzeroConstOp_eval (ρ : NEnv) : {ins : List Shape} → {s : Shape} → (o : FOp ins s) →
    (args : Exprs ins) → nonzeroConstOp o args = true → ∀ i, (Expr.op o args).eval ρ i ≠ 0
  | _, _, .const _ q, .nil, h, _ => by
    change (q != 0) = true at h
    simpa [Expr.eval, Exprs.eval, FOp.meaning] using h
  | _, _, .broadcast _ t, .cons a .nil, h, i =>
    nonzeroConst_eval ρ a h (Index.snd t i)
  | _, _, .eye _, .nil, h, _ => Bool.noConfusion h
  | _, _, .unary .., .cons _ .nil, h, _ => Bool.noConfusion h
  | _, _, .binary .., .cons _ (.cons _ .nil), h, _ => Bool.noConfusion h
  | _, _, .contract .., .cons _ (.cons _ .nil), h, _ => Bool.noConfusion h
  | _, _, .transpose .., .cons _ .nil, h, _ => Bool.noConfusion h
  | _, _, .sum .., .cons _ .nil, h, _ => Bool.noConfusion h
  | _, _, .reshape .., .cons _ .nil, h, _ => Bool.noConfusion h

end

mutual

/-- A program whose gradient the reifier compiles, made of operations and shared values, with no
absolute value, square root or sign, and dividing only by nonzero constants. -/
def Gradable : {t : Shape} → Expr t → Bool
  | _, .arg _ => true
  | _, .op o args => GradableOp o args
  | _, .index .. => false
  | _, .share _ v body => Gradable v && Gradable body
  | _, .loop .. => false

/-- One operation of a `Gradable` program, applied to `args`. -/
def GradableOp : {ins : List Shape} → {t : Shape} → FOp ins t → Exprs ins → Bool
  | _, _, .const .., .nil => true
  | _, _, .eye _, .nil => true
  | _, _, .unary f _, .cons a .nil => (f == .negate || f == .exponential) && Gradable a
  | _, _, .binary f _, .cons a (.cons b .nil) =>
    Gradable a && Gradable b && (f != .divide || nonzeroConst b)
  | _, _, .broadcast .., .cons a .nil => Gradable a
  | _, _, .contract .., .cons a (.cons b .nil) => Gradable a && Gradable b
  | _, _, .transpose .., .cons a .nil => Gradable a
  | _, _, .sum .., .cons a .nil => Gradable a
  | _, _, .reshape .., .cons a .nil => Gradable a

end

mutual

theorem Gradable.supported_smooth : (ρ : NEnv) → {t : Shape} → (e : Expr t) → Gradable e = true →
    Supported e = true ∧ Smooth ρ e
  | _, _, .arg _, _ => ⟨rfl, trivial⟩
  | ρ, _, .op o args, h => by
    have := GradableOp.supported_smooth ρ o args h
    exact ⟨by simpa [Supported] using this.1, this.2⟩
  | _, _, .index .., h => by simp [Gradable] at h
  | ρ, _, .share (t := t) b v body, h => by
    simp only [Gradable, Bool.and_eq_true] at h
    have hv := Gradable.supported_smooth ρ v h.1
    have hb := Gradable.supported_smooth (ρ.set t b (v.eval ρ)) body h.2
    exact ⟨by simp [Supported, hv.1, hb.1], hv.2, hb.2⟩
  | _, _, .loop .., h => by simp [Gradable] at h

theorem GradableOp.supported_smooth : (ρ : NEnv) → {ins : List Shape} → {t : Shape} →
    (o : FOp ins t) → (args : Exprs ins) → GradableOp o args = true →
      SupportedArgs args = true ∧ SmoothOp ρ o args
  | ρ, _, _, .const .., .nil, _ => ⟨rfl, trivial⟩
  | ρ, _, _, .eye _, .nil, _ => ⟨rfl, trivial⟩
  | ρ, _, _, .unary f _, .cons a .nil, h => by
    change ((f == .negate || f == .exponential) && Gradable a) = true at h
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    have ha := Gradable.supported_smooth ρ a h.2
    refine ⟨by simp [SupportedArgs, ha.1], ha.2, fun hf => ?_⟩
    rcases h.1 with rfl | rfl <;> simp at hf
  | ρ, _, _, .binary f _, .cons a (.cons b .nil), h => by
    change (Gradable a && Gradable b && (f != .divide || nonzeroConst b)) = true at h
    simp only [Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq] at h
    have ha := Gradable.supported_smooth ρ a h.1.1
    have hb := Gradable.supported_smooth ρ b h.1.2
    refine ⟨by simp [SupportedArgs, ha.1, hb.1], ha.2, hb.2, fun hf => ?_⟩
    rcases h.2 with h' | h'
    · exact absurd hf h'
    · exact nonzeroConst_eval ρ b h'
  | ρ, _, _, .broadcast .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth ρ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, _, _, .contract .., .cons a (.cons b .nil), h => by
    change (Gradable a && Gradable b) = true at h
    simp only [Bool.and_eq_true] at h
    have ha := Gradable.supported_smooth ρ a h.1
    have hb := Gradable.supported_smooth ρ b h.2
    exact ⟨by simp [SupportedArgs, ha.1, hb.1], ha.2, hb.2⟩
  | ρ, _, _, .transpose .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth ρ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, _, _, .sum .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth ρ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, _, _, .reshape .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth ρ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩

end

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
  Gradable b && WellBound b && !(b.binders.contains (s, k))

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
  have hsm := Gradable.supported_smooth (ρ.set s k (a.eval ρ)) b hg.1.1
  show (Expr.eval (ρ.set s k (a.eval ρ)) (back k s b (Expr.cst [] 1)).simp).view = _
  rw [Expr.simp_eval, back_gradient b hsm.1 hg.1.2 hk hsm.2]
  have : (fun w : Value s => Expr.eval (ρ.set s k w) b ()) = fun w => φ w.view :=
    funext hb
  rw [this, view_gradientOf, ha]

end Reify

end Axle
