import Axle.Reify.Rules
import Axle.Reify.Notation
import Axle.Program.GradCorrect
import Axle.Program.Simp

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
theorem unary_differentiableAt (ρ : NEnv) (f : UnaryFn) {s : Shape} (a : Expr s) (X : View s)
    (h : (a.eval ρ).view = X) (hX : View.AllNe X) :
    ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i) :=
  fun i => f.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hX) i

/-- `a / b` is differentiable at every entry where the user's term `Y` for `b` is nonzero. -/
theorem divide_differentiableAt (ρ : NEnv) {s : Shape} (a b : Expr s) (Y : View s)
    (h : (b.eval ρ).view = Y) (hY : View.AllNe Y) :
    ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => BinaryFn.divide.eval p.1 p.2) (a.eval ρ i, b.eval ρ i) :=
  fun i => BinaryFn.divide.differentiableAt_iff.2 fun _ => View.allNe_value _ (h ▸ hY) i

section DiffAt

variable (ρ : NEnv)

theorem diffAt_arg {s : Shape} (n : Ident) : DiffAt ρ (Expr.arg (s := s) n) := trivial

theorem diffAt_nullary {t : Shape} (o : FOp [] t) : DiffAt ρ (.op o .nil) := by
  cases o <;> trivial

theorem diffAt_unary (f : UnaryFn) (s : Shape) (a : Expr s) (ha : DiffAt ρ a)
    (hd : ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i)) :
    DiffAt ρ (.op (.unary f s) (.cons a .nil)) := ⟨ha, hd⟩

theorem diffAt_unary_total (f : UnaryFn) (s : Shape) (a : Expr s) (ha : DiffAt ρ a)
    (hf : (f == .negate || f == .exponential) = true) :
    DiffAt ρ (.op (.unary f s) (.cons a .nil)) :=
  ⟨ha, fun _ => f.differentiableAt_iff.2 fun h => by
    rcases h with rfl | rfl | rfl <;> simp at hf⟩

theorem diffAt_binary (f : BinaryFn) (s : Shape) (a b : Expr s) (ha : DiffAt ρ a) (hb : DiffAt ρ b)
    (hd : ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a.eval ρ i, b.eval ρ i)) :
    DiffAt ρ (.op (.binary f s) (.cons a (.cons b .nil))) := ⟨ha, hb, hd⟩

theorem diffAt_binary_total (f : BinaryFn) (s : Shape) (a b : Expr s) (ha : DiffAt ρ a)
    (hb : DiffAt ρ b) (hf : (f != .divide) = true) :
    DiffAt ρ (.op (.binary f s) (.cons a (.cons b .nil))) :=
  ⟨ha, hb, fun _ => f.differentiableAt_iff.2 fun h => by simp [h] at hf⟩

theorem diffAt_broadcast (p t : Shape) (a : Expr t) (ha : DiffAt ρ a) :
    DiffAt ρ (.op (.broadcast p t) (.cons a .nil)) := ha

theorem diffAt_contract (q m k n : Shape) (a : Expr (q ++ (m ++ k))) (b : Expr (q ++ (k ++ n)))
    (ha : DiffAt ρ a) (hb : DiffAt ρ b) :
    DiffAt ρ (.op (.contract q m k n) (.cons a (.cons b .nil))) := ⟨ha, hb⟩

theorem diffAt_transpose (q s t : Shape) (a : Expr (q ++ (s ++ t))) (ha : DiffAt ρ a) :
    DiffAt ρ (.op (.transpose q s t) (.cons a .nil)) := ha

theorem diffAt_sum (s t : Shape) (a : Expr (s ++ t)) (ha : DiffAt ρ a) :
    DiffAt ρ (.op (.sum s t) (.cons a .nil)) := ha

theorem diffAt_reshape (s t : Shape) (h : s.size = t.size) (a : Expr s) (ha : DiffAt ρ a) :
    DiffAt ρ (.op (.reshape s t h) (.cons a .nil)) := ha

theorem diffAt_share {s t : Shape} (b : Ident) (v : Expr t) (body : Expr s) (hv : DiffAt ρ v)
    (hb : DiffAt (ρ.set t b (v.eval ρ)) body) : DiffAt ρ (.share b v body) := ⟨hv, hb⟩

end DiffAt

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

/-- What `@[jit]` checks of the program `b` before it compiles `∇` of it with respect to `k`: `b`
is made of operations and shared values (`Supported`), binds each shared value once and reads it
only inside the `share` that binds it, and does not bind `k`. That its operations are
differentiable is proven separately. -/
def gradCheck (s : Shape) (k : Ident) (b : Expr []) : Bool :=
  Supported b && WellBound b && !(b.binders.contains (s, k))

/-- `∇ f a` compiled: `a` named `k`, and the backward pass of `f`'s expression `b`, in which
`k` names `f`'s argument, simplified (`Expr.simp`). -/
def gradE (s : Shape) (k : Ident) (a : Expr s) (b : Expr []) : Expr s :=
  Expr.share k a (back k s b (Expr.cst [] 1)).simp

theorem grad_view (ρ : NEnv) (s : Shape) (k : Ident) (a : Expr s) (b : Expr []) (X : View s)
    (φ : View s → ℝ) (ha : (a.eval ρ).view = X)
    (hb : ∀ u : Value s, (b.eval (ρ.set s k u)).view = φ u.view)
    (hg : gradCheck s k b = true) (hd : DiffAt (ρ.set s k (a.eval ρ)) b) :
    ((gradE s k a b).eval ρ).view = gradView φ X := by
  simp only [gradCheck, Bool.and_eq_true, Bool.not_eq_true'] at hg
  have hk : (s, k) ∉ b.binders := fun h => by
    have := List.contains_iff_mem.2 h
    rw [hg.2] at this
    exact Bool.false_ne_true this
  show (Expr.eval (ρ.set s k (a.eval ρ)) (back k s b (Expr.cst [] 1)).simp).view = _
  rw [Expr.simp_eval, back_gradient b hg.1.1 hg.1.2 hk hd]
  have : (fun w : Value s => Expr.eval (ρ.set s k w) b ()) = fun w => φ w.view :=
    funext hb
  rw [this, view_gradientOf, ha]

end Reify

end Axle
