import Axle.Program.Expr

/-! # The variables an expression reads

`Expr.reads t b e`: whether `e` may read the variable `b` of shape `t`, outside the `share` and
`loop` that bind it again. `Expr.eval_set` proves that setting a variable an expression does not
read leaves its value unchanged. The backward pass through `share` relies on it: the cotangent it
is given is computed outside the `share`, so it does not read the variable the `share` binds. -/

namespace Axle

open StableHLO

mutual

/-- Whether `e` may read the variable `b` of shape `t`. -/
def Expr.reads (t : Shape) (b : Ident) : {s : Shape} → Expr s → Bool
  | s, .arg n => decide (s = t ∧ n = b)
  | _, .op _ args => Exprs.reads t b args
  | _, .index a _ => a.reads t b
  | _, .share (t := t') c v body => v.reads t b || (!decide (t' = t ∧ c = b) && body.reads t b)
  | s, .loop _ x init step => init.reads t b || (!decide (s = t ∧ x = b) && step.reads t b)

/-- Whether any of `es` may read the variable `b` of shape `t`. -/
def Exprs.reads (t : Shape) (b : Ident) : {ss : List Shape} → Exprs ss → Bool
  | _, .nil => false
  | _, .cons e es => e.reads t b || Exprs.reads t b es

end

theorem NEnv.ext' {ρ ρ' : NEnv} (hv : ∀ s n, ρ.val s n = ρ'.val s n) (hc : ρ.ctr = ρ'.ctr) :
    ρ = ρ' := by
  cases ρ; cases ρ'
  simp only [NEnv.mk.injEq]
  exact ⟨funext fun s => funext fun n => hv s n, hc⟩

theorem NEnv.set_val_same (ρ : NEnv) (t : Shape) (b : Ident) (u : Value t) :
    (ρ.set t b u).val t b = u := by
  simp [NEnv.set]

theorem NEnv.set_val_ne (ρ : NEnv) {t s : Shape} {b n : Ident} (u : Value t) (h : ¬(s = t ∧ n = b)) :
    (ρ.set t b u).val s n = ρ.val s n := by
  simp [NEnv.set, h]

theorem NEnv.set_set_same (ρ : NEnv) (t : Shape) (b : Ident) (u w : Value t) :
    (ρ.set t b u).set t b w = ρ.set t b w := by
  refine NEnv.ext' (fun s n => ?_) rfl
  by_cases h : s = t ∧ n = b
  · obtain ⟨rfl, rfl⟩ := h
    simp [NEnv.set_val_same]
  · simp [NEnv.set_val_ne _ _ h]

theorem NEnv.set_set_comm (ρ : NEnv) {t t' : Shape} {b c : Ident} (u : Value t) (w : Value t')
    (h : ¬(t' = t ∧ c = b)) : (ρ.set t b u).set t' c w = (ρ.set t' c w).set t b u := by
  refine NEnv.ext' (fun s n => ?_) rfl
  by_cases h1 : s = t' ∧ n = c
  · obtain ⟨rfl, rfl⟩ := h1
    have h2 : ¬(s = t ∧ n = b) := h
    rw [NEnv.set_val_same, NEnv.set_val_ne _ _ h2, NEnv.set_val_same]
  · by_cases h2 : s = t ∧ n = b
    · obtain ⟨rfl, rfl⟩ := h2
      rw [NEnv.set_val_ne _ _ h1, NEnv.set_val_same, NEnv.set_val_same]
    · rw [NEnv.set_val_ne _ _ h1, NEnv.set_val_ne _ _ h2, NEnv.set_val_ne _ _ h2,
        NEnv.set_val_ne _ _ h1]

theorem NEnv.setCtr_set (ρ : NEnv) (t : Shape) (b x : Ident) (u : Value t) (k : ℕ) :
    (ρ.set t b u).setCtr x k = (ρ.setCtr x k).set t b u := rfl

mutual

/-- **Setting a variable an expression does not read leaves its value unchanged.** -/
theorem Expr.eval_set (t : Shape) (b : Ident) (u : Value t) : (ρ : NEnv) → {s : Shape} →
    (e : Expr s) → e.reads t b = false → e.eval (ρ.set t b u) = e.eval ρ
  | ρ, s, .arg n, h => by
    simp only [Expr.reads, decide_eq_false_iff_not] at h
    exact NEnv.set_val_ne ρ u h
  | ρ, _, .op o args, h => by
    simp only [Expr.reads] at h
    show o.meaning (Exprs.eval _ args) = o.meaning (Exprs.eval ρ args)
    rw [Exprs.eval_set t b u ρ args h]
  | ρ, _, .index (n := m) a i, h => by
    simp only [Expr.reads] at h
    show (fun j => if hm : 0 < m then a.eval (ρ.set t b u) (clampIndex m hm (ρ.ctr i), j) else 0) =
      fun j => if hm : 0 < m then a.eval ρ (clampIndex m hm (ρ.ctr i), j) else 0
    rw [Expr.eval_set t b u ρ a h]
  | ρ, _, .share (t := t') c v body, h => by
    simp only [Expr.reads, Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false',
      decide_eq_true_eq] at h
    show body.eval ((ρ.set t b u).set t' c (v.eval (ρ.set t b u))) =
      body.eval (ρ.set t' c (v.eval ρ))
    rw [Expr.eval_set t b u ρ v h.1]
    by_cases hc : t' = t ∧ c = b
    · obtain ⟨rfl, rfl⟩ := hc
      rw [NEnv.set_set_same]
    · rw [NEnv.set_set_comm _ _ _ hc]
      have hb : body.reads t b = false := by
        rcases h.2 with h' | h'
        · exact absurd h' hc
        · exact h'
      exact Expr.eval_set t b u _ body hb
  | ρ, s, .loop n x init step, h => by
    simp only [Expr.reads, Bool.or_eq_false_iff, Bool.and_eq_false_iff, Bool.not_eq_false',
      decide_eq_true_eq] at h
    show foldLoop n (fun M k => step.eval (((ρ.set t b u).setCtr x k).set s x M))
        (init.eval (ρ.set t b u)) =
      foldLoop n (fun M k => step.eval ((ρ.setCtr x k).set s x M)) (init.eval ρ)
    rw [Expr.eval_set t b u ρ init h.1]
    congr 1
    funext M k
    rw [NEnv.setCtr_set]
    by_cases hx : s = t ∧ x = b
    · obtain ⟨rfl, rfl⟩ := hx
      rw [NEnv.set_set_same]
    · rw [NEnv.set_set_comm _ _ _ hx]
      have hs : step.reads t b = false := by
        rcases h.2 with h' | h'
        · exact absurd h' hx
        · exact h'
      exact Expr.eval_set t b u _ step hs

/-- Setting a variable none of `es` reads leaves their values unchanged. -/
theorem Exprs.eval_set (t : Shape) (b : Ident) (u : Value t) : (ρ : NEnv) → {ss : List Shape} →
    (es : Exprs ss) → Exprs.reads t b es = false → Exprs.eval (ρ.set t b u) es = Exprs.eval ρ es
  | _, _, .nil, _ => rfl
  | ρ, _, .cons e es, h => by
    simp only [Exprs.reads, Bool.or_eq_false_iff] at h
    show (e.eval _, Exprs.eval _ es) = (e.eval ρ, Exprs.eval ρ es)
    rw [Expr.eval_set t b u ρ e h.1, Exprs.eval_set t b u ρ es h.2]

end

mutual

/-- The variables `e` binds, with `share` or `loop`. -/
def Expr.binders : {s : Shape} → Expr s → List (Shape × Ident)
  | _, .arg _ => []
  | _, .op _ args => Exprs.binders args
  | _, .index a _ => a.binders
  | _, .share (t := t) b v body => (t, b) :: (v.binders ++ body.binders)
  | s, .loop _ x init step => (s, x) :: (init.binders ++ step.binders)

/-- The variables several expressions bind. -/
def Exprs.binders : {ss : List Shape} → Exprs ss → List (Shape × Ident)
  | _, .nil => []
  | _, .cons e es => e.binders ++ Exprs.binders es

end

end Axle
