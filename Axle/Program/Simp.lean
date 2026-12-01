import Axle.Program.Expr

/-! # Simplifying programs

`Expr.simp` removes what the backward pass leaves behind: adding `0`, multiplying by `1`, negating
twice, contracting with a tensor of ones over no dimension, and operations on constants, which it
folds. Each rewrite holds exactly in floating point too, so the simplified program computes the same
floats, and `Expr.simp_eval` proves it computes the same function. -/

namespace Axle

open StableHLO

/-- The constant `e` is, if it is one. -/
def Expr.const? {Γ : Ctx} {s : Shape} : Expr Γ s → Option ℚ
  | .op (.const _ q) .nil => some q
  | _ => none

theorem Expr.eval_of_const? {Γ : Ctx} {s : Shape} (ρ : Env Γ) : (e : Expr Γ s) → {q : ℚ} →
    e.const? = some q →
    e.eval ρ = fun _ => (q : ℝ)
  | .op (.const _ q) .nil, _, h => by
    simp only [Expr.const?, Option.some.injEq] at h
    subst h
    rfl
  | .var _, _, h => by simp [Expr.const?] at h
  | .op (.eye _) .nil, _, h => by simp [Expr.const?] at h
  | .op (.unary ..) _, _, h => by simp [Expr.const?] at h
  | .op (.binary ..) _, _, h => by simp [Expr.const?] at h
  | .op (.broadcast ..) _, _, h => by simp [Expr.const?] at h
  | .op (.contract ..) _, _, h => by simp [Expr.const?] at h
  | .op (.transpose ..) _, _, h => by simp [Expr.const?] at h
  | .op (.sum ..) _, _, h => by simp [Expr.const?] at h
  | .op (.reshape ..) _, _, h => by simp [Expr.const?] at h
  | .index .., _, h => by simp [Expr.const?] at h
  | .share .., _, h => by simp [Expr.const?] at h
  | .loop .., _, h => by simp [Expr.const?] at h

/-- An entrywise function of two simplified arguments, simplified. -/
def simpBinary {Γ : Ctx} {s : Shape} (f : BinaryFn) (a b : Expr Γ s) : Expr Γ s :=
  match a.const?, b.const? with
  | some p, some q =>
    if f = .add then .cst s (p + q) else if f = .multiply then .cst s (p * q)
    else if f = .subtract then .cst s (p - q) else .bin f a b
  | some p, none =>
    if f = .add ∧ p = 0 then b else if f = .multiply ∧ p = 1 then b else .bin f a b
  | none, some q =>
    if (f = .add ∨ f = .subtract) ∧ q = 0 then a
    else if (f = .multiply ∨ f = .divide) ∧ q = 1 then a else .bin f a b
  | none, none => .bin f a b

/-- An entrywise function of one simplified argument, simplified. -/
def simpUnary {Γ : Ctx} {s : Shape} (f : UnaryFn) (a : Expr Γ s) : Expr Γ s :=
  match f, a.const? with
  | .negate, some q => .cst s (-q)
  | _, _ => .un f a

/-- A contraction of simplified arguments, simplified: over no dimension with a tensor of ones, as
the cotangent `1` gives, it is the other argument. -/
def simpContract {Γ : Ctx} (q : Shape) : (m k n : Shape) → Expr Γ (q ++ (m ++ k)) →
    Expr Γ (q ++ (k ++ n)) → Expr Γ (q ++ (m ++ n))
  | [], [], n, a, b =>
    if a.const? = some 1 then b else .op (.contract q [] [] n) (.cons a (.cons b .nil))
  | m, [], [], a, b =>
    if b.const? = some 1 then a else .op (.contract q m [] []) (.cons a (.cons b .nil))
  | m, k, n, a, b => .op (.contract q m k n) (.cons a (.cons b .nil))

/-- An operation applied to simplified arguments, simplified. -/
def simpOp {Γ : Ctx} {ins : List Shape} {s : Shape} : FOp ins s → Exprs Γ ins → Expr Γ s
  | .unary f s, .cons a .nil => simpUnary f a
  | .binary f s, .cons a (.cons b .nil) => simpBinary f a b
  | .contract q m k n, .cons a (.cons b .nil) => simpContract q m k n a b
  | o, args => .op o args

mutual

/-- **A program simplified**, bottom up. -/
def Expr.simp : {Γ : Ctx} → {s : Shape} → Expr Γ s → Expr Γ s
  | _, _, .var x => .var x
  | _, _, .op o args => simpOp o (Exprs.simp args)
  | _, _, .index a i => .index a.simp i
  | _, _, .share v body => .share v.simp body.simp
  | _, _, .loop n init step => .loop n init.simp step.simp

/-- Several programs simplified. -/
def Exprs.simp : {Γ : Ctx} → {ss : List Shape} → Exprs Γ ss → Exprs Γ ss
  | _, _, .nil => .nil
  | _, _, .cons e es => .cons e.simp (Exprs.simp es)

end

theorem eval_simpBinary {Γ : Ctx} {s : Shape} (ρ : Env Γ) (f : BinaryFn) (a b : Expr Γ s) :
    (simpBinary f a b).eval ρ = fun i => f.eval (a.eval ρ i) (b.eval ρ i) := by
  unfold simpBinary
  split
  · next p q hp hq =>
    rw [Expr.eval_of_const? ρ a hp, Expr.eval_of_const? ρ b hq]
    split_ifs with h1 h2 h3
    · subst h1; funext; simp [Expr.cst, Expr.eval, FOp.meaning, BinaryFn.eval]
    · subst h2; funext; simp [Expr.cst, Expr.eval, FOp.meaning, BinaryFn.eval]
    · subst h3; funext; simp [Expr.cst, Expr.eval, FOp.meaning, BinaryFn.eval]
    · show (fun i => f.eval (a.eval ρ i) (b.eval ρ i)) = _
      rw [Expr.eval_of_const? ρ a hp, Expr.eval_of_const? ρ b hq]
  · next p hp hq =>
    split_ifs with h1 h2
    · obtain ⟨rfl, rfl⟩ := h1
      rw [Expr.eval_of_const? ρ a hp]
      simp [BinaryFn.eval]
    · obtain ⟨rfl, rfl⟩ := h2
      rw [Expr.eval_of_const? ρ a hp]
      simp [BinaryFn.eval]
    · rfl
  · next q hp hq =>
    split_ifs with h1 h2
    · obtain ⟨hf, rfl⟩ := h1
      rw [Expr.eval_of_const? ρ b hq]
      rcases hf with rfl | rfl <;> simp [BinaryFn.eval]
    · obtain ⟨hf, rfl⟩ := h2
      rw [Expr.eval_of_const? ρ b hq]
      rcases hf with rfl | rfl <;> simp [BinaryFn.eval]
    · rfl
  · rfl

theorem eval_simpUnary {Γ : Ctx} {s : Shape} (ρ : Env Γ) (f : UnaryFn) (a : Expr Γ s) :
    (simpUnary f a).eval ρ = fun i => f.eval (a.eval ρ i) := by
  unfold simpUnary
  split
  · next q hq =>
    rw [Expr.eval_of_const? ρ a hq]
    funext
    simp [Expr.cst, Expr.eval, FOp.meaning, UnaryFn.eval]
  · rfl

theorem eval_simpContract {Γ : Ctx} (ρ : Env Γ) (q : Shape) : (m k n : Shape) →
    (a : Expr Γ (q ++ (m ++ k))) → (b : Expr Γ (q ++ (k ++ n))) → (simpContract q m k n a b).eval ρ =
      (FOp.contract q m k n).meaning (a.eval ρ, b.eval ρ, ())
  | [], [], n, a, b => by
    show Expr.eval ρ (if a.const? = some 1 then b
      else .op (.contract q [] [] n) (.cons a (.cons b .nil))) = _
    split_ifs with h
    · rw [Expr.eval_of_const? ρ a h]
      funext i
      simp only [FOp.meaning, sumIdx_eq, Rat.cast_one, one_mul]
      show b.eval ρ i = ∑ _j : Unit, _
      simp only [Finset.univ_unique, Finset.sum_singleton]
      congr 1
      exact (Index.append_fst_snd _ i).symm
    · rfl
  | c :: m, [], [], a, b => by
    show Expr.eval ρ (if b.const? = some 1 then a
      else .op (.contract q (c :: m) [] []) (.cons a (.cons b .nil))) = _
    split_ifs with h
    · rw [Expr.eval_of_const? ρ b h]
      funext i
      simp only [FOp.meaning, sumIdx_eq, Rat.cast_one, mul_one]
      show a.eval ρ i = ∑ _j : Unit, _
      simp only [Finset.univ_unique, Finset.sum_singleton]
      congr 1
      have hr : ∀ r : Index ((c :: m) ++ []), Index.append [] (Index.fst [] r) (() : Index []) = r :=
        fun r => Index.append_fst_snd [] r
      erw [hr]
      exact (Index.append_fst_snd _ i).symm
    · rfl
  | _ :: _, [], _ :: _, _, _ => rfl
  | [], _ :: _, _, _, _ => rfl
  | _ :: _, _ :: _, _, _, _ => rfl

theorem eval_simpOp {Γ : Ctx} {ins : List Shape} {s : Shape} (ρ : Env Γ) (o : FOp ins s)
    (args : Exprs Γ ins) :
    (simpOp o args).eval ρ = o.meaning (Exprs.eval ρ args) := by
  cases o with
  | unary f s =>
    match args with
    | .cons a .nil => exact eval_simpUnary ρ f a
  | binary f s =>
    match args with
    | .cons a (.cons b .nil) => exact eval_simpBinary ρ f a b
  | contract q m k n =>
    match args with
    | .cons a (.cons b .nil) => exact eval_simpContract ρ q m k n a b
  | _ => rfl

mutual

/-- **A simplified program computes the same function.** -/
theorem Expr.simp_eval : {Γ : Ctx} → (ρ : Env Γ) → {s : Shape} → (e : Expr Γ s) →
    e.simp.eval ρ = e.eval ρ
  | _, _, _, .var _ => rfl
  | _, ρ, _, .op o args => by
    show (simpOp o (Exprs.simp args)).eval ρ = o.meaning (Exprs.eval ρ args)
    rw [eval_simpOp, Exprs.simp_eval ρ args]
  | _, ρ, _, .index (n := m) a i => by
    show (fun j => if h : 0 < m then a.simp.eval ρ (clampIndex m h (i.get ρ), j) else 0) =
      fun j => if h : 0 < m then a.eval ρ (clampIndex m h (i.get ρ), j) else 0
    rw [Expr.simp_eval ρ a]
  | _, ρ, _, .share v body => by
    show body.simp.eval (v.simp.eval ρ, ρ) = body.eval (v.eval ρ, ρ)
    rw [Expr.simp_eval ρ v, Expr.simp_eval _ body]
  | _, ρ, s, .loop n init step => by
    show foldLoop n (fun M k => step.simp.eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor s :: _)))
        (init.simp.eval ρ) =
      foldLoop n (fun M k => step.eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor s :: _)))
        (init.eval ρ)
    rw [Expr.simp_eval ρ init]
    congr 1
    funext M k
    exact Expr.simp_eval _ step

/-- Several simplified programs compute the same values. -/
theorem Exprs.simp_eval : {Γ : Ctx} → (ρ : Env Γ) → {ss : List Shape} → (es : Exprs Γ ss) →
    Exprs.eval ρ (Exprs.simp es) = Exprs.eval ρ es
  | _, _, _, .nil => rfl
  | _, ρ, _, .cons e es => by
    show (e.simp.eval ρ, Exprs.eval ρ (Exprs.simp es)) = (e.eval ρ, Exprs.eval ρ es)
    rw [Expr.simp_eval ρ e, Exprs.simp_eval ρ es]

end

end Axle
