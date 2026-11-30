import Axle.Program.Expr

/-! # Simplifying programs

`Expr.simp` removes what the backward pass leaves behind: adding `0`, multiplying by `1`, negating
twice, contracting with a tensor of ones over no dimension, and operations on constants, which it
folds. Each rewrite holds exactly in floating point too, so the simplified program computes the same
floats, and `Expr.simp_eval` proves it computes the same function. -/

namespace Axle

open StableHLO

/-- The constant `e` is, if it is one. -/
def Expr.const? {s : Shape} : Expr s → Option ℚ
  | .op (.const _ q) .nil => some q
  | _ => none

theorem Expr.eval_of_const? {s : Shape} (ρ : NEnv) : (e : Expr s) → {q : ℚ} → e.const? = some q →
    e.eval ρ = fun _ => (q : ℝ)
  | .op (.const _ q) .nil, _, h => by
    simp only [Expr.const?, Option.some.injEq] at h
    subst h
    rfl
  | .arg _, _, h => by simp [Expr.const?] at h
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
def simpBinary {s : Shape} (f : BinaryFn) (a b : Expr s) : Expr s :=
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
def simpUnary {s : Shape} (f : UnaryFn) (a : Expr s) : Expr s :=
  match f, a.const? with
  | .negate, some q => .cst s (-q)
  | _, _ => .un f a

/-- A contraction of simplified arguments, simplified: over no dimension with a tensor of ones, as
the cotangent `1` gives, it is the other argument. -/
def simpContract (q : Shape) : (m k n : Shape) → Expr (q ++ (m ++ k)) → Expr (q ++ (k ++ n)) →
    Expr (q ++ (m ++ n))
  | [], [], n, a, b =>
    if a.const? = some 1 then b else .op (.contract q [] [] n) (.cons a (.cons b .nil))
  | m, [], [], a, b =>
    if b.const? = some 1 then a else .op (.contract q m [] []) (.cons a (.cons b .nil))
  | m, k, n, a, b => .op (.contract q m k n) (.cons a (.cons b .nil))

/-- An operation applied to simplified arguments, simplified. -/
def simpOp {ins : List Shape} {s : Shape} : FOp ins s → Exprs ins → Expr s
  | .unary f s, .cons a .nil => simpUnary f a
  | .binary f s, .cons a (.cons b .nil) => simpBinary f a b
  | .contract q m k n, .cons a (.cons b .nil) => simpContract q m k n a b
  | o, args => .op o args

mutual

/-- **A program simplified**, bottom up. -/
def Expr.simp : {s : Shape} → Expr s → Expr s
  | _, .arg x => .arg x
  | _, .op o args => simpOp o (Exprs.simp args)
  | _, .index a i => .index a.simp i
  | _, .share b v body => .share b v.simp body.simp
  | _, .loop n x init step => .loop n x init.simp step.simp

/-- Several programs simplified. -/
def Exprs.simp : {ss : List Shape} → Exprs ss → Exprs ss
  | _, .nil => .nil
  | _, .cons e es => .cons e.simp (Exprs.simp es)

end

theorem eval_simpBinary {s : Shape} (ρ : NEnv) (f : BinaryFn) (a b : Expr s) :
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

theorem eval_simpUnary {s : Shape} (ρ : NEnv) (f : UnaryFn) (a : Expr s) :
    (simpUnary f a).eval ρ = fun i => f.eval (a.eval ρ i) := by
  unfold simpUnary
  split
  · next q hq =>
    rw [Expr.eval_of_const? ρ a hq]
    funext
    simp [Expr.cst, Expr.eval, FOp.meaning, UnaryFn.eval]
  · rfl

theorem eval_simpContract (ρ : NEnv) (q : Shape) : (m k n : Shape) → (a : Expr (q ++ (m ++ k))) →
    (b : Expr (q ++ (k ++ n))) → (simpContract q m k n a b).eval ρ =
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

theorem eval_simpOp {ins : List Shape} {s : Shape} (ρ : NEnv) (o : FOp ins s) (args : Exprs ins) :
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
theorem Expr.simp_eval : (ρ : NEnv) → {s : Shape} → (e : Expr s) → e.simp.eval ρ = e.eval ρ
  | _, _, .arg _ => rfl
  | ρ, _, .op o args => by
    show (simpOp o (Exprs.simp args)).eval ρ = o.meaning (Exprs.eval ρ args)
    rw [eval_simpOp, Exprs.simp_eval ρ args]
  | ρ, _, .index (n := m) a i => by
    show (fun j => if h : 0 < m then a.simp.eval ρ (clampIndex m h (ρ.ctr i), j) else 0) =
      fun j => if h : 0 < m then a.eval ρ (clampIndex m h (ρ.ctr i), j) else 0
    rw [Expr.simp_eval ρ a]
  | ρ, _, .share (t := t) b v body => by
    show body.simp.eval (ρ.set t b (v.simp.eval ρ)) = body.eval (ρ.set t b (v.eval ρ))
    rw [Expr.simp_eval ρ v, Expr.simp_eval _ body]
  | ρ, s, .loop n x init step => by
    show foldLoop n (fun M k => step.simp.eval ((ρ.setCtr x k).set s x M)) (init.simp.eval ρ) =
      foldLoop n (fun M k => step.eval ((ρ.setCtr x k).set s x M)) (init.eval ρ)
    rw [Expr.simp_eval ρ init]
    congr 1
    funext M k
    exact Expr.simp_eval _ step

/-- Several simplified programs compute the same values. -/
theorem Exprs.simp_eval : (ρ : NEnv) → {ss : List Shape} → (es : Exprs ss) →
    Exprs.eval ρ (Exprs.simp es) = Exprs.eval ρ es
  | _, _, .nil => rfl
  | ρ, _, .cons e es => by
    show (e.simp.eval ρ, Exprs.eval ρ (Exprs.simp es)) = (e.eval ρ, Exprs.eval ρ es)
    rw [Expr.simp_eval ρ e, Exprs.simp_eval ρ es]

end

end Axle
