import Axle.Program.Expr

/-! # Simplifying programs

`Expr.simp` removes what the backward pass leaves behind: adding `0`, multiplying by `1`, negating
twice, contracting with a tensor of ones over no dimension, and operations on constants, which it
folds. A shared value that is a variable or a constant is put in place of the variable that holds
it (`Subst`), so that what is done with it is simplified too, and a body that only reads its shared
value is that value. Each rewrite holds exactly in floating point too, so the simplified program
computes the same floats, and `Expr.simp_eval` proves it computes the same function. -/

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

/-- An operation that moves entries of one simplified argument, simplified: of a constant, it is
the constant. -/
def simpMove {Γ : Ctx} {s t : Shape} (o : FOp [s] t) (a : Expr Γ s) : Expr Γ t :=
  match a.const? with
  | some q => .cst t q
  | none => .op o (.cons a .nil)

/-- An operation applied to simplified arguments, simplified. -/
def simpOp {Γ : Ctx} {ins : List Shape} {s : Shape} : FOp ins s → Exprs Γ ins → Expr Γ s
  | .unary f s, .cons a .nil => simpUnary f a
  | .binary f s, .cons a (.cons b .nil) => simpBinary f a b
  | .contract q m k n, .cons a (.cons b .nil) => simpContract q m k n a b
  | .broadcast p t, .cons a .nil => simpMove (.broadcast p t) a
  | .transpose q s t, .cons a .nil => simpMove (.transpose q s t) a
  | .reshape s t h, .cons a .nil => simpMove (.reshape s t h) a
  | o, args => .op o args

/-- `v` shared as the innermost variable of `body`, simplified: a body that only reads it is `v`. -/
def shareSimp {Γ : Ctx} {s t : Shape} (v : Expr Γ t) : Expr (.tensor t :: Γ) s → Expr Γ s
  | .var .here => v
  | body => .share v body

theorem eval_shareSimp {Γ : Ctx} {s t : Shape} (ρ : Env Γ) (v : Expr Γ t)
    (body : Expr (.tensor t :: Γ) s) : (shareSimp v body).eval ρ = body.eval (v.eval ρ, ρ) := by
  unfold shareSimp
  split <;> rfl

/-! ## Substitutions -/

/-- What a substitution puts in place of a variable of kind `k`: an expression for a tensor, a
variable for a counter. -/
@[reducible] def Kind.Sub (Δ : Ctx) : Kind → Type
  | .tensor s => Expr Δ s
  | .counter => Idx Δ .counter

/-- The value of what a substitution puts in place of a variable. -/
noncomputable def Kind.Sub.eval {Δ : Ctx} : {k : Kind} → k.Sub Δ → Env Δ → k.Val
  | .tensor _, e, ρ => Expr.eval ρ e
  | .counter, i, ρ => Idx.get i ρ

/-- A substitution: each variable of `Γ`, as an expression with the variables `Δ`. -/
abbrev Subst (Γ Δ : Ctx) : Type := ∀ {k : Kind}, Idx Γ k → k.Sub Δ

/-- What a substitution puts in place of a variable, with one more variable in scope. -/
def Kind.Sub.weaken {Δ : Ctx} {k' : Kind} : {k : Kind} → k.Sub Δ → k.Sub (k' :: Δ)
  | .tensor _, e => Expr.weaken e
  | .counter, i => Idx.there i

/-- The innermost variable, as what a substitution puts in place of one. -/
def Kind.Sub.inner {Δ : Ctx} : (k : Kind) → k.Sub (k :: Δ)
  | .tensor _ => Expr.var Idx.here
  | .counter => Idx.here

/-- Each variable as itself. -/
def Subst.id {Γ : Ctx} : Subst Γ Γ
  | .tensor _, x => .var x
  | .counter, x => x

/-- A substitution under one more variable, which it keeps. -/
def Subst.lift {Γ Δ : Ctx} {k : Kind} (σ : Subst Γ Δ) : Subst (k :: Γ) (k :: Δ)
  | _, .here => Kind.Sub.inner _
  | _, .there x => (σ x).weaken

/-- `σ`, with `w` in place of one more variable, the innermost. -/
def Subst.cons {Γ Δ : Ctx} {t : Shape} (w : Expr Δ t) (σ : Subst Γ Δ) : Subst (.tensor t :: Γ) Δ
  | _, .here => w
  | _, .there x => σ x

/-- `σ` puts in place of each variable something with the same value. -/
def Subst.Agrees {Γ Δ : Ctx} (σ : Subst Γ Δ) (ρ : Env Γ) (ρ' : Env Δ) : Prop :=
  ∀ {k : Kind} (x : Idx Γ k), (σ x).eval ρ' = x.get ρ

theorem Subst.Agrees.id {Γ : Ctx} (ρ : Env Γ) : Subst.Agrees Subst.id ρ ρ := fun {k} _ => by
  cases k <;> rfl

theorem Kind.Sub.eval_weaken {Δ : Ctx} {k' : Kind} (v : k'.Val) (ρ : Env Δ) :
    {k : Kind} → (w : k.Sub Δ) → (w.weaken (k' := k')).eval ((v, ρ) : Env (k' :: Δ)) = w.eval ρ
  | .tensor _, e => Expr.eval_weaken e ρ v
  | .counter, _ => rfl

theorem Subst.Agrees.lift {Γ Δ : Ctx} {k : Kind} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Subst.Agrees σ ρ ρ') (v : k.Val) :
    Subst.Agrees (Subst.lift (k := k) σ) ((v, ρ) : Env (k :: Γ)) (v, ρ') := fun x => by
  cases x with
  | here => cases k <;> rfl
  | there x => exact (Kind.Sub.eval_weaken v ρ' (σ x)).trans (h x)

theorem Subst.Agrees.cons {Γ Δ : Ctx} {t : Shape} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Subst.Agrees σ ρ ρ') (w : Expr Δ t) :
    Subst.Agrees (Subst.cons w σ) ((w.eval ρ', ρ) : Env (.tensor t :: Γ)) ρ' := fun x => by
  cases x with
  | here => rfl
  | there x => exact h x

/-- A variable or a constant: a shared value worth putting in place of its variable. -/
def Expr.atom? {Γ : Ctx} {s : Shape} : Expr Γ s → Bool
  | .var _ => true
  | .op (.const ..) .nil => true
  | _ => false

mutual

/-- A program with the substitution `σ`, simplified, bottom up. -/
def Expr.simpWith {Γ Δ : Ctx} (σ : Subst Γ Δ) : {s : Shape} → Expr Γ s → Expr Δ s
  | _, .var x => σ x
  | _, .op o args => simpOp o (Exprs.simpWith σ args)
  | _, .index a i => .index (a.simpWith σ) (σ i)
  | _, .share v body =>
    if (v.simpWith σ).atom? then body.simpWith (Subst.cons (v.simpWith σ) σ)
    else shareSimp (v.simpWith σ) (body.simpWith (Subst.lift σ))
  | _, .loop n init step => .loop n (init.simpWith σ) (step.simpWith (Subst.lift (Subst.lift σ)))

/-- Several programs with the substitution `σ`, simplified. -/
def Exprs.simpWith {Γ Δ : Ctx} (σ : Subst Γ Δ) : {ss : List Shape} → Exprs Γ ss → Exprs Δ ss
  | _, .nil => .nil
  | _, .cons e es => .cons (e.simpWith σ) (Exprs.simpWith σ es)

end

/-- **A program simplified**, bottom up. -/
def Expr.simp {Γ : Ctx} {s : Shape} (e : Expr Γ s) : Expr Γ s := e.simpWith Subst.id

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

theorem eval_simpMove {Γ : Ctx} {s t : Shape} (ρ : Env Γ) (o : FOp [s] t) (a : Expr Γ s)
    (ho : ∀ q : ℚ, o.meaning ((fun _ => (q : ℝ)), ()) = fun _ => (q : ℝ)) :
    (simpMove o a).eval ρ = o.meaning (a.eval ρ, ()) := by
  unfold simpMove
  split
  · next q hq =>
    rw [Expr.eval_of_const? ρ a hq, ho]
    rfl
  · rfl

theorem eval_simpOp {Γ : Ctx} {ins : List Shape} {s : Shape} (ρ : Env Γ) (o : FOp ins s)
    (args : Exprs Γ ins) :
    (simpOp o args).eval ρ = o.meaning (Exprs.eval ρ args) := by
  cases o with
  | broadcast p t =>
    match args with
    | .cons a .nil => exact eval_simpMove ρ _ a fun _ => rfl
  | transpose q s t =>
    match args with
    | .cons a .nil => exact eval_simpMove ρ _ a fun _ => rfl
  | reshape s t h =>
    match args with
    | .cons a .nil => exact eval_simpMove ρ _ a fun _ => rfl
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

/-- A program with a substitution that agrees, simplified, computes the same function. -/
theorem Expr.simpWith_eval {Γ Δ : Ctx} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Subst.Agrees σ ρ ρ') : {s : Shape} → (e : Expr Γ s) → (e.simpWith σ).eval ρ' = e.eval ρ
  | _, .var x => h x
  | _, .op o args => by
    show (simpOp o (Exprs.simpWith σ args)).eval ρ' = o.meaning (Exprs.eval ρ args)
    rw [eval_simpOp, Exprs.simpWith_eval h args]
  | _, .index (n := m) a i => by
    show (fun j => if hm : 0 < m then (a.simpWith σ).eval ρ' (clampIndex m hm ((σ i).get ρ'), j)
        else 0) = fun j => if hm : 0 < m then a.eval ρ (clampIndex m hm (i.get ρ), j) else 0
    rw [Expr.simpWith_eval h a, show (σ i).get ρ' = i.get ρ from h i]
  | _, .share v body => by
    show Expr.eval ρ' (if (v.simpWith σ).atom? then body.simpWith (Subst.cons (v.simpWith σ) σ)
      else shareSimp (v.simpWith σ) (body.simpWith (Subst.lift σ))) = body.eval (v.eval ρ, ρ)
    split
    · rw [Expr.simpWith_eval (h.cons (v.simpWith σ)) body, Expr.simpWith_eval h v]
    · rw [eval_shareSimp, Expr.simpWith_eval (h.lift _) body, Expr.simpWith_eval h v]
  | _, .loop n init step => by
    show foldLoop n (fun M k => (step.simpWith (Subst.lift (Subst.lift σ))).eval
        (((k : ℕ), M, ρ') : Env (.counter :: .tensor _ :: Δ))) ((init.simpWith σ).eval ρ') =
      foldLoop n (fun M k => step.eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor _ :: Γ)))
        (init.eval ρ)
    rw [Expr.simpWith_eval h init]
    congr 1
    funext M j
    exact Expr.simpWith_eval (Subst.Agrees.lift (k := .counter) (h.lift M) (j : ℕ)) step

/-- Several programs with a substitution that agrees, simplified, compute the same values. -/
theorem Exprs.simpWith_eval {Γ Δ : Ctx} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Subst.Agrees σ ρ ρ') : {ss : List Shape} → (es : Exprs Γ ss) →
    Exprs.eval ρ' (Exprs.simpWith σ es) = Exprs.eval ρ es
  | _, .nil => rfl
  | _, .cons e es => by
    show ((e.simpWith σ).eval ρ', Exprs.eval ρ' (Exprs.simpWith σ es)) = (e.eval ρ, Exprs.eval ρ es)
    rw [Expr.simpWith_eval h e, Exprs.simpWith_eval h es]

end

/-- **A simplified program computes the same function.** -/
theorem Expr.simp_eval {Γ : Ctx} (ρ : Env Γ) {s : Shape} (e : Expr Γ s) :
    e.simp.eval ρ = e.eval ρ :=
  Expr.simpWith_eval (Subst.Agrees.id ρ) e

end Axle
