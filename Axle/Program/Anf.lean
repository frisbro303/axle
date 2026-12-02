import Axle.Program.Second

/-! # Every intermediate value shared

`Expr.anf` shares the result of every operation, as one more variable, so that every operation
applies to variables and constants, and the shared values form one chain in front of the result.
The backward pass and the tangent use each argument of an operation again in its derivative, and in
this form each is a variable, so they read it rather than compute it again. Their programs then
grow in proportion to the function's, as a chain of `n` operations would otherwise be computed
`n` times over.

`Expr.anf_eval` proves the program computes the same function, and `Supported.anf` and
`DiffWith.anf` that it is still differentiated, under the same conditions. -/

namespace Axle

open StableHLO

/-- `f`, then `g`. -/
abbrev Rename.comp {Γ Δ Ξ : Ctx} (f : Rename Γ Δ) (g : Rename Δ Ξ) : Rename Γ Ξ := fun x => g (f x)

/-- The renaming of `k :: Γ` that sends the innermost variable to `y` and the others as `h` does. -/
def Rename.cons {Γ Δ : Ctx} {k : Kind} (y : Idx Δ k) (h : Rename Γ Δ) : Rename (k :: Γ) Δ
  | _, .here => y
  | _, .there z => h z

theorem Rename.Agrees.id {Γ : Ctx} (ρ : Env Γ) : Rename.Agrees (fun x => x) ρ ρ := fun _ => rfl

theorem Rename.Agrees.comp {Γ Δ Ξ : Ctx} {f : Rename Γ Δ} {g : Rename Δ Ξ} {ρ : Env Γ}
    {σ : Env Δ} {τ : Env Ξ} (hf : Rename.Agrees f ρ σ) (hg : Rename.Agrees g σ τ) :
    Rename.Agrees (Rename.comp f g) ρ τ := fun x => (hg (f x)).trans (hf x)

theorem Rename.Agrees.cons {Γ Δ : Ctx} {k : Kind} {y : Idx Δ k} {h : Rename Γ Δ} {ρ : Env Γ}
    {σ : Env Δ} {v : k.Val} (hy : y.get σ = v) (hh : Rename.Agrees h ρ σ) :
    Rename.Agrees (Rename.cons y h) ((v, ρ) : Env (k :: Γ)) σ := fun x => by
  cases x with
  | here => exact hy
  | there z => exact hh z

/-- What `anfK` passes on: the result, as a variable or a constant, in a scope with more shared
values in front (`Δ'`, into which the renaming goes). -/
abbrev AnfK (Δ : Ctx) (s r : Shape) : Type := ∀ {Δ' : Ctx}, Rename Δ Δ' → Expr Δ' s → Expr Δ' r

/-- What `anfArgs` passes on: the results, as variables or constants, in a longer scope. -/
abbrev AnfArgsK (Δ : Ctx) (ss : List Shape) (r : Shape) : Type :=
  ∀ {Δ' : Ctx}, Rename Δ Δ' → Exprs Δ' ss → Expr Δ' r

/-- `body` given a variable holding `a`: `a` itself if it is a variable, else `a` shared. -/
def bindAtom {Δ : Ctx} {t r : Shape} (a : Expr Δ t)
    (body : ∀ {Δ' : Ctx}, Rename Δ Δ' → Idx Δ' (.tensor t) → Expr Δ' r) : Expr Δ r :=
  match a with
  | .var y => body (fun x => x) y
  | a => .share a (body .there .here)

mutual

/-- **`e`, with the result of every operation shared**, renamed by `f`, and its result passed to `k`
as a variable or a constant. -/
def anfK {Γ Δ : Ctx} {r : Shape} (f : Rename Γ Δ) : {s : Shape} → Expr Γ s → AnfK Δ s r → Expr Δ r
  | _, .var x, k => k (fun z => z) (.var (f x))
  | _, .op o .nil, k => k (fun z => z) (.op o .nil)
  | _, .op o (.cons a as), k =>
    anfArgs f (.cons a as) fun g xs => .share (.op o xs) (k (fun z => .there (g z)) (.var .here))
  | _, .share v body, k =>
    anfK f v fun g a => bindAtom a fun g2 y =>
      anfK (Rename.cons y (Rename.comp f (Rename.comp g g2))) body fun g' b =>
        k (Rename.comp g (Rename.comp g2 g')) b
  | _, .index a i, k => k (fun z => z) ((Expr.index a i).rename f)
  | _, .loop n init step, k => k (fun z => z) ((Expr.loop n init step).rename f)

/-- Several expressions, each with the result of every operation shared, their results passed to
`k`. -/
def anfArgs {Γ Δ : Ctx} {r : Shape} (f : Rename Γ Δ) :
    {ss : List Shape} → Exprs Γ ss → AnfArgsK Δ ss r → Expr Δ r
  | _, .nil, k => k (fun z => z) .nil
  | _, .cons e es, k =>
    anfK f e fun g a => anfArgs (Rename.comp f g) es fun g' xs =>
      k (Rename.comp g g') (.cons (a.rename g') xs)

end

/-- **An expression with the result of every operation shared.** -/
def Expr.anf {Γ : Ctx} {s : Shape} (e : Expr Γ s) : Expr Γ s := anfK (fun z => z) e fun _ a => a

/-! ## The same function -/

theorem bindAtom_eval {Δ : Ctx} {t r : Shape} (a : Expr Δ t)
    (body : ∀ {Δ' : Ctx}, Rename Δ Δ' → Idx Δ' (.tensor t) → Expr Δ' r) (τ : Env Δ)
    (Ψ : Value t → Value r)
    (h : ∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ' : Env Δ') (y : Idx Δ' (.tensor t)),
      Rename.Agrees g τ τ' → (body g y).eval τ' = Ψ (y.get τ')) :
    (bindAtom a body).eval τ = Ψ (a.eval τ) := by
  cases a with
  | var y => exact h _ τ y (Rename.Agrees.id τ)
  | op => exact h _ _ .here (Rename.Agrees.there τ _)
  | index => exact h _ _ .here (Rename.Agrees.there τ _)
  | share => exact h _ _ .here (Rename.Agrees.there τ _)
  | loop => exact h _ _ .here (Rename.Agrees.there τ _)

mutual

theorem anfK_eval {Γ Δ : Ctx} {r : Shape} {f : Rename Γ Δ} {ρ : Env Γ} {σ : Env Δ}
    (hf : Rename.Agrees f ρ σ) : {s : Shape} → (e : Expr Γ s) → (k : AnfK Δ s r) →
    (Φ : Value s → Value r) →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ : Env Δ') (a : Expr Δ' s),
      Rename.Agrees g σ τ → (k g a).eval τ = Φ (a.eval τ)) →
    (anfK f e k).eval σ = Φ (e.eval ρ)
  | _, .var x, _, _, hk => (hk _ σ _ (Rename.Agrees.id σ)).trans (congrArg _ (hf x))
  | _, .op o .nil, _, _, hk => hk _ σ _ (Rename.Agrees.id σ)
  | _, .op o (.cons a as), k, Φ, hk =>
    anfArgs_eval hf (.cons a as) _ (fun vs => Φ (o.meaning vs)) fun g τ xs hg =>
      hk (fun z => .there (g z)) _ (.var .here) (hg.comp (Rename.Agrees.there τ _))
  | _, .share v body, k, Φ, hk => by
    simp only [anfK]
    refine anfK_eval hf v _ (fun u => Φ (body.eval ((u, ρ) : Env (.tensor _ :: Γ)))) ?_
    intro _ g τ a hg
    refine bindAtom_eval a _ τ (fun u => Φ (body.eval ((u, ρ) : Env (.tensor _ :: Γ)))) ?_
    intro _ g2 τ' y hg2
    refine anfK_eval (Rename.Agrees.cons rfl (hf.comp (hg.comp hg2))) body _ Φ ?_
    intro _ g' τ'' b hg'
    exact hk _ τ'' b (hg.comp (hg2.comp hg'))
  | _, .index a i, _, _, hk =>
    (hk _ σ _ (Rename.Agrees.id σ)).trans (congrArg _ (Expr.eval_rename hf (.index a i)))
  | _, .loop n init step, _, _, hk =>
    (hk _ σ _ (Rename.Agrees.id σ)).trans (congrArg _ (Expr.eval_rename hf (.loop n init step)))

theorem anfArgs_eval {Γ Δ : Ctx} {r : Shape} {f : Rename Γ Δ} {ρ : Env Γ} {σ : Env Δ}
    (hf : Rename.Agrees f ρ σ) : {ss : List Shape} → (es : Exprs Γ ss) → (k : AnfArgsK Δ ss r) →
    (Φ : Values ss → Value r) →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ : Env Δ') (xs : Exprs Δ' ss),
      Rename.Agrees g σ τ → (k g xs).eval τ = Φ (Exprs.eval τ xs)) →
    (anfArgs f es k).eval σ = Φ (Exprs.eval ρ es)
  | _, .nil, _, _, hk => hk _ σ _ (Rename.Agrees.id σ)
  | _, .cons e es, k, Φ, hk =>
    anfK_eval hf e _ (fun u => Φ (u, Exprs.eval ρ es)) fun g τ a hg =>
      anfArgs_eval (hf.comp hg) es _ (fun vs => Φ (a.eval τ, vs)) fun g' τ' xs hg' => by
        rw [hk _ τ' _ (hg.comp hg')]
        show Φ ((a.rename g').eval τ', Exprs.eval τ' xs) = _
        rw [Expr.eval_rename hg' a]

end

/-- **Sharing every intermediate value computes the same function.** -/
theorem Expr.anf_eval {Γ : Ctx} (ρ : Env Γ) {s : Shape} (e : Expr Γ s) : e.anf.eval ρ = e.eval ρ :=
  anfK_eval (Rename.Agrees.id ρ) e _ id fun _ _ _ _ => rfl

/-! ## Still differentiated -/

mutual

theorem Supported.rename {Γ Δ : Ctx} (f : Rename Γ Δ) : {s : Shape} → (e : Expr Γ s) →
    Supported e = true → Supported (e.rename f) = true
  | _, .var _, _ => rfl
  | _, .op _ args, h => SupportedArgs.rename f args h
  | _, .index .., h => h
  | _, .share v body, h => by
    simp only [Supported, Bool.and_eq_true] at h
    show (Supported (v.rename f) && Supported (body.rename (Rename.lift f))) = true
    rw [Supported.rename f v h.1, Supported.rename _ body h.2]
    rfl
  | _, .loop .., h => h

theorem SupportedArgs.rename {Γ Δ : Ctx} (f : Rename Γ Δ) : {ss : List Shape} → (es : Exprs Γ ss) →
    SupportedArgs es = true → SupportedArgs (es.rename f) = true
  | _, .nil, _ => rfl
  | _, .cons e es, h => by
    simp only [SupportedArgs, Bool.and_eq_true] at h
    show (Supported (e.rename f) && SupportedArgs (es.rename f)) = true
    rw [Supported.rename f e h.1, SupportedArgs.rename f es h.2]
    rfl

end

theorem Supported.bindAtom {Δ : Ctx} {t r : Shape} (a : Expr Δ t)
    (body : ∀ {Δ' : Ctx}, Rename Δ Δ' → Idx Δ' (.tensor t) → Expr Δ' r) (ha : Supported a = true)
    (h : ∀ {Δ' : Ctx} (g : Rename Δ Δ') (y : Idx Δ' (.tensor t)), Supported (body g y) = true) :
    Supported (bindAtom a body) = true := by
  have hs : (Supported a && Supported (body .there .here)) = true := by rw [ha, h]; rfl
  cases a with
  | var y => exact h _ y
  | op => exact hs
  | index => exact hs
  | share => exact hs
  | loop => exact hs

mutual

theorem Supported.anfK {Γ Δ : Ctx} {r : Shape} (f : Rename Γ Δ) : {s : Shape} → (e : Expr Γ s) →
    (k : AnfK Δ s r) → Supported e = true →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (a : Expr Δ' s), Supported a = true → Supported (k g a) = true) →
    Supported (anfK f e k) = true
  | _, .var _, _, _, hk => hk _ _ rfl
  | _, .op _ .nil, _, _, hk => hk _ _ rfl
  | _, .op o (.cons a as), _, h, hk => SupportedArgs.anfArgs f (.cons a as) _ h fun g xs hx => by
    simp only [Supported, Bool.and_eq_true]
    exact ⟨hx, hk _ _ rfl⟩
  | _, .share v body, _, h, hk => by
    simp only [Supported, Bool.and_eq_true] at h
    exact Supported.anfK f v _ h.1 fun g a ha => Supported.bindAtom a _ ha fun g2 y =>
      Supported.anfK _ body _ h.2 fun g' b hb => hk _ b hb
  | _, .index .., _, h, _ => by simp [Supported] at h
  | _, .loop .., _, h, _ => by simp [Supported] at h

theorem SupportedArgs.anfArgs {Γ Δ : Ctx} {r : Shape} (f : Rename Γ Δ) : {ss : List Shape} →
    (es : Exprs Γ ss) → (k : AnfArgsK Δ ss r) → SupportedArgs es = true →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (xs : Exprs Δ' ss), SupportedArgs xs = true →
      Supported (k g xs) = true) →
    Supported (Axle.anfArgs f es k) = true
  | _, .nil, _, _, hk => hk _ _ rfl
  | _, .cons e es, _, h, hk => by
    simp only [SupportedArgs, Bool.and_eq_true] at h
    exact Supported.anfK f e _ h.1 fun g a ha => SupportedArgs.anfArgs _ es _ h.2 fun g' xs hx =>
      hk _ _ (by simp only [SupportedArgs, Bool.and_eq_true]; exact ⟨Supported.rename g' a ha, hx⟩)

end

/-- **Sharing every intermediate value keeps a program supported.** -/
theorem Supported.anf {Γ : Ctx} {s : Shape} (e : Expr Γ s) (h : Supported e = true) :
    Supported e.anf = true :=
  Supported.anfK _ e _ h fun _ _ ha => ha

/-- Every expression of `es` has what `c` asks at its inputs. -/
def DiffWithArgs (c : Smoothness) {Γ : Ctx} (ρ : Env Γ) : {ss : List Shape} → Exprs Γ ss → Prop
  | _, .nil => True
  | _, .cons e es => DiffWith c ρ e ∧ DiffWithArgs c ρ es

theorem DiffWithOp.args {c : Smoothness} {Γ : Ctx} {ρ : Env Γ} : {ins : List Shape} → {t : Shape} →
    (o : FOp ins t) → (args : Exprs Γ ins) → DiffWithOp c ρ o args → DiffWithArgs c ρ args
  | _, _, .const .., .nil, _ => trivial
  | _, _, .eye _, .nil, _ => trivial
  | _, _, .unary .., .cons _ .nil, h => ⟨h.1, trivial⟩
  | _, _, .binary .., .cons _ (.cons _ .nil), h => ⟨h.1, h.2.1, trivial⟩
  | _, _, .broadcast .., .cons _ .nil, h => ⟨h, trivial⟩
  | _, _, .contract .., .cons _ (.cons _ .nil), h => ⟨h.1, h.2, trivial⟩
  | _, _, .transpose .., .cons _ .nil, h => ⟨h, trivial⟩
  | _, _, .sum .., .cons _ .nil, h => ⟨h, trivial⟩
  | _, _, .reshape .., .cons _ .nil, h => ⟨h, trivial⟩

/-- An operation applied to other arguments with the same values, each with what `c` asks, has
what `c` asks too. -/
theorem DiffWithOp.congr {c : Smoothness} {Γ Δ : Ctx} {ρ : Env Γ} {τ : Env Δ} :
    {ins : List Shape} → {t : Shape} → (o : FOp ins t) → (args : Exprs Γ ins) → (xs : Exprs Δ ins) →
    DiffWithOp c ρ o args → DiffWithArgs c τ xs → Exprs.eval τ xs = Exprs.eval ρ args →
    DiffWithOp c τ o xs
  | _, _, .const .., .nil, .nil, _, _, _ => trivial
  | _, _, .eye _, .nil, .nil, _, _, _ => trivial
  | _, _, .unary .., .cons a .nil, .cons x .nil, h, hx, he => by
    have ha : x.eval τ = a.eval ρ := congrArg Prod.fst he
    exact ⟨hx.1, fun i => by rw [ha]; exact h.2 i⟩
  | _, _, .binary .., .cons a (.cons b .nil), .cons x (.cons y .nil), h, hx, he => by
    have ha : x.eval τ = a.eval ρ := congrArg Prod.fst he
    have hb : y.eval τ = b.eval ρ := congrArg (fun p => p.2.1) he
    exact ⟨hx.1, hx.2.1, fun i => by rw [ha, hb]; exact h.2.2 i⟩
  | _, _, .broadcast .., .cons _ .nil, .cons _ .nil, _, hx, _ => hx.1
  | _, _, .contract .., .cons _ (.cons _ .nil), .cons _ (.cons _ .nil), _, hx, _ => ⟨hx.1, hx.2.1⟩
  | _, _, .transpose .., .cons _ .nil, .cons _ .nil, _, hx, _ => hx.1
  | _, _, .sum .., .cons _ .nil, .cons _ .nil, _, hx, _ => hx.1
  | _, _, .reshape .., .cons _ .nil, .cons _ .nil, _, hx, _ => hx.1

theorem DiffWith.bindAtom {c : Smoothness} {Δ : Ctx} {t r : Shape} (a : Expr Δ t)
    (body : ∀ {Δ' : Ctx}, Rename Δ Δ' → Idx Δ' (.tensor t) → Expr Δ' r) (τ : Env Δ)
    (ha : DiffWith c τ a)
    (h : ∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ' : Env Δ') (y : Idx Δ' (.tensor t)),
      Rename.Agrees g τ τ' → y.get τ' = a.eval τ → DiffWith c τ' (body g y)) :
    DiffWith c τ (bindAtom a body) := by
  cases a with
  | var y => exact h _ τ y (Rename.Agrees.id τ) rfl
  | op => exact ⟨ha, h _ _ .here (Rename.Agrees.there τ _) rfl⟩
  | index => exact ⟨ha, h _ _ .here (Rename.Agrees.there τ _) rfl⟩
  | share => exact ⟨ha, h _ _ .here (Rename.Agrees.there τ _) rfl⟩
  | loop => exact ⟨ha, h _ _ .here (Rename.Agrees.there τ _) rfl⟩

mutual

theorem DiffWith.anfK {c : Smoothness} {Γ Δ : Ctx} {r : Shape} {f : Rename Γ Δ} {ρ : Env Γ}
    {σ : Env Δ} (hf : Rename.Agrees f ρ σ) : {s : Shape} → (e : Expr Γ s) → (k : AnfK Δ s r) →
    DiffWith c ρ e →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ : Env Δ') (a : Expr Δ' s), Rename.Agrees g σ τ →
      DiffWith c τ a → a.eval τ = e.eval ρ → DiffWith c τ (k g a)) →
    DiffWith c σ (Axle.anfK f e k)
  | _, .var x, _, _, hk => hk _ σ _ (Rename.Agrees.id σ) trivial (hf x)
  | _, .op o .nil, _, _, hk => hk _ σ _ (Rename.Agrees.id σ) (by cases o <;> trivial) rfl
  | _, .op o (.cons a as), _, h, hk =>
    DiffWithArgs.anfArgs hf (.cons a as) _ (DiffWithOp.args o _ h) fun g τ xs hg hx he =>
      ⟨DiffWithOp.congr o _ xs h hx he,
        hk _ _ (.var .here) (hg.comp (Rename.Agrees.there τ _)) trivial
          (show o.meaning (Exprs.eval τ xs) = o.meaning (Exprs.eval ρ (.cons a as)) by rw [he])⟩
  | _, .share v body, _, h, hk =>
    DiffWith.anfK hf v _ h.1 fun g τ a hg ha hav =>
      DiffWith.bindAtom a _ τ ha fun g2 τ' y hg2 hy =>
        DiffWith.anfK (Rename.Agrees.cons (hy.trans hav) (hf.comp (hg.comp hg2))) body _ h.2
          fun g' τ'' b hg' hb hbe => hk _ τ'' b (hg.comp (hg2.comp hg')) hb hbe
  | _, .index .., _, h, _ => h.elim
  | _, .loop .., _, h, _ => h.elim

theorem DiffWithArgs.anfArgs {c : Smoothness} {Γ Δ : Ctx} {r : Shape} {f : Rename Γ Δ}
    {ρ : Env Γ} {σ : Env Δ} (hf : Rename.Agrees f ρ σ) : {ss : List Shape} → (es : Exprs Γ ss) →
    (k : AnfArgsK Δ ss r) → DiffWithArgs c ρ es →
    (∀ {Δ' : Ctx} (g : Rename Δ Δ') (τ : Env Δ') (xs : Exprs Δ' ss), Rename.Agrees g σ τ →
      DiffWithArgs c τ xs → Exprs.eval τ xs = Exprs.eval ρ es → DiffWith c τ (k g xs)) →
    DiffWith c σ (Axle.anfArgs f es k)
  | _, .nil, _, _, hk => hk _ σ _ (Rename.Agrees.id σ) trivial rfl
  | _, .cons e es, _, h, hk =>
    DiffWith.anfK hf e _ h.1 fun g τ a hg ha hae =>
      DiffWithArgs.anfArgs (hf.comp hg) es _ h.2 fun g' τ' xs hg' hx hxe =>
        hk _ τ' _ (hg.comp hg') ⟨DiffWith.rename hg' a ha, hx⟩ (by
          show ((a.rename g').eval τ', Exprs.eval τ' xs) = (e.eval ρ, Exprs.eval ρ es)
          rw [Expr.eval_rename hg' a, hae, hxe])

end

/-- **Sharing every intermediate value keeps what each operation has at its inputs.** -/
theorem DiffWith.anf {c : Smoothness} {Γ : Ctx} {ρ : Env Γ} {s : Shape} (e : Expr Γ s)
    (h : DiffWith c ρ e) : DiffWith c ρ e.anf :=
  DiffWith.anfK (Rename.Agrees.id ρ) e _ h fun _ _ _ _ ha _ => ha

end Axle
