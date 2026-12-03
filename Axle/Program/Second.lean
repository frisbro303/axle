import Axle.Program.Forward
import Axle.Program.Simp

/-! # Differentiable derivatives

The backward pass and the tangent of a program are programs too, made of its operations and their
derivatives. They are differentiable at their inputs, so that they can be differentiated again,
when the program's operations are differentiable twice over (`DiffAt2`): every `|x|` and `sign x`
at `x ≠ 0`, every divisor nonzero, as `DiffAt` asks, and every `Real.sqrt x` at `x > 0`, since its
derivative divides by `2 √x`. `diffAt_back` and `diffAt_tan` prove it, for every program, and
`diffAt_simp` that simplifying keeps it. -/

namespace Axle

open StableHLO

/-- Where an entrywise function of one argument, and its derivative as the backward pass computes
it, are both differentiable: `|x|` and `sign x` at `x ≠ 0`, `Real.sqrt x` at `x > 0`. -/
def StableHLO.UnaryFn.Twice : UnaryFn → ℝ → Prop
  | .abs, y => y ≠ 0
  | .sqrt, y => 0 < y
  | .sign, y => y ≠ 0
  | .negate, _ => True
  | .exponential, _ => True

/-- Where an entrywise function of two arguments, and its partial derivatives as the backward pass
computes them, are differentiable, given its second argument: `x / y` at `y ≠ 0`. -/
def StableHLO.BinaryFn.Twice : BinaryFn → ℝ → Prop
  | .divide, y => y ≠ 0
  | _, _ => True

theorem StableHLO.UnaryFn.differentiableAt_of_twice (f : UnaryFn) {y : ℝ} (h : f.Twice y) :
    DifferentiableAt ℝ f.eval y :=
  f.differentiableAt_iff.2 fun hf => by
    rcases hf with rfl | rfl | rfl
    · exact h
    · exact ne_of_gt h
    · exact h

theorem StableHLO.BinaryFn.differentiableAt_of_twice (f : BinaryFn) {a b : ℝ} (h : f.Twice b) :
    DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a, b) :=
  f.differentiableAt_iff.2 fun hf => by subst hf; exact h

theorem StableHLO.BinaryFn.differentiableAt_total (f : BinaryFn) (hf : f ≠ .divide) (a b : ℝ) :
    DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a, b) :=
  f.differentiableAt_iff.2 fun h => absurd h hf

/-- Differentiable twice over: what `DiffAt2` asks. -/
def Smoothness.twice : Smoothness where
  un := UnaryFn.Twice
  bin f _ b := f.Twice b
  un_total f _ hf := by rcases hf with rfl | rfl <;> trivial
  bin_total f _ _ hf := by cases f <;> first | trivial | exact absurd rfl hf

/-- **Every operation of `e` is differentiable twice over** at its inputs, in `ρ`, as `DiffAt` asks,
and `Real.sqrt x` at `x > 0`, so that `e`'s backward pass and tangent are differentiable too. -/
abbrev DiffAt2 {Γ : Ctx} (ρ : Env Γ) {t : Shape} (e : Expr Γ t) : Prop := DiffWith .twice ρ e

/-- `c'` asks no more than `c`, of every entrywise function. -/
structure Smoothness.Le (c c' : Smoothness) : Prop where
  /-- Of functions of one argument. -/
  un : ∀ f y, c.un f y → c'.un f y
  /-- Of functions of two arguments. -/
  bin : ∀ f a b, c.bin f a b → c'.bin f a b

theorem Smoothness.twice_le_once : Smoothness.twice.Le .once where
  un f _ h := f.differentiableAt_of_twice h
  bin f _ _ h := f.differentiableAt_of_twice h

mutual

/-- What asks more gives what asks less. -/
theorem DiffWith.mono {c c' : Smoothness} (hc : c.Le c') : {Γ : Ctx} → (ρ : Env Γ) → {t : Shape} →
    (e : Expr Γ t) → DiffWith c ρ e → DiffWith c' ρ e
  | _, _, _, .var _, _ => trivial
  | _, ρ, _, .op o args, h => DiffWithOp.mono hc ρ o args h
  | _, _, _, .index .., h => h.elim
  | _, ρ, _, .share v body, h => ⟨DiffWith.mono hc ρ v h.1, DiffWith.mono hc _ body h.2⟩
  | _, _, _, .loop .., h => h.elim

theorem DiffWithOp.mono {c c' : Smoothness} (hc : c.Le c') : {Γ : Ctx} → (ρ : Env Γ) →
    {ins : List Shape} → {t : Shape} → (o : FOp ins t) → (args : Exprs Γ ins) →
    DiffWithOp c ρ o args → DiffWithOp c' ρ o args
  | _, _, _, _, .const .., .nil, _ => trivial
  | _, _, _, _, .eye _, .nil, _ => trivial
  | _, ρ, _, _, .unary f _, .cons a .nil, h => ⟨DiffWith.mono hc ρ a h.1, fun i => hc.un _ _ (h.2 i)⟩
  | _, ρ, _, _, .binary f _, .cons a (.cons b .nil), h =>
    ⟨DiffWith.mono hc ρ a h.1, DiffWith.mono hc ρ b h.2.1, fun i => hc.bin _ _ _ (h.2.2 i)⟩
  | _, ρ, _, _, .broadcast .., .cons a .nil, h => DiffWith.mono hc ρ a h
  | _, ρ, _, _, .contract .., .cons a (.cons b .nil), h =>
    ⟨DiffWith.mono hc ρ a h.1, DiffWith.mono hc ρ b h.2⟩
  | _, ρ, _, _, .transpose .., .cons a .nil, h => DiffWith.mono hc ρ a h
  | _, ρ, _, _, .sum .., .cons a .nil, h => DiffWith.mono hc ρ a h
  | _, ρ, _, _, .reshape .., .cons a .nil, h => DiffWith.mono hc ρ a h

end

theorem DiffAt2.diffAt {Γ : Ctx} (ρ : Env Γ) {t : Shape} (e : Expr Γ t) (h : DiffAt2 ρ e) :
    DiffAt ρ e :=
  DiffWith.mono Smoothness.twice_le_once ρ e h

/-! ## Renaming -/

mutual

theorem DiffWith.rename {c : Smoothness} {Γ Δ : Ctx} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hf : Rename.Agrees f ρ ρ') : {t : Shape} → (e : Expr Γ t) → DiffWith c ρ e →
    DiffWith c ρ' (e.rename f)
  | _, .var _, _ => trivial
  | _, .op o args, h => DiffWithOp.rename hf o args h
  | _, .index .., h => h.elim
  | _, .share v body, h => by
    refine ⟨DiffWith.rename hf v h.1, ?_⟩
    show DiffWith c ((v.rename f).eval ρ', ρ') (body.rename (Rename.lift f))
    rw [Expr.eval_rename hf v]
    exact DiffWith.rename (Rename.Agrees.lift hf _) body h.2
  | _, .loop .., h => h.elim

theorem DiffWithOp.rename {c : Smoothness} {Γ Δ : Ctx} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hf : Rename.Agrees f ρ ρ') : {ins : List Shape} → {t : Shape} → (o : FOp ins t) →
    (args : Exprs Γ ins) → DiffWithOp c ρ o args → DiffWithOp c ρ' o (args.rename f)
  | _, _, .const .., .nil, _ => trivial
  | _, _, .eye _, .nil, _ => trivial
  | _, _, .unary _ _, .cons a .nil, h =>
    ⟨DiffWith.rename hf a h.1, fun i => by rw [Expr.eval_rename hf a]; exact h.2 i⟩
  | _, _, .binary _ _, .cons a (.cons b .nil), h =>
    ⟨DiffWith.rename hf a h.1, DiffWith.rename hf b h.2.1,
      fun i => by rw [Expr.eval_rename hf a, Expr.eval_rename hf b]; exact h.2.2 i⟩
  | _, _, .broadcast .., .cons a .nil, h => DiffWith.rename hf a h
  | _, _, .contract .., .cons a (.cons b .nil), h =>
    ⟨DiffWith.rename hf a h.1, DiffWith.rename hf b h.2⟩
  | _, _, .transpose .., .cons a .nil, h => DiffWith.rename hf a h
  | _, _, .sum .., .cons a .nil, h => DiffWith.rename hf a h
  | _, _, .reshape .., .cons a .nil, h => DiffWith.rename hf a h

end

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

mutual

theorem DiffWith.rename? {c : Smoothness} {Γ Δ : Ctx} {f : PRename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hf : PRename.Agrees f ρ ρ') : {t : Shape} → (e : Expr Γ t) → (e' : Expr Δ t) →
    DiffWith c ρ e → e.rename? f = some e' → DiffWith c ρ' e'
  | _, .var _, e', _, he => by
    simp only [Expr.rename?, Option.map_eq_some_iff] at he
    obtain ⟨_, _, rfl⟩ := he
    trivial
  | _, .op o args, e', h, he => by
    simp only [Expr.rename?, Option.map_eq_some_iff] at he
    obtain ⟨xs, hxs, rfl⟩ := he
    exact DiffWithOp.congr o args xs h
      (DiffWithArgs.rename? hf args xs (DiffWithOp.args o args h) hxs)
      (Exprs.eval_rename? hf args xs hxs)
  | _, .index .., _, h, _ => h.elim
  | _, .share v body, e', h, he => by
    simp only [Expr.rename?, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
    obtain ⟨v', hv, b', hb, rfl⟩ := he
    refine ⟨DiffWith.rename? hf v v' h.1 hv, ?_⟩
    show DiffWith c (v'.eval ρ', ρ') b'
    rw [Expr.eval_rename? hf v v' hv]
    exact DiffWith.rename? (PRename.Agrees.lift hf _) body b' h.2 hb
  | _, .loop .., _, h, _ => h.elim

theorem DiffWithArgs.rename? {c : Smoothness} {Γ Δ : Ctx} {f : PRename Γ Δ} {ρ : Env Γ}
    {ρ' : Env Δ} (hf : PRename.Agrees f ρ ρ') : {ss : List Shape} → (es : Exprs Γ ss) →
    (es' : Exprs Δ ss) → DiffWithArgs c ρ es → Exprs.rename? f es = some es' →
    DiffWithArgs c ρ' es'
  | _, .nil, es', _, he => by
    simp only [Exprs.rename?, Option.some.injEq] at he
    subst he
    trivial
  | _, .cons e es, es', h, he => by
    simp only [Exprs.rename?, Option.bind_eq_some_iff, Option.map_eq_some_iff] at he
    obtain ⟨e', he', ys, hys, rfl⟩ := he
    exact ⟨DiffWith.rename? hf e e' h.1 he', DiffWithArgs.rename? hf es ys h.2 hys⟩

end

theorem DiffAt.rename {Γ Δ : Ctx} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hf : Rename.Agrees f ρ ρ') {t : Shape} (e : Expr Γ t) (h : DiffAt ρ e) :
    DiffAt ρ' (e.rename f) :=
  DiffWith.rename hf e h

theorem DiffAt.weaken {Γ : Ctx} {k : Kind} {ρ : Env Γ} (v : k.Val) {t : Shape} {e : Expr Γ t}
    (h : DiffAt ρ e) : DiffAt ((v, ρ) : Env (k :: Γ)) (e.weaken (k := k)) :=
  DiffAt.rename (Rename.Agrees.there ρ v) e h

theorem DiffAt.of_pull {Γ Δ : Ctx} (f : Rename Γ Δ) (ρ : Env Δ) {t : Shape} {e : Expr Γ t}
    (h : DiffAt (Env.pull f ρ) e) : DiffAt ρ (e.rename f) :=
  DiffAt.rename (Rename.agrees_pull f ρ) e h

/-! ## The building blocks of derivatives -/

section Blocks

variable {Γ : Ctx} (ρ : Env Γ)

theorem diffAt_cst {s : Shape} (q : ℚ) : DiffAt ρ (Expr.cst (Γ := Γ) s q) := trivial

theorem diffAt_un {s : Shape} (f : UnaryFn) {a : Expr Γ s} (ha : DiffAt ρ a)
    (hd : ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i)) : DiffAt ρ (Expr.un f a) := ⟨ha, hd⟩

theorem diffAt_un_total {s : Shape} (f : UnaryFn) (hf : f = .negate ∨ f = .exponential)
    {a : Expr Γ s} (ha : DiffAt ρ a) : DiffAt ρ (Expr.un f a) :=
  ⟨ha, fun _ => f.differentiableAt_iff.2 fun h => by
    rcases hf with rfl | rfl <;> rcases h with h | h | h <;> cases h⟩

theorem diffAt_bin {s : Shape} (f : BinaryFn) {a b : Expr Γ s} (ha : DiffAt ρ a) (hb : DiffAt ρ b)
    (hd : ∀ i, f.Twice (b.eval ρ i)) : DiffAt ρ (Expr.bin f a b) :=
  ⟨ha, hb, fun _ => f.differentiableAt_of_twice (hd _)⟩

theorem diffAt_bin_total {s : Shape} (f : BinaryFn) (hf : f ≠ .divide) {a b : Expr Γ s}
    (ha : DiffAt ρ a) (hb : DiffAt ρ b) : DiffAt ρ (Expr.bin f a b) :=
  ⟨ha, hb, fun _ => f.differentiableAt_total hf _ _⟩

theorem diffAt_pullUnary {s : Shape} (g : UnaryFn) {a ct : Expr Γ s} (ha : DiffAt ρ a)
    (hct : DiffAt ρ ct) (hg : ∀ i, g.Twice (a.eval ρ i)) : DiffAt ρ (pullUnary g a ct) := by
  cases g with
  | negate => exact diffAt_un_total ρ _ (.inl rfl) hct
  | abs =>
    exact diffAt_bin_total ρ .multiply (by decide) hct
      (diffAt_un ρ .sign ha fun i => UnaryFn.differentiableAt_of_twice .sign (hg i))
  | sqrt =>
    refine diffAt_bin ρ .divide hct (diffAt_bin_total ρ .multiply (by decide) (diffAt_cst ρ 2)
      (diffAt_un ρ .sqrt ha fun i => UnaryFn.differentiableAt_of_twice .sqrt (hg i))) fun i => ?_
    show ((2 : ℚ) : ℝ) * Real.sqrt (a.eval ρ i) ≠ 0
    have := Real.sqrt_pos.2 (hg i)
    positivity
  | exponential =>
    exact diffAt_bin_total ρ .multiply (by decide) hct (diffAt_un_total ρ _ (.inr rfl) ha)
  | sign => exact diffAt_cst ρ 0

theorem diffAt_pullLeft {s : Shape} (g : BinaryFn) {a b ct : Expr Γ s} (hb : DiffAt ρ b)
    (hct : DiffAt ρ ct) (hg : ∀ i, g.Twice (b.eval ρ i)) : DiffAt ρ (pullLeft g a b ct) := by
  cases g with
  | add => exact hct
  | subtract => exact hct
  | multiply => exact diffAt_bin_total ρ .multiply (by decide) hct hb
  | divide => exact diffAt_bin ρ .divide hct hb hg

theorem diffAt_pullRight {s : Shape} (g : BinaryFn) {a b ct : Expr Γ s} (ha : DiffAt ρ a)
    (hb : DiffAt ρ b) (hct : DiffAt ρ ct) (hg : ∀ i, g.Twice (b.eval ρ i)) :
    DiffAt ρ (pullRight g a b ct) := by
  cases g with
  | add => exact hct
  | subtract => exact diffAt_un_total ρ _ (.inl rfl) hct
  | multiply => exact diffAt_bin_total ρ .multiply (by decide) hct ha
  | divide =>
    refine diffAt_un_total ρ _ (.inl rfl) (diffAt_bin ρ .divide
      (diffAt_bin_total ρ .multiply (by decide) hct ha)
      (diffAt_bin_total ρ .multiply (by decide) hb hb) fun i => ?_)
    show b.eval ρ i * b.eval ρ i ≠ 0
    exact mul_ne_zero (hg i) (hg i)

end Blocks

theorem diffAt_pick {Δ : Ctx} (ρ : Env Δ) : {Δ' : Ctx} → {t s : Shape} → (z : Idx Δ' (.tensor t)) →
    (x : Idx Δ' (.tensor s)) → (c : Expr Δ t) → DiffAt ρ c →
    DiffAt ρ (Idx.pick (fun s => Expr.cst s 0) z x c)
  | _, _, _, .here, .here, _, h => h
  | _, _, _, .there z, .there x, c, h => diffAt_pick ρ z x c h
  | _, _, _, .here, .there _, _, _ => trivial
  | _, _, _, .there _, .here, _, _ => trivial

theorem Env.pull_lift_eval {Γ Δ : Ctx} {t : Shape} (f : Rename Γ Δ) (ρ : Env Δ) (v : Expr Γ t) :
    Env.pull (Rename.lift (k := .tensor t) f) (((v.rename f).eval ρ, ρ) : Env (.tensor t :: Δ)) =
      (v.eval (Env.pull f ρ), Env.pull f ρ) := by
  rw [Env.pull_lift, Expr.eval_rename_pull]

theorem diffAt_pullContractLeft {Γ : Ctx} (ρ : Env Γ) (q m k n : Shape) (lt rt : Bool)
    (b : Expr Γ (q ++ Shape.blocks rt k n)) (ct : Expr Γ (q ++ (m ++ n))) (hb : DiffAt ρ b)
    (hct : DiffAt ρ ct) : DiffAt ρ (pullContractLeft q m k n lt rt b ct) := by
  cases lt <;> cases rt
  · exact ⟨hct, hb⟩
  · exact ⟨hct, hb⟩
  · exact ⟨hb, hct⟩
  · exact ⟨hb, hct⟩

theorem diffAt_pullContractRight {Γ : Ctx} (ρ : Env Γ) (q m k n : Shape) (lt rt : Bool)
    (a : Expr Γ (q ++ Shape.blocks lt m k)) (ct : Expr Γ (q ++ (m ++ n))) (ha : DiffAt ρ a)
    (hct : DiffAt ρ ct) : DiffAt ρ (pullContractRight q m k n lt rt a ct) := by
  cases lt <;> cases rt
  · exact ⟨ha, hct⟩
  · exact ⟨hct, ha⟩
  · exact ⟨ha, hct⟩
  · exact ⟨hct, ha⟩

/-! ## The backward pass is differentiable -/

theorem diffAt_upd {Ξ : Ctx} {ρ : Env Ξ} {t : Shape} (c : Expr Ξ t) (hc : DiffAt ρ c) :
    {Γ : Ctx} → {s : Shape} → (y : Idx Γ (.tensor t)) → (z : Idx Γ (.tensor s)) → (a : Expr Ξ s) →
    DiffAt ρ a → DiffAt ρ (Idx.upd (fun a => Expr.bin .add a c) y z a)
  | _, _, .here, .here, _, ha => diffAt_bin_total ρ .add (by decide) ha hc
  | _, _, .there y, .there z, a, ha => diffAt_upd c hc y z a ha
  | _, _, .here, .there _, _, ha => ha
  | _, _, .there _, .here, _, ha => ha

theorem diffAt_collect {Δ Ξ : Ctx} {sx : Shape} (x : Idx Δ (.tensor sx)) (ρ : Env Ξ) :
    {Γ : Ctx} → (f : Rename Γ Δ) → (G : Cot Γ Ξ) →
    (∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ (G y)) → DiffAt ρ (Cot.collect x f G)
  | [], _, _, _ => trivial
  | .tensor _ :: _, f, G, hG => diffAt_bin_total ρ .add (by decide)
      (diffAt_pick ρ (f .here) x _ (hG .here))
      (diffAt_collect x ρ (fun z => f (.there z)) (fun z => G (.there z)) fun y => hG (.there y))
  | .counter :: _, f, G, hG =>
    diffAt_collect x ρ (fun z => f (.there z)) (fun z => G (.there z)) fun y => hG (.there y)

mutual

/-- **The backward pass of a program differentiable twice over is differentiable** at its inputs,
given differentiable cotangents, and what it passes them to differentiable for differentiable
cotangents. -/
theorem diffAt_backK {Γ Ξ : Ctx} {r : Shape} (f : Rename Γ Ξ) (ρ : Env Ξ) :
    {t : Shape} → (e : Expr Γ t) → (ct : Expr Ξ t) → (G : Cot Γ Ξ) → (K : Then Γ Ξ r) →
    DiffAt2 (Env.pull f ρ) e → DiffAt ρ ct → (∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ (G y)) →
    (∀ {Ξ' : Ctx} (g : Rename Ξ Ξ') (ρ' : Env Ξ') (G' : Cot Γ Ξ'), Env.pull g ρ' = ρ →
      (∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ' (G' y)) → DiffAt ρ' (K g G')) →
    DiffAt ρ (backK f e ct G K)
  | _, .var y, ct, _, _, _, hct, hG, hK =>
    hK (fun z => z) ρ _ (Env.pull_id ρ) fun z => diffAt_upd ct hct y z _ (hG z)
  | _, .op o args, ct, G, K, h, hct, hG, hK => diffAt_backOpK f ρ o args ct G K h hct hG hK
  | _, .index .., _, _, _, h, _, _, _ => h.elim
  | _, .loop .., _, _, _, h, _, _, _ => h.elim
  | _, .share (t := t) v body, ct, G, K, h, hct, hG, hK => by
    refine ⟨DiffAt.of_pull f ρ (DiffAt2.diffAt _ v h.1), ?_⟩
    let ρ1 : Env (.tensor t :: Ξ) := ((v.rename f).eval ρ, ρ)
    have hb : DiffAt2 (Env.pull (Rename.lift f) ρ1) body := by
      rw [Env.pull_lift_eval]
      exact h.2
    have hthere : Env.pull (Δ := .tensor t :: Ξ) (fun y => Idx.there y) ρ1 = ρ :=
      (Env.pull_there (fun y => y) _ ρ).trans (Env.pull_id ρ)
    refine diffAt_backK (Rename.lift f) ρ1 body ct.weaken (Cot.ext G) _ hb
      (DiffAt.weaken (k := .tensor t) _ hct) (fun y => ?_) (fun g ρ2 G1 hg hG1 => ?_)
    · cases y with
      | here => trivial
      | there y => exact DiffAt.weaken (k := .tensor t) _ (hG y)
    · let ρ3 : Env (.tensor t :: _) := ((G1 .here).eval ρ2, ρ2)
      have hv : DiffAt2 (Env.pull (fun y => Idx.there (g (Idx.there (f y)))) ρ3) v := by
        rw [Env.pull_there (fun y => g (.there (f y))), Env.pull_comp (fun y => Idx.there (f y)) g,
          hg, Env.pull_there f]
        exact h.1
      refine ⟨hG1 .here, diffAt_backK _ ρ3 v (.var .here) _ _ hv trivial
        (fun y => DiffAt.weaken (k := .tensor t) _ (hG1 (.there y)))
        (fun g' ρ4 G2 hg' hG2 => hK _ ρ4 G2 ?_ hG2)⟩
      rw [Env.pull_comp (fun z => Idx.there (g (Idx.there z))) g', hg',
        Env.pull_there (fun z => g (.there z)), Env.pull_comp (fun z => Idx.there z) g, hg, hthere]

/-- The backward pass through an operation differentiable twice over is differentiable. -/
theorem diffAt_backOpK {Γ Ξ : Ctx} {r : Shape} (f : Rename Γ Ξ) (ρ : Env Ξ) :
    {ins : List Shape} → {t : Shape} → (o : FOp ins t) → (args : Exprs Γ ins) → (ct : Expr Ξ t) →
    (G : Cot Γ Ξ) → (K : Then Γ Ξ r) →
    DiffWithOp .twice (Env.pull f ρ) o args → DiffAt ρ ct →
    (∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ (G y)) →
    (∀ {Ξ' : Ctx} (g : Rename Ξ Ξ') (ρ' : Env Ξ') (G' : Cot Γ Ξ'), Env.pull g ρ' = ρ →
      (∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ' (G' y)) → DiffAt ρ' (K g G')) →
    DiffAt ρ (backOpK f o args ct G K)
  | _, _, .const .., .nil, _, G, _, _, _, hG, hK => hK (fun z => z) ρ G (Env.pull_id ρ) hG
  | _, _, .eye _, .nil, _, G, _, _, _, hG, hK => hK (fun z => z) ρ G (Env.pull_id ρ) hG
  | _, _, .unary g _, .cons a .nil, _, _, _, h, hct, hG, hK =>
    diffAt_backK f ρ a _ _ _ h.1 (diffAt_pullUnary ρ g (DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1))
      hct fun i => by rw [Expr.eval_rename_pull]; exact h.2 i) hG hK
  | _, _, .binary g _, .cons a (.cons b .nil), _, _, _, h, hct, hG, hK => by
    have ha := DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1)
    have hb := DiffAt.of_pull f ρ (DiffAt2.diffAt _ b h.2.1)
    have hg : ∀ i, g.Twice ((b.rename f).eval ρ i) := fun i => by
      rw [Expr.eval_rename_pull]; exact h.2.2 i
    exact diffAt_backK f ρ a _ _ _ h.1 (diffAt_pullLeft ρ g hb hct hg) hG
      fun h1 ρ1 G1 hh hG1 => diffAt_backK _ ρ1 b _ G1 _ (by rw [Env.pull_comp, hh]; exact h.2.1)
        (DiffAt.of_pull h1 ρ1 (by rw [hh]; exact diffAt_pullRight ρ g ha hb hct hg)) hG1
        fun h2 ρ2 G2 hh2 hG2 => hK _ ρ2 G2 (by rw [Env.pull_comp, hh2, hh]) hG2
  | _, _, .broadcast .., .cons a .nil, _, _, _, h, hct, hG, hK => diffAt_backK f ρ a _ _ _ h hct hG hK
  | _, _, .contract .., .cons a (.cons b .nil), _, _, _, h, hct, hG, hK => by
    have ha := DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1)
    have hb := DiffAt.of_pull f ρ (DiffAt2.diffAt _ b h.2)
    exact diffAt_backK f ρ a _ _ _ h.1 (diffAt_pullContractLeft _ _ _ _ _ _ _ _ _ hb hct) hG
      fun h1 ρ1 G1 hh hG1 => diffAt_backK _ ρ1 b _ G1 _ (by rw [Env.pull_comp, hh]; exact h.2)
        (DiffAt.of_pull h1 ρ1 (by rw [hh]; exact diffAt_pullContractRight _ _ _ _ _ _ _ _ _ ha hct)) hG1
        fun h2 ρ2 G2 hh2 hG2 => hK _ ρ2 G2 (by rw [Env.pull_comp, hh2, hh]) hG2
  | _, _, .transpose .., .cons a .nil, _, _, _, h, hct, hG, hK => diffAt_backK f ρ a _ _ _ h hct hG hK
  | _, _, .sum .., .cons a .nil, _, _, _, h, hct, hG, hK => diffAt_backK f ρ a _ _ _ h hct hG hK
  | _, _, .reshape .., .cons a .nil, _, _, _, h, hct, hG, hK => diffAt_backK f ρ a _ _ _ h hct hG hK

end

/-- **The backward pass of a program differentiable twice over is differentiable** at its inputs,
given a differentiable cotangent. -/
theorem diffAt_back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) (ρ : Env Δ) :
    {t : Shape} → (e : Expr Γ t) → (ct : Expr Δ t) → DiffAt2 (Env.pull f ρ) e → DiffAt ρ ct →
    DiffAt ρ (back f x e ct) :=
  fun e ct h hct => diffAt_backK f ρ e ct Cot.zero _ h hct (fun _ => trivial)
    fun _ ρ' G' _ hG' => diffAt_collect x ρ' f G' hG'

/-! ## The tangent is differentiable -/

mutual

/-- **The tangent of a program differentiable twice over is differentiable** at its inputs, given
differentiable tangents of its variables. -/
theorem diffAt_tan {Γ Δ : Ctx} (f : Rename Γ Δ) (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s)
    (ρ : Env Δ) (hT : ∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ (T y)) :
    {t : Shape} → (e : Expr Γ t) → DiffAt2 (Env.pull f ρ) e → DiffAt ρ (tan f T e)
  | _, .var y, _ => hT y
  | _, .op o args, h => diffAt_tanOp f T ρ hT o args h
  | _, .index .., h => h.elim
  | _, .loop .., h => h.elim
  | _, .share (t := t) v body, h => by
    refine ⟨DiffAt.of_pull f ρ (DiffAt2.diffAt _ v h.1), ?_⟩
    let a := (v.rename f).eval ρ
    have hv := DiffAt.weaken (k := .tensor t) a (diffAt_tan f T ρ hT v h.1)
    refine ⟨hv, ?_⟩
    let c := (tan f T v).weaken.eval ((a, ρ) : Env (.tensor t :: Δ))
    have hT' : ∀ {s : Shape} (y : Idx (.tensor t :: _) (.tensor s)),
        DiffAt ((c, a, ρ) : Env (.tensor t :: .tensor t :: Δ)) (tangentsShare T y) := by
      intro s y
      cases y with
      | here => trivial
      | there y => exact DiffAt.weaken (k := .tensor t) c (DiffAt.weaken (k := .tensor t) a (hT y))
    have hb : DiffAt2 (Env.pull (Rename.share f) ((c, a, ρ) : Env (.tensor t :: .tensor t :: Δ)))
        body := by
      rw [Env.pull_share]
      show DiffAt2 ((v.rename f).eval ρ, Env.pull f ρ) body
      rw [Expr.eval_rename_pull]
      exact h.2
    exact diffAt_tan (Rename.share f) (tangentsShare T) _ hT' body hb

/-- The tangent of an operation differentiable twice over is differentiable. -/
theorem diffAt_tanOp {Γ Δ : Ctx} (f : Rename Γ Δ) (T : ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Δ s)
    (ρ : Env Δ) (hT : ∀ {s : Shape} (y : Idx Γ (.tensor s)), DiffAt ρ (T y)) :
    {ins : List Shape} → {t : Shape} → (o : FOp ins t) → (args : Exprs Γ ins) →
    DiffWithOp .twice (Env.pull f ρ) o args → DiffAt ρ (tanOp f T o args)
  | _, _, .const .., .nil, _ => trivial
  | _, _, .eye _, .nil, _ => trivial
  | _, _, .unary g _, .cons a .nil, h =>
    diffAt_pullUnary ρ g (DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1)) (diffAt_tan f T ρ hT a h.1)
      fun i => by rw [Expr.eval_rename_pull]; exact h.2 i
  | _, _, .binary g _, .cons a (.cons b .nil), h => by
    have ha := DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1)
    have hb := DiffAt.of_pull f ρ (DiffAt2.diffAt _ b h.2.1)
    have hg : ∀ i, g.Twice ((b.rename f).eval ρ i) := fun i => by
      rw [Expr.eval_rename_pull]; exact h.2.2 i
    exact diffAt_bin_total _ .add (by decide)
      (diffAt_pullLeft ρ g hb (diffAt_tan f T ρ hT a h.1) hg)
      (diffAt_pullRight ρ g ha hb (diffAt_tan f T ρ hT b h.2.1) hg)
  | _, _, .broadcast .., .cons a .nil, h => diffAt_tan f T ρ hT a h
  | _, _, .contract .., .cons a (.cons b .nil), h =>
    diffAt_bin_total _ .add (by decide)
      ⟨diffAt_tan f T ρ hT a h.1, DiffAt.of_pull f ρ (DiffAt2.diffAt _ b h.2)⟩
      ⟨DiffAt.of_pull f ρ (DiffAt2.diffAt _ a h.1), diffAt_tan f T ρ hT b h.2⟩
  | _, _, .transpose .., .cons a .nil, h => diffAt_tan f T ρ hT a h
  | _, _, .sum .., .cons a .nil, h => diffAt_tan f T ρ hT a h
  | _, _, .reshape .., .cons a .nil, h => diffAt_tan f T ρ hT a h

end

/-! ## Simplifying keeps a program differentiable -/

section Simp

variable {c : Smoothness} {Γ : Ctx} (ρ : Env Γ)

theorem diffWith_simpBinary {s : Shape} (f : BinaryFn) (a b : Expr Γ s) (ha : DiffWith c ρ a)
    (hb : DiffWith c ρ b) (hd : ∀ i, c.bin f (a.eval ρ i) (b.eval ρ i)) :
    DiffWith c ρ (simpBinary f a b) := by
  unfold simpBinary
  split
  · split_ifs
    · exact trivial
    · exact trivial
    · exact trivial
    · exact ⟨ha, hb, hd⟩
  · split_ifs
    · exact hb
    · exact hb
    · exact ⟨ha, hb, hd⟩
  · split_ifs
    · exact ha
    · exact ha
    · exact ⟨ha, hb, hd⟩
  · exact ⟨ha, hb, hd⟩

theorem diffWith_simpUnary {s : Shape} (f : UnaryFn) (a : Expr Γ s) (ha : DiffWith c ρ a)
    (hd : ∀ i, c.un f (a.eval ρ i)) : DiffWith c ρ (simpUnary f a) := by
  unfold simpUnary
  split
  · exact trivial
  · exact ⟨ha, hd⟩

theorem diffWith_simpContract (q : Shape) : (m k n : Shape) → (lt rt : Bool) →
    (a : Expr Γ (q ++ Shape.blocks lt m k)) → (b : Expr Γ (q ++ Shape.blocks rt k n)) →
    DiffWith c ρ a → DiffWith c ρ b → DiffWith c ρ (simpContract q m k n lt rt a b)
  | [], [], n, lt, false, a, b, ha, hb => by
    show DiffWith c ρ (if a.const? = some 1 then b
      else .op (.contract q [] [] n lt false) (.cons a (.cons b .nil)))
    split_ifs
    · exact hb
    · exact ⟨ha, hb⟩
  | [], [], n, lt, true, a, b, ha, hb => by
    show DiffWith c ρ (if a.const? = some 1 then .op (.transpose q n []) (.cons b .nil)
      else .op (.contract q [] [] n lt true) (.cons a (.cons b .nil)))
    split_ifs
    · exact hb
    · exact ⟨ha, hb⟩
  | _ :: _, [], [], false, rt, a, b, ha, hb => by
    show DiffWith c ρ (if b.const? = some 1 then a
      else .op (.contract q _ [] [] false rt) (.cons a (.cons b .nil)))
    split_ifs
    · exact ha
    · exact ⟨ha, hb⟩
  | _ :: _, [], [], true, rt, a, b, ha, hb => by
    show DiffWith c ρ (if b.const? = some 1 then .op (.transpose q [] _) (.cons a .nil)
      else .op (.contract q _ [] [] true rt) (.cons a (.cons b .nil)))
    split_ifs
    · exact ha
    · exact ⟨ha, hb⟩
  | _ :: _, [], _ :: _, _, _, _, _, ha, hb => ⟨ha, hb⟩
  | [], _ :: _, _, _, _, _, _, ha, hb => ⟨ha, hb⟩
  | _ :: _, _ :: _, _, _, _, _, _, ha, hb => ⟨ha, hb⟩

theorem diffWith_simpMove {s t : Shape} (o : FOp [s] t) (a : Expr Γ s)
    (h : DiffWith c ρ a → DiffWith c ρ (.op o (.cons a .nil))) (ha : DiffWith c ρ a) :
    DiffWith c ρ (simpMove o a) := by
  unfold simpMove
  split
  · exact trivial
  · exact h ha

theorem diffWith_shareSimp {s t : Shape} (v : Expr Γ t) (body : Expr (.tensor t :: Γ) s)
    (hv : DiffWith c ρ v) (hb : DiffWith c (v.eval ρ, ρ) body) :
    DiffWith c ρ (shareSimp v body) := by
  unfold shareSimp
  split
  · next b hb' => exact DiffWith.rename? (PRename.Agrees.drop (k := .tensor t) ρ (v.eval ρ)) body b hb hb'
  · split
    · exact hv
    · exact ⟨hv, hb⟩

end Simp

/-- Every expression a substitution puts in place of a tensor has what `c` asks. -/
def Subst.DiffWith {Γ Δ : Ctx} (c : Smoothness) (σ : Subst Γ Δ) (ρ' : Env Δ) : Prop :=
  ∀ {s : Shape} (x : Idx Γ (.tensor s)), Axle.DiffWith c ρ' (σ x)

theorem Subst.DiffWith.lift {c : Smoothness} {Γ Δ : Ctx} {k : Kind} {σ : Subst Γ Δ} {ρ' : Env Δ}
    (h : Subst.DiffWith c σ ρ') (v : k.Val) :
    Subst.DiffWith c (Subst.lift (k := k) σ) ((v, ρ') : Env (k :: Δ)) := fun x => by
  cases x with
  | here => trivial
  | there x => exact DiffWith.rename (Rename.Agrees.there ρ' v) _ (h x)

mutual

/-- **Simplifying with a substitution keeps what each operation has at its inputs.** -/
theorem DiffWith.simpWith {c : Smoothness} {Γ Δ : Ctx} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hσ : Subst.Agrees σ ρ ρ') (hd : Subst.DiffWith c σ ρ') : {s : Shape} → (e : Expr Γ s) →
    DiffWith c ρ e → DiffWith c ρ' (e.simpWith σ)
  | _, .var x, _ => hd x
  | _, .op o args, h => DiffWithOp.simpWith hσ hd o args h
  | _, .index .., h => h.elim
  | _, .share v body, h => by
    have hv := DiffWith.simpWith hσ hd v h.1
    have hb : DiffWith c ((v.simpWith σ).eval ρ', ρ) body := by
      rw [Expr.simpWith_eval hσ v]
      exact h.2
    show DiffWith c ρ' (if (v.simpWith σ).atom? then body.simpWith (Subst.cons (v.simpWith σ) σ)
      else shareSimp (v.simpWith σ) (body.simpWith (Subst.lift σ)))
    split
    · refine DiffWith.simpWith (hσ.cons (v.simpWith σ)) (fun x => ?_) body hb
      cases x with
      | here => exact hv
      | there x => exact hd x
    · refine diffWith_shareSimp ρ' _ _ hv ?_
      exact DiffWith.simpWith (hσ.lift _) (hd.lift _) body hb
  | _, .loop .., h => h.elim

theorem DiffWithOp.simpWith {c : Smoothness} {Γ Δ : Ctx} {σ : Subst Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (hσ : Subst.Agrees σ ρ ρ') (hd : Subst.DiffWith c σ ρ') : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (args : Exprs Γ ins) → DiffWithOp c ρ o args →
    DiffWith c ρ' (simpOp o (Exprs.simpWith σ args))
  | _, _, .const .., .nil, _ => trivial
  | _, _, .eye _, .nil, _ => trivial
  | _, _, .unary f _, .cons a .nil, h =>
    diffWith_simpUnary ρ' f _ (DiffWith.simpWith hσ hd a h.1) fun i => by
      rw [Expr.simpWith_eval hσ]; exact h.2 i
  | _, _, .binary f _, .cons a (.cons b .nil), h =>
    diffWith_simpBinary ρ' f _ _ (DiffWith.simpWith hσ hd a h.1) (DiffWith.simpWith hσ hd b h.2.1)
      fun i => by rw [Expr.simpWith_eval hσ, Expr.simpWith_eval hσ]; exact h.2.2 i
  | _, _, .broadcast .., .cons a .nil, h =>
    diffWith_simpMove ρ' _ _ id (DiffWith.simpWith hσ hd a h)
  | _, _, .contract q m k n lt rt, .cons a (.cons b .nil), h =>
    diffWith_simpContract ρ' q m k n lt rt _ _ (DiffWith.simpWith hσ hd a h.1)
      (DiffWith.simpWith hσ hd b h.2)
  | _, _, .transpose .., .cons a .nil, h =>
    diffWith_simpMove ρ' _ _ id (DiffWith.simpWith hσ hd a h)
  | _, _, .sum .., .cons a .nil, h => DiffWith.simpWith hσ hd a h
  | _, _, .reshape .., .cons a .nil, h =>
    diffWith_simpMove ρ' _ _ id (DiffWith.simpWith hσ hd a h)

end

/-- **Simplifying keeps a program differentiable** at its inputs. -/
theorem diffAt_simp {Γ : Ctx} (ρ : Env Γ) {s : Shape} (e : Expr Γ s) (h : DiffAt ρ e) :
    DiffAt ρ e.simp :=
  DiffWith.simpWith (Subst.Agrees.id ρ) (fun _ => trivial) e h

end Axle
