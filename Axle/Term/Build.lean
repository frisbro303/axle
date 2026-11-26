import Axle.Term.Rename

/-! # Building programs

Program transformations (gradient rules, reverse mode, batching, compilation) build `Term`s. In a
`Term`, a variable is a position in the scope, so every variable bound earlier must be shifted
past each new binding. This file hides that bookkeeping:

* `op1 o vars[x, y] fun z => body` binds the result of `o` on `x, y` as `z`;
* a variable of an outer scope can be used in any inner one: `vars[…]` shifts it (`Extends`);
* `Term.seq` / `Term.bindK` run one program and continue with its results.

So a gradient rule reads like the formula it computes, e.g. the rule of `x * y`:

```
op1 (.multiply s) vars[ȳ, y] fun x̄ =>
op1 (.multiply s) vars[x, ȳ] fun ȳ' =>
.ret vars[x̄, ȳ']
```

and the program built is exactly the one written with explicit positions (`rfl`). -/

namespace Axle

/-! ## Variables of outer scopes -/

/-- `Δ` is `Γ` with variables added in front: every variable of `Γ` is one of `Δ`. Found by
instance search, so outer variables can be used in inner scopes without counting binders. -/
class Extends (Γ Δ : Scope) where
  ren : Ren Γ Δ

instance (priority := high) Extends.refl (Γ : Scope) : Extends Γ Γ := ⟨fun v => v⟩

instance Extends.step {Γ Δ : Scope} {k : Kind} [e : Extends Γ Δ] : Extends Γ (k :: Δ) :=
  ⟨fun v => .there (e.ren v)⟩

/-- A variable of an outer scope `Γ`, in the inner scope `Δ`. -/
abbrev up {Γ Δ : Scope} [e : Extends Γ Δ] {k : Kind} (v : Var Γ k) : Var Δ k := e.ren v

/-- Run-time indices of an outer scope, in the inner scope `Δ`. -/
abbrev upIdx {Γ Δ : Scope} [e : Extends Γ Δ] {m : ℕ} (ι : Fin m → IndexExpr Γ) :
    Fin m → IndexExpr Δ := fun j => (ι j).rename e.ren

/-- `vars[x, y, …]`: the arguments `x, y, …`, each from any enclosing scope. -/
syntax "vars[" term,* "]" : term
macro_rules
  | `(vars[]) => `(Args.nil)
  | `(vars[$x]) => `(Args.cons (up $x) Args.nil)
  | `(vars[$x, $xs,*]) => `(Args.cons (up $x) vars[$xs,*])

/-! ## Binding results -/

/-- No run-time indices (for operations that take none). -/
abbrev noIdx {Γ : Scope} {m : ℕ} (h : m = 0) : Fin m → IndexExpr Γ :=
  fun j => absurd j.isLt (by simp [h])

/-- `z := o[ι](xs)`, then `body z`. -/
abbrev opI {Γ : Scope} {ins : List Shape} {out : Shape} {r : List Shape} (o : Op ins [out])
    (ι : Fin o.indices → IndexExpr Γ) (xs : Args Γ ins)
    (body : Var (.tensor out :: Γ) (.tensor out) → Term (.tensor out :: Γ) r) : Term Γ r :=
  .op o ι xs (body .here)

/-- `z := o(xs)`, then `body z`, for an operation without run-time indices. -/
abbrev op1 {Γ : Scope} {ins : List Shape} {out : Shape} {r : List Shape} (o : Op ins [out])
    (xs : Args Γ ins) (body : Var (.tensor out :: Γ) (.tensor out) → Term (.tensor out :: Γ) r)
    (h : o.indices = 0 := by rfl) : Term Γ r :=
  .op o (noIdx h) xs (body .here)

/-- `(z₁, z₂) := o(xs)`, then `body z₁ z₂`, for a two-result operation without run-time
indices. -/
abbrev op2 {Γ : Scope} {ins : List Shape} {o₁ o₂ : Shape} {r : List Shape} (o : Op ins [o₁, o₂])
    (xs : Args Γ ins)
    (body : Var (.tensor o₁ :: .tensor o₂ :: Γ) (.tensor o₁) →
      Var (.tensor o₁ :: .tensor o₂ :: Γ) (.tensor o₂) → Term (.tensor o₁ :: .tensor o₂ :: Γ) r)
    (h : o.indices = 0 := by rfl) : Term Γ r :=
  .op o (noIdx h) xs (body .here (.there .here))

/-! ## Zeros -/

/-- Zero values (as the literal `0`, which `zerosK` computes). -/
noncomputable def Values.zero : (ss : List Shape) → Values ss
  | [] => ()
  | _ :: ss => (fun _ => ((0 : ℚ) : ℝ), Values.zero ss)

/-- Zero tensors of shapes `ss`, then continue with them. -/
def zerosK {R : List Shape} : {Δ : Scope} → (ss : List Shape) →
    ((Δ' : Scope) → Ren Δ Δ' → Args Δ' ss → Term Δ' R) → Term Δ R
  | _, [], K => K _ (fun v => v) .nil
  | _, s :: ss, K => op1 (.constant s 0) .nil fun _ =>
      zerosK ss fun Δ' f xs => K Δ' (fun v => f (.there v)) (.cons (f .here) xs)

/-! ## Sequencing -/

/-- The variables shifted under new tensors. -/
def Ren.weaken {Γ : Scope} : (ss : List Shape) → Ren Γ (Shape.kinds ss ++ Γ)
  | [] => fun v => v
  | _ :: ss => fun v => .there (Ren.weaken ss v)

/-- Run `t`, then continue with its results, in the scope after its steps. -/
def Term.seq {r r' : List Shape} :
    {Δ : Scope} → Term Δ r → ((Δ' : Scope) → Ren Δ Δ' → Args Δ' r → Term Δ' r') → Term Δ r'
  | _, .ret xs, K => K _ (fun v => v) xs
  | _, @Term.op _ _ outs _ o ι xs body, K =>
    .op o ι xs (body.seq fun Δ' f ys => K Δ' (fun v => f (Ren.weaken outs v)) ys)
  | _, @Term.loop _ ss _ n down init step body, K =>
    .loop n down init step (body.seq fun Δ' f ys => K Δ' (fun v => f (Ren.weaken ss v)) ys)

/-- `Term.seq` with a continuation that may fail. -/
def Term.bindK {r r' : List Shape} :
    {Δ : Scope} → Term Δ r → ((Δ' : Scope) → Ren Δ Δ' → Args Δ' r → Option (Term Δ' r')) →
      Option (Term Δ r')
  | _, .ret xs, K => K _ (fun v => v) xs
  | _, @Term.op _ _ outs _ o ι xs body, K =>
    (body.bindK fun Δ' f ys => K Δ' (fun v => f (Ren.weaken outs v)) ys).map (.op o ι xs)
  | _, @Term.loop _ ss _ n down init step body, K =>
    (body.bindK fun Δ' f ys => K Δ' (fun v => f (Ren.weaken ss v)) ys).map (.loop n down init step)

section Lemmas

variable {Γ Δ : Scope}

theorem Ren.Agrees.comp {Θ : Scope} {f : Ren Γ Δ} {g : Ren Δ Θ} {ρ : Env Γ} {ρ' : Env Δ}
    {ρ'' : Env Θ} (hf : f.Agrees ρ ρ') (hg : g.Agrees ρ' ρ'') :
    Ren.Agrees (fun v => g (f v)) ρ ρ'' := fun v => (hg (f v)).trans (hf v)

theorem Ren.Agrees.id (ρ : Env Γ) : Ren.Agrees (fun v => v) ρ ρ := fun _ => rfl

theorem Ren.weaken_agrees : (ss : List Shape) → (V : Values ss) → (ρ : Env Γ) →
    Ren.Agrees (Ren.weaken ss) ρ (Env.push V ρ)
  | [], _, _ => fun _ => rfl
  | _ :: ss, (_, Vs), ρ => fun v => by
    show Var.get (Ren.weaken ss v) (Env.push Vs ρ) = _
    exact Ren.weaken_agrees ss Vs ρ v

/-- Running `t` and continuing with `K` means `K`'s meaning on `t`'s results. -/
theorem Term.seq_spec {r r' : List Shape} (t : Term Δ r) :
    ∀ (K : (Δ' : Scope) → Ren Δ Δ' → Args Δ' r → Term Δ' r') (Ψ : Values r → Values r')
      (ρ : Env Δ),
      (∀ Δ' (f : Ren Δ Δ') (ys : Args Δ' r) (ρ' : Env Δ'), f.Agrees ρ ρ' →
        (K Δ' f ys).meaning ρ' = Ψ (ys.get ρ')) →
      (t.seq K).meaning ρ = Ψ (t.meaning ρ) := by
  induction t with
  | ret xs => intro K Ψ ρ hK; exact hK _ _ xs ρ (Ren.Agrees.id ρ)
  | @op Δ ins outs r o ι xs body ih =>
    intro K Ψ ρ hK
    exact ih _ Ψ _ fun Δ' f ys ρ' hf =>
      hK Δ' _ ys ρ' (Ren.Agrees.comp (Ren.weaken_agrees outs _ ρ) hf)
  | @loop Δ ss r n down init step body ihs ihb =>
    intro K Ψ ρ hK
    exact ihb _ Ψ _ fun Δ' f ys ρ' hf =>
      hK Δ' _ ys ρ' (Ren.Agrees.comp (Ren.weaken_agrees ss _ ρ) hf)

/-- Running `t` and continuing with `K` means `K`'s meaning on `t`'s results. -/
theorem Term.bindK_spec {r r' : List Shape} (t : Term Δ r) :
    ∀ (K : (Δ' : Scope) → Ren Δ Δ' → Args Δ' r → Option (Term Δ' r')) (Ψ : Values r → Values r')
      (ρ : Env Δ) {u : Term Δ r'},
      (∀ Δ' (f : Ren Δ Δ') (ys : Args Δ' r) (ρ' : Env Δ') u', f.Agrees ρ ρ' → K Δ' f ys = some u' →
        u'.meaning ρ' = Ψ (ys.get ρ')) →
      t.bindK K = some u → u.meaning ρ = Ψ (t.meaning ρ) := by
  induction t with
  | ret xs => intro K Ψ ρ u hK hu; exact hK _ _ xs ρ u (Ren.Agrees.id ρ) hu
  | @op Δ ins outs r o ι xs body ih =>
    intro K Ψ ρ u hK hu
    simp only [Term.bindK, Option.map_eq_some_iff] at hu
    obtain ⟨b, hb, rfl⟩ := hu
    exact ih _ Ψ _ (fun Δ' f ys ρ' u' hf hK' =>
      hK Δ' _ ys ρ' u' (Ren.Agrees.comp (Ren.weaken_agrees outs _ ρ) hf) hK') hb
  | @loop Δ ss r n down init step body ihs ihb =>
    intro K Ψ ρ u hK hu
    simp only [Term.bindK, Option.map_eq_some_iff] at hu
    obtain ⟨b, hb, rfl⟩ := hu
    exact ihb _ Ψ _ (fun Δ' f ys ρ' u' hf hK' =>
      hK Δ' _ ys ρ' u' (Ren.Agrees.comp (Ren.weaken_agrees ss _ ρ) hf) hK') hb

end Lemmas

end Axle
