import Axle.Term.Meaning

/-! # Moving a program to another scope

`Term.rename f t` is `t` with every variable `v` replaced by `f v`. If `f` maps each variable to one
with the same value, the meaning is unchanged (`Term.meaning_rename`). Program transformations
(derivatives, conversion from user programs) build programs in one scope and move them here. -/

namespace Axle

/-- A map of variables from scope `Γ` to scope `Δ`, keeping kinds. -/
abbrev Ren (Γ Δ : Scope) := ∀ {k : Kind}, Var Γ k → Var Δ k

/-- Under one more binder. -/
def Ren.lift {Γ Δ : Scope} (f : Ren Γ Δ) (k' : Kind) : Ren (k' :: Γ) (k' :: Δ)
  | _, .here => .here
  | _, .there v => .there (f v)

/-- Under several new tensors. -/
def Ren.liftMany {Γ Δ : Scope} (f : Ren Γ Δ) : (ss : List Shape) →
    Ren (Shape.kinds ss ++ Γ) (Shape.kinds ss ++ Δ)
  | [] => f
  | s :: ss => Ren.lift (Ren.liftMany f ss) (.tensor s)

def IndexExpr.rename {Γ Δ : Scope} (f : Ren Γ Δ) : IndexExpr Γ → IndexExpr Δ
  | .lit n => .lit n
  | .var v => .var (f v)
  | .add a b => .add (a.rename f) (b.rename f)
  | .mul a b => .mul (a.rename f) (b.rename f)
  | .sub a b => .sub (a.rename f) (b.rename f)

def Args.rename {Γ Δ : Scope} (f : Ren Γ Δ) : {ss : List Shape} → Args Γ ss → Args Δ ss
  | [], .nil => .nil
  | _ :: _, .cons v rest => .cons (f v) (rest.rename f)

/-- `t` with its variables moved by `f`. -/
def Term.rename : {Γ Δ : Scope} → {r : List Shape} → Ren Γ Δ → Term Γ r → Term Δ r
  | _, _, _, f, .ret xs => .ret (xs.rename f)
  | _, _, _, f, @Term.op _ _ outs _ o ι xs body =>
    .op o (fun j => (ι j).rename f) (xs.rename f) (body.rename (Ren.liftMany f outs))
  | _, _, _, f, @Term.loop _ ss _ n down init step body =>
    .loop n down (init.rename f) (step.rename (Ren.lift (Ren.liftMany f ss) .counter))
      (body.rename (Ren.liftMany f ss))

/-- `f` maps every variable to one with the same value. -/
def Ren.Agrees {Γ Δ : Scope} (f : Ren Γ Δ) (ρ : Env Γ) (σ : Env Δ) : Prop :=
  ∀ {k : Kind} (v : Var Γ k), (f v).get σ = v.get ρ

theorem Ren.Agrees.lift {Γ Δ : Scope} {f : Ren Γ Δ} {ρ : Env Γ} {σ : Env Δ} (h : f.Agrees ρ σ) :
    ∀ (k : Kind) (a : match k with | .tensor s => Value s | .counter => ℕ),
      Ren.Agrees (Ren.lift f k) ((match k, a with | .tensor _, a => (a, ρ) | .counter, a => (a, ρ)) :
        Env (k :: Γ)) (match k, a with | .tensor _, a => (a, σ) | .counter, a => (a, σ)) := by
  intro k a _ v
  cases k with
  | tensor s =>
    cases v with
    | here => rfl
    | there v => exact h v
  | counter =>
    cases v with
    | here => rfl
    | there v => exact h v

theorem Ren.Agrees.push {Γ Δ : Scope} {f : Ren Γ Δ} {ρ : Env Γ} {σ : Env Δ} (h : f.Agrees ρ σ) :
    ∀ (ss : List Shape) (V : Values ss), Ren.Agrees (Ren.liftMany f ss) (Env.push V ρ) (Env.push V σ)
  | [], _ => h
  | s :: ss, (v, vs) => Ren.Agrees.lift (Ren.Agrees.push h ss vs) (.tensor s) v

theorem IndexExpr.eval_rename {Γ Δ : Scope} {f : Ren Γ Δ} {ρ : Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) (e : IndexExpr Γ) : (e.rename f).eval σ = e.eval ρ := by
  induction e with
  | lit n => rfl
  | var v => exact h v
  | add a b iha ihb => simp [IndexExpr.rename, IndexExpr.eval, iha, ihb]
  | mul a b iha ihb => simp [IndexExpr.rename, IndexExpr.eval, iha, ihb]
  | sub a b iha ihb => simp [IndexExpr.rename, IndexExpr.eval, iha, ihb]

theorem Args.get_rename {Γ Δ : Scope} {f : Ren Γ Δ} {ρ : Env Γ} {σ : Env Δ} (h : f.Agrees ρ σ) :
    ∀ {ss : List Shape} (xs : Args Γ ss), (xs.rename f).get σ = xs.get ρ
  | [], .nil => rfl
  | _ :: _, .cons v rest => by
    show ((f v).get σ, (rest.rename f).get σ) = (v.get ρ, rest.get ρ)
    rw [h v, Args.get_rename h rest]

/-- **Moving a program does not change its meaning.** -/
theorem Term.meaning_rename {Γ : Scope} {r : List Shape} (t : Term Γ r) :
    ∀ {Δ : Scope} (f : Ren Γ Δ) (ρ : Env Γ) (σ : Env Δ), f.Agrees ρ σ →
      (t.rename f).meaning σ = t.meaning ρ := by
  induction t with
  | ret xs => intro Δ f ρ σ h; exact Args.get_rename h xs
  | @op Γ ins outs r o ι xs body ih =>
    intro Δ f ρ σ h
    simp only [Term.rename, Term.meaning]
    have hι : (fun j => ((ι j).rename f).eval σ) = fun j => (ι j).eval ρ :=
      funext fun j => IndexExpr.eval_rename h (ι j)
    rw [hι, Args.get_rename h xs]
    exact ih (Ren.liftMany f outs) _ _ (h.push outs _)
  | @loop Γ ss r n down init step body ihs ihb =>
    intro Δ f ρ σ h
    simp only [Term.rename, Term.meaning]
    rw [Args.get_rename h init]
    have hstep : ∀ j S, (step.rename (Ren.lift (Ren.liftMany f ss) .counter)).meaning
        ((counterAt down n j, Env.push S σ) : Env (.counter :: Shape.kinds ss ++ Δ)) =
        step.meaning ((counterAt down n j, Env.push S ρ) : Env (.counter :: Shape.kinds ss ++ Γ)) :=
      fun j S => ihs (Ren.lift (Ren.liftMany f ss) .counter) _ _
        (Ren.Agrees.lift (Ren.Agrees.push h ss S) .counter (counterAt down n j))
    have hit : ∀ m, iterate (fun j S => (step.rename (Ren.lift (Ren.liftMany f ss) .counter)).meaning
        ((counterAt down n j, Env.push S σ) : Env (.counter :: Shape.kinds ss ++ Δ))) m (init.get ρ) =
        iterate (fun j S => step.meaning ((counterAt down n j, Env.push S ρ) :
          Env (.counter :: Shape.kinds ss ++ Γ))) m (init.get ρ) := by
      intro m
      induction m with
      | zero => rfl
      | succ m ih => simp only [iterate, hstep, ih]
    rw [hit]
    exact ihb (Ren.liftMany f ss) _ _ (h.push ss _)

end Axle
