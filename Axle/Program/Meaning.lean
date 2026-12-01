import Axle.Trusted.Semantics.Meaning

/-! # What StableHLO programs mean

`Prog.meaning`, the exact meaning of a program, and facts about it, which the compiler's proof and
`xla_computes` use. It is the trusted `Prog.meaningWith` with each operation's trusted
`Op.meaning` (`Prog.meaningWith_meaning`), so it is defined here, outside the trusted base. -/

namespace Axle.StableHLO

/-- **The meaning of a program**, each operation meaning `Op.meaning`. -/
noncomputable def Prog.meaning : {Γ : Scope} → {r : List TensorType} → Prog Γ r → Vals Γ → Vals r
  | _, _, .ret xs, ρ => xs.get ρ
  | _, _, .op o xs body, ρ => body.meaning (Vals.cons (o.meaning (xs.get ρ)) ρ)
  | _, _, .loop n init step body, ρ =>
    body.meaning (Vals.append (Fin.foldl n (fun S k =>
      step.meaning (Vals.cons (counter k) (Vals.append S ρ))) (init.get ρ)) ρ)

theorem Prog.meaningWith_meaning : {Γ : Scope} → {r : List TensorType} → (p : Prog Γ r) →
    p.meaningWith (fun o => o.meaning) = p.meaning
  | _, _, .ret _ => rfl
  | _, _, .op _ _ body => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, Prog.meaningWith_meaning body]
  | _, _, .loop _ _ step body => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, Prog.meaningWith_meaning step,
      Prog.meaningWith_meaning body]

/-! ## Renamings -/

/-- `f` sends each variable to one with the same value. -/
def Ren.Agrees {Γ Δ : Scope} (f : Ren Γ Δ) (ρ : Vals Γ) (ρ' : Vals Δ) : Prop :=
  ∀ {t : TensorType} (v : Var Γ t), (f v).get ρ' = v.get ρ

theorem Ren.Agrees.id {Γ : Scope} (ρ : Vals Γ) : Ren.Agrees (fun v => v) ρ ρ := fun _ => rfl

theorem Ren.Agrees.comp {Γ Δ Θ : Scope} {f : Ren Γ Δ} {g : Ren Δ Θ} {ρ : Vals Γ} {ρ' : Vals Δ}
    {ρ'' : Vals Θ} (hf : Ren.Agrees f ρ ρ') (hg : Ren.Agrees g ρ' ρ'') :
    Ren.Agrees (fun v => g (f v)) ρ ρ'' := fun v => (hg (f v)).trans (hf v)

theorem Ren.Agrees.there {Γ : Scope} {t : TensorType} (ρ : Vals Γ) (x : t.Val) :
    Ren.Agrees (fun v => Var.there v) ρ ((x, ρ) : Vals (t :: Γ)) := fun _ => rfl

@[simp] theorem Args.get_rename {Γ Δ : Scope} {f : Ren Γ Δ} {ρ : Vals Γ} {ρ' : Vals Δ}
    (hf : Ren.Agrees f ρ ρ') : {ts : List TensorType} → (xs : Args Γ ts) →
    (xs.rename f).get ρ' = xs.get ρ
  | [], .nil => rfl
  | _ :: _, .cons v rest => by
    show ((f v).get ρ', (rest.rename f).get ρ') = (v.get ρ, rest.get ρ)
    rw [hf v, Args.get_rename hf rest]

theorem Var.get_skip {Γ : Scope} (ρ : Vals Γ) : (ts : List TensorType) → (vs : Vals ts) →
    Ren.Agrees (Var.skip ts) ρ (Vals.append vs ρ)
  | [], _ => fun _ => rfl
  | _ :: ts, vs => fun v => Var.get_skip ρ ts vs.2 v

theorem Args.get_front {Γ : Scope} (ρ : Vals Γ) : (ts : List TensorType) → (vs : Vals ts) →
    (Args.front ts).get (Vals.append vs ρ) = vs
  | [], () => rfl
  | t :: ts, (v, vs) => by
    have h := Args.get_rename (f := fun w => Var.there w) (Ren.Agrees.there (Vals.append vs ρ) v)
      (Args.front ts (Γ := Γ))
    exact Prod.ext rfl (h.trans (Args.get_front ρ ts vs))

end Axle.StableHLO
