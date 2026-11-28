import Axle.Term.Term

/-! # What a program means

The exact result of a program, given exact values for the tensors in scope. A loop means
`Fin.foldl`: step `k` applied to the state and to entry `k` of the loop's arrays. -/

namespace Axle

/-- The value of a variable. -/
def Var.get : {Γ : Scope} → {s : Shape} → Var Γ s → Values Γ → Value s
  | _ :: _, _, .here, ρ => ρ.1
  | _ :: _, _, .there v, ρ => v.get ρ.2

/-- The values of arguments. -/
def Args.get {Γ : Scope} (ρ : Values Γ) : {ss : List Shape} → Args Γ ss → Values ss
  | [], .nil => ()
  | _ :: _, .cons v rest => (v.get ρ, rest.get ρ)

/-- New values in front of the scope's. -/
def Values.append {Γ : Scope} : {ss : List Shape} → Values ss → Values Γ → Values (ss ++ Γ)
  | [], _, ρ => ρ
  | _ :: _, vs, ρ => (vs.1, Values.append vs.2 ρ)

/-- Entry `k` of each of several arrays. -/
def Values.entry {n : ℕ} : {as : List Shape} → Values (Shape.arrays n as) → Fin n → Values as
  | [], _, _ => ()
  | _ :: _, vs, k => (fun o => vs.1 (k, o), Values.entry vs.2 k)

/-- **The meaning of a program.** -/
noncomputable def Term.meaning : {Γ : Scope} → {r : List Shape} → Term Γ r → Values Γ → Values r
  | _, _, .ret xs, ρ => xs.get ρ
  | _, _, .op o xs body, ρ => body.meaning (Values.append (o.meaning (xs.get ρ)) ρ)
  | _, _, .loop n arrays init step body, ρ =>
    body.meaning (Values.append (Fin.foldl n (fun S k =>
      step.meaning (Values.append (Values.entry (arrays.get ρ) k) (Values.append S ρ)))
      (init.get ρ)) ρ)

end Axle
