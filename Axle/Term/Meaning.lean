import Axle.Term.Term

/-! # What a program means

The exact result of a program, given exact values for the variables in scope: a function of
Mathlib values. This is the math that users prove things about, and what the StableHLO it
becomes must compute. -/

namespace Axle

/-- Values for the variables in scope. -/
def Env : Scope → Type
  | [] => Unit
  | .tensor s :: Γ => Value s × Env Γ
  | .counter :: Γ => ℕ × Env Γ

/-- The value of a variable. -/
def Var.get : {Γ : Scope} → {k : Kind} → Var Γ k → Env Γ →
    (match k with | .tensor s => Value s | .counter => ℕ)
  | .tensor _ :: _, _, .here, ρ => ρ.1
  | .counter :: _, _, .here, ρ => ρ.1
  | .tensor _ :: _, _, .there v, ρ => v.get ρ.2
  | .counter :: _, _, .there v, ρ => v.get ρ.2

/-- The value of an index expression. -/
def IndexExpr.eval {Γ : Scope} (ρ : Env Γ) : IndexExpr Γ → ℕ
  | .lit n => n
  | .var v => v.get ρ
  | .add a b => a.eval ρ + b.eval ρ
  | .mul a b => a.eval ρ * b.eval ρ
  | .sub a b => a.eval ρ - b.eval ρ

/-- The values of arguments. -/
def Args.get {Γ : Scope} (ρ : Env Γ) : {ss : List Shape} → Args Γ ss → Values ss
  | [], .nil => ()
  | _ :: _, .cons v rest => (v.get ρ, rest.get ρ)

/-- Put new tensors in front of the scope. -/
def Env.push {Γ : Scope} : {ss : List Shape} → Values ss → Env Γ → Env (Shape.kinds ss ++ Γ)
  | [], _, ρ => ρ
  | _ :: _, (v, vs), ρ => (v, Env.push vs ρ)

/-- A loop counter's value at step `j` of `n`: `j`, or `n - 1 - j` counting down. -/
def counterAt (down : Bool) (n j : ℕ) : ℕ := if down then n - 1 - j else j

/-- `f` applied `n` times, step `j` seeing `j`. -/
def iterate {α : Type} (f : ℕ → α → α) : ℕ → α → α
  | 0, a => a
  | k + 1, a => f k (iterate f k a)

/-- **The meaning of a program.** -/
noncomputable def Term.meaning : {Γ : Scope} → {r : List Shape} → Term Γ r → Env Γ → Values r
  | _, _, .ret xs, ρ => xs.get ρ
  | _, _, .op o ι xs body, ρ =>
    body.meaning (Env.push (o.meaning (fun j => (ι j).eval ρ) (xs.get ρ)) ρ)
  | _, _, .loop n down init step body, ρ =>
    body.meaning (Env.push (iterate (fun j S => step.meaning ((counterAt down n j, Env.push S ρ) :
      Env (.counter :: Shape.kinds _ ++ _))) n (init.get ρ)) ρ)

end Axle
