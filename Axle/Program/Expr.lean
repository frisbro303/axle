import Axle.Term.Term
import Axle.Term.Meaning

/-! # What users write

A user program is an ordinary Lean function of traced tensors (`Axle/Program/Api.lean`); tracing it
gives an expression (`Expr`), whose meaning (`Expr.eval`) is an ordinary Mathlib value that
`simp` unfolds. `Expr.compile` turns it into a program (`Term`) that runs on XLA, with the same
meaning (`Expr.meaning_compile`). Variable names are chosen by the library, never by users. -/

namespace Axle

/-- Names of inputs and of the variables `loop` and `share` introduce. -/
inductive Name where
  | input (i : ℕ)
  | local (k : ℕ)
  deriving DecidableEq, Repr

/-- Run-time index arithmetic over loop counters. -/
inductive Idx where
  | lit (n : ℕ)
  | var (n : Name)
  | add (a b : Idx)
  | mul (a b : Idx)
  | sub (a b : Idx)

instance {n : ℕ} : OfNat Idx n := ⟨.lit n⟩
instance : Add Idx := ⟨.add⟩
instance : Mul Idx := ⟨.mul⟩
instance : Sub Idx := ⟨.sub⟩

def Idx.eval (ι : Name → ℕ) : Idx → ℕ
  | .lit n => n
  | .var n => ι n
  | .add a b => a.eval ι + b.eval ι
  | .mul a b => a.eval ι * b.eval ι
  | .sub a b => a.eval ι - b.eval ι

/-- The values of several tensors as variables in scope. -/
def Env.ofValues : {ss : List Shape} → Values ss → Env (Shape.kinds ss)
  | [], _ => ()
  | _ :: _, (v, vs) => (v, Env.ofValues vs)

mutual

/-- Traced programs. -/
inductive Expr : Shape → Type
  /-- A named value: an input, or a variable of `loop` or `share`. -/
  | arg {s : Shape} (n : Name) : Expr s
  /-- Result `k` of an operation. -/
  | op {ins outs : List Shape} (o : Op ins outs) (k : Fin outs.length) (ι : Fin o.indices → Idx)
      (args : Exprs ins) : Expr (outs.get k)
  /-- `v`, computed once and named `b` in `body`. -/
  | share {s t : Shape} (b : Name) (v : Expr t) (body : Expr s) : Expr s
  /-- From `init`, `n` times `step` (its counter and state both named `x`). -/
  | loop {s : Shape} (n : ℕ) (down : Bool) (x : Name) (init step : Expr s) : Expr s
  /-- A compiled program applied to arguments (how `gradient` returns its programs). -/
  | call {ins : List Shape} {s : Shape} (t : Term (Shape.kinds ins) [s]) (args : Exprs ins) : Expr s

/-- Several traced programs. -/
inductive Exprs : List Shape → Type
  | nil : Exprs []
  | cons {s : Shape} {ss : List Shape} (e : Expr s) (es : Exprs ss) : Exprs (s :: ss)

end

/-- Values for names: tensors (at every shape) and loop counters. -/
structure NEnv where
  val : (s : Shape) → Name → Value s
  ctr : Name → ℕ

instance : Inhabited NEnv := ⟨⟨fun _ _ _ => 0, fun _ => 0⟩⟩

/-- `ρ` with `x : s` set to `v`. -/
def NEnv.set (ρ : NEnv) (s : Shape) (x : Name) (v : Value s) : NEnv where
  val t n := if h : t = s ∧ n = x then h.1 ▸ v else ρ.val t n
  ctr := ρ.ctr

/-- `ρ` with counter `x` set to `k`. -/
def NEnv.setCtr (ρ : NEnv) (x : Name) (k : ℕ) : NEnv where
  val := ρ.val
  ctr n := if n = x then k else ρ.ctr n

/-- Result `k` of several values. -/
def Values.get : {ss : List Shape} → Values ss → (k : Fin ss.length) → Value (ss.get k)
  | _ :: _, (v, _), ⟨0, _⟩ => v
  | _ :: _, (_, vs), ⟨k + 1, h⟩ => Values.get vs ⟨k, Nat.lt_of_succ_lt_succ h⟩

mutual

/-- **What a traced program means.** -/
noncomputable def Expr.eval (ρ : NEnv) : {s : Shape} → Expr s → Value s
  | s, .arg n => ρ.val s n
  | _, .op o k ι args => (o.meaning (fun j => (ι j).eval ρ.ctr) (Exprs.eval ρ args)).get k
  | _, .share (t := t) b v body => body.eval (ρ.set t b (v.eval ρ))
  | s, .loop n down x init step =>
    iterate (fun j M => step.eval ((ρ.setCtr x (counterAt down n j)).set s x M)) n (init.eval ρ)
  | _, .call t args => (t.meaning (Env.ofValues (Exprs.eval ρ args))).1

noncomputable def Exprs.eval (ρ : NEnv) : {ss : List Shape} → Exprs ss → Values ss
  | _, .nil => ()
  | _, .cons e es => (e.eval ρ, Exprs.eval ρ es)

end

end Axle
