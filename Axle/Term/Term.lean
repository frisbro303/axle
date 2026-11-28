import Axle.StableHLO.Meaning

/-! # Programs

A program (`Term Γ r`) computes tensors of shapes `r` from the tensors in scope, whose shapes are
`Γ`. Every intermediate result is named (one operation per step, which is also one StableHLO line),
and a variable is a position in the scope, so a program can only refer to what is in scope. -/

namespace Axle

/-- The shapes of the tensors in scope, innermost first. -/
abbrev Scope := List Shape

/-- A variable of shape `s` in scope `Γ`: its position. -/
inductive Var : Scope → Shape → Type
  /-- The innermost tensor in scope. -/
  | here {Γ : Scope} {s : Shape} : Var (s :: Γ) s
  /-- A variable of the rest of the scope. -/
  | there {Γ : Scope} {s t : Shape} : Var Γ s → Var (t :: Γ) s

/-- The arguments of an operation: variables of the right shapes. -/
inductive Args (Γ : Scope) : List Shape → Type
  /-- No arguments. -/
  | nil : Args Γ []
  /-- One more argument, `v`, in front of `rest`. -/
  | cons {s : Shape} {ss : List Shape} (v : Var Γ s) (rest : Args Γ ss) : Args Γ (s :: ss)

/-- Arrays of `n` entries, of shapes `as`. -/
abbrev Shape.arrays (n : ℕ) (as : List Shape) : List Shape := as.map (n :: ·)

/-- **Programs.** `Term Γ r`: from the tensors in scope `Γ`, compute tensors of shapes `r`. -/
inductive Term : Scope → List Shape → Type
  /-- The result is the variables `xs`. -/
  | ret {Γ : Scope} {r : List Shape} (xs : Args Γ r) : Term Γ r
  /-- Apply `o` to `xs`; its results are new variables in `body`. -/
  | op {Γ : Scope} {ins outs r : List Shape} (o : Op ins outs) (xs : Args Γ ins)
      (body : Term (outs ++ Γ) r) : Term Γ r
  /-- `n` steps from the state `init`. Step `k` sees entry `k` of each array of `arrays`, then the
  state; `body` sees the final state. -/
  | loop {Γ : Scope} {as ss r : List Shape} (n : ℕ) (arrays : Args Γ (Shape.arrays n as))
      (init : Args Γ ss) (step : Term (as ++ (ss ++ Γ)) ss) (body : Term (ss ++ Γ) r) : Term Γ r

end Axle
