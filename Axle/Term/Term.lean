import Axle.Operation.Table

/-! # Programs

A program (`Term Γ r`) computes the tensors of shapes `r` from the variables in scope `Γ`. Every
intermediate result is named (one operation per step, which is also one StableHLO line), and a
variable is a position in the scope, so a program can only refer to what is in scope: there are
no names to keep apart. Loops carry several tensors and bind a counter. -/

namespace Axle

/-- What a variable stands for: a tensor of some shape, or a loop counter. -/
inductive Kind where
  | tensor (s : Shape)
  | counter
  deriving DecidableEq

/-- The variables in scope, innermost first. -/
abbrev Scope := List Kind

/-- The kinds of a list of tensors. -/
abbrev Shape.kinds (ss : List Shape) : Scope := ss.map Kind.tensor

/-- A variable of kind `k` in scope `Γ`: its position. -/
inductive Var : Scope → Kind → Type
  | here {Γ : Scope} {k : Kind} : Var (k :: Γ) k
  | there {Γ : Scope} {k k' : Kind} : Var Γ k → Var (k' :: Γ) k

/-- Run-time index arithmetic over loop counters (offsets of `slice` and `updateSlice`). -/
inductive IndexExpr (Γ : Scope) where
  | lit (n : ℕ)
  | var (v : Var Γ .counter)
  | add (a b : IndexExpr Γ)
  | mul (a b : IndexExpr Γ)
  | sub (a b : IndexExpr Γ)

/-- The tensor arguments of an operation: variables of the right shapes. -/
inductive Args (Γ : Scope) : List Shape → Type
  | nil : Args Γ []
  | cons {s : Shape} {ss : List Shape} (v : Var Γ (.tensor s)) (rest : Args Γ ss) : Args Γ (s :: ss)

/-- **Programs.** `Term Γ r`: from the variables in `Γ`, compute tensors of shapes `r`.

* `ret xs`: the result is the variables `xs`;
* `op o ι xs body`: apply operation `o` (with run-time indices `ι`) to `xs`, name its results,
  continue with `body`;
* `loop n down init step body`: starting from `init`, run `step` `n` times (its counter runs
  `0, …, n-1`, or down from `n-1`), then continue with `body` on the final state. -/
inductive Term : Scope → List Shape → Type
  | ret {Γ : Scope} {r : List Shape} (xs : Args Γ r) : Term Γ r
  | op {Γ : Scope} {ins outs r : List Shape} (o : Op ins outs) (ι : Fin o.indices → IndexExpr Γ)
      (xs : Args Γ ins) (body : Term (Shape.kinds outs ++ Γ) r) : Term Γ r
  | loop {Γ : Scope} {ss r : List Shape} (n : ℕ) (down : Bool) (init : Args Γ ss)
      (step : Term (.counter :: Shape.kinds ss ++ Γ) ss) (body : Term (Shape.kinds ss ++ Γ) r) :
      Term Γ r

end Axle
