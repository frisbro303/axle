import Axle.Trusted.Semantics.Meaning

/-! # Trusted: what XLA computes

Everything between a user's function and the StableHLO program it compiles to is proven by Lean's
kernel. What remains is what XLA does with that program, and Lean cannot prove anything about it:
XLA is a compiled program running on hardware, outside Lean's logic. So Axle assumes it, and the
assumption is not an axiom but a hypothesis, `XlaComputes`, which the theorems about what runs take
as an argument. Nothing in Axle depends on an axiom of its own, and if the hypothesis were false,
only the theorems that assume it would say nothing; Lean itself would stay consistent.

`exec p` names what XLA computes running the module Axle prints for `p`. `XlaComputes` says it is
the program's meaning (`Prog.meaning`): each operation computes its primitive (`Op.meaning`), in order, and each loop
runs step by step. Each primitive is the specification's description of its operation, read over
the real numbers, and is reviewed against its section (`Op.meaning`). The hypothesis is tested:
`Tests/Run.lean` runs every primitive on XLA and checks the result, and `Tests/Differential.lean`
compares XLA with a floating-point evaluator of each primitive on many generated inputs.

The hypothesis assumes that every operation is exact: floats are real numbers, and no result is
rounded. That is an idealization, not a description. XLA computes in `f32` or `f64` and rounds the
result of each operation, so read literally the hypothesis is false for floats: in `f32`, `10⁸ + 1`
is `10⁸`. What it gives is that XLA runs the right computation, the function's primitives in the
function's arrangement. How far rounding moves the result is not covered.

`exec` is about Axle's typed programs, not their text. That the printer prints each operation as its
docstring says is part of the trusted base (`Axle/Trusted/Print.lean`), checked by review and golden
tests, and so is that the runtime (`Axle/Trusted/Runtime/`) hands buffers to XLA and back unchanged,
so that `Program.run` returns what `exec` computes.

What is trusted: that `exec` is what XLA computes running the module Axle prints, so that
`XlaComputes` is the claim that XLA computes the specification's primitives. -/

namespace Axle.StableHLO

instance (t : TensorType) : Nonempty t.Val := ⟨fun _ => t.elem.zero⟩

theorem Vals.nonempty : (ts : List TensorType) → Nonempty (Vals ts)
  | [] => ⟨()⟩
  | t :: ts => ⟨(fun _ => t.elem.zero, Classical.choice (Vals.nonempty ts))⟩

instance (ts : List TensorType) : Nonempty (Vals ts) := Vals.nonempty ts

/-- What XLA computes, running the module Axle prints for `p` (`Prog.toModule`), as `Program.run`
does, on inputs of types `ins`, as results of types `out`, on exact values. -/
noncomputable opaque exec {ins out : List TensorType} (p : Prog ins out) : Vals ins → Vals out

/-- **XLA computes the primitives.** Running the module Axle prints for any program, XLA computes
each operation's primitive (`Op.meaning`), in order, each loop step by step, and returns the
results, on exact values. This is the one assumption of Axle, taken as a hypothesis by the theorems
about what runs. -/
def XlaComputes : Prop :=
  ∀ {ins out : List TensorType} (p : Prog ins out), exec p = p.meaning

end Axle.StableHLO
