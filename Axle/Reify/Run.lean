import Axle.Reify.View
import Axle.Trace.Jit

/-! # Running reified functions

The reifier turns a Mathlib function `f` into a traced program `tf` and proves that `tf`, on
exact values, is `f` (`meaning_eq`). `jitReified` runs `tf` on XLA; the proof is its argument, so
what runs is proven to compute `f` (`jitReified_computes`). -/

namespace Axle

open StableHLO

namespace Reify

/-- From the reifier's proof, for each input `xs`, that the traced program's value viewed as
Mathlib's types is `B xs`: the traced program means `B`. -/
theorem meaning_eq {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (tf : F)
    (B : Values ins → View out)
    (h : ∀ xs, ((trace tf).eval (inputEnv ins 0 xs)).view = B xs) :
    meaning tf = ValueFn.curry ins fun xs => Value.ofView (B xs) := by
  unfold meaning
  congr 1
  funext xs
  rw [← h, Value.ofView_view]
  rfl

end Reify

/-- **Run a reified function on XLA**: the traced program `tf`, with the statement `spec`
(`meaning tf = g` for the function `g` it was reified from) and its proof. The statement is a
proposition, so the function itself, which is over the real numbers, is not needed to run. -/
def jitReified {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    {ft : FloatType} [RunsIn ft] {G : Type} [Curry ft ins (IO (Tensor out ft)) G]
    (tf : F) (spec : Prop) (_h : spec) : G :=
  let text := (compileFn ft tf).map (·.toModule)
  Curry.curry (ft := ft) (ins := ins) fun xs => do
    match text with
    | some text => return (← StableHLO.Prog.run.runModule (r := [out]) ft text xs).1
    | none => throw (IO.userError "axle: the program reads a name it never bound")

/-- The StableHLO module of a reified function. -/
def stablehloReified {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    {ft : FloatType} [RunsIn ft] (tf : F) (spec : Prop) (_h : spec) : String :=
  match compileFn ft tf with
  | some p => p.toModule
  | none => "axle: the program reads a name it never bound"

/-- **What a reified function runs computes it.** The StableHLO compiled from `tf` computes `g`,
the Mathlib function viewed on exact values. -/
theorem jitReified_computes {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (ft : FloatType) (tf : F) (g : ValueFn ins (Value out)) (h : meaning tf = g)
    {p : Prog (ins.map (ty ft)) [ty ft out]} (hp : compileFn ft tf = some p) (xs : Values ins) :
    p.meaning (toVals ft xs) = Vals.single (ValueFn.uncurry ins g xs) := by
  rw [← h, meaning, ValueFn.uncurry_curry]
  exact compileFn_meaning ft _ hp xs

end Axle
