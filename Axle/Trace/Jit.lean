import Axle.Trace.Value
import Axle.Trusted.Runtime.PJRT

/-! # Running programs

`jit f` compiles `f` to StableHLO, proven to compute `meaning f` (`compileFn_meaning`), and runs it
on XLA through PJRT (trusted). Tensors are `f32` by default; with `f64` tensors the program
computes in `f64`. `stablehlo f` is the StableHLO module `jit` runs. -/

namespace Axle

open StableHLO

/-- Functions of tensors of shapes `ins`, taking them one by one: `G` is
`Tensor s₀ ft → Tensor s₁ ft → … → R`. -/
class Curry (ft : FloatType) (ins : List Shape) (R : Type) (G : outParam Type) where
  /-- The function taking its tensors one by one. -/
  curry : (Tensors ft ins → R) → G

instance {ft : FloatType} {R : Type} : Curry ft [] R R := ⟨fun f => f ()⟩

instance {ft : FloatType} {s : Shape} {ss : List Shape} {R G : Type} [Curry ft ss R G] :
    Curry ft (s :: ss) R (Tensor s ft → G) :=
  ⟨fun f t => Curry.curry (ins := ss) fun ts => f (t, ts)⟩

/-- The float types programs run in. `f32` is the default: it is chosen when nothing else fixes
the float type. -/
class RunsIn (ft : FloatType) : Prop

@[default_instance] instance : RunsIn .f32 := ⟨⟩
instance : RunsIn .f64 := ⟨⟩

/-- **The StableHLO module** of a program, computing in `ft` (`stablehlo f` for a program `f`). -/
def stablehloOf {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape}
    [Traceable (F Tracer) ins out] {ft : FloatType} [RunsIn ft]
    (f : ∀ {A : Shape → Type} [ArrayOps A], F A) : String :=
  match compileFn ft (f (A := Tracer)) with
  | some p => p.toModule
  | none => "axle: the program reads a name it never bound"

/-- **Run a program on XLA**, `jit f A B …` for a program `f`: in the float type of the tensors
`A B …` (compiled once per program and float type, then cached). -/
def jitOf {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape} [Traceable (F Tracer) ins out]
    {ft : FloatType} [RunsIn ft] {G : Type} [Curry ft ins (IO (Tensor out ft)) G]
    (f : ∀ {A : Shape → Type} [ArrayOps A], F A) : G :=
  Curry.curry (ft := ft) (ins := ins) fun xs => do
    match compileFn ft (f (A := Tracer)) with
    | some p => return (← p.run (r := [out]) ft xs).1
    | none => throw (IO.userError "axle: the program reads a name it never bound")

/-- `jit f A B …`: run the program `f` on XLA (`jitOf`). `jit (ft := .f64) f A B …` computes in
`f64`. -/
syntax:max "jit " ("(" &"ft" " := " term ")")? ident : term

/-- `stablehlo f`: the StableHLO module of the program `f` (`stablehloOf`), and
`stablehlo (ft := .f64) f` in `f64`. -/
syntax:max "stablehlo " ("(" &"ft" " := " term ")")? ident : term

set_option hygiene false in
macro_rules
  | `(jit $f:ident) => `(jitOf @$f)
  | `(jit (ft := $t) $f:ident) => `(jitOf (ft := $t) @$f)
  | `(stablehlo $f:ident) => `(stablehloOf @$f)
  | `(stablehlo (ft := $t) $f:ident) => `(stablehloOf (ft := $t) @$f)

/-- **What runs is the program, on exact values.** For a program `f`, the StableHLO that `jit f`
runs computes `f` on exact values (`g`, which is `f` at `A := Value`; `hg` holds by `rfl`). -/
theorem compileFn_computes {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape}
    [Traceable (F Tracer) ins out] (ft : FloatType) (f : ∀ {A : Shape → Type} [ArrayOps A], F A)
    (g : ValueFn ins (Value out)) (hg : meaning (f (A := Tracer)) = g)
    {p : Prog (ins.map (ty ft)) [ty ft out]} (h : compileFn ft (f (A := Tracer)) = some p)
    (xs : Values ins) : p.meaning (toVals ft xs) = Vals.single (ValueFn.uncurry ins g xs) := by
  rw [← hg, meaning, ValueFn.uncurry_curry]
  exact compileFn_meaning ft _ h xs

end Axle
