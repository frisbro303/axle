import Axle.Trace.Value
import Axle.Trace.Grad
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

/-- **`f` is faithful**: traced, it computes `f` on exact values. It holds by `rfl` for every program
written against `ArrayOps` (`Value` and `Expr.eval` give each operation the same meaning), and
`jit` checks it for each program it runs. -/
def Faithful {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape}
    [Traceable (F Tracer) ins out] (f : ∀ {A : Shape → Type} [ArrayOps A], F A) : Prop :=
  ∃ g : ValueFn ins (Value out), meaning (f (A := Tracer)) = g ∧ HEq g (f (A := Value))

/-- **Run a program on XLA**, `jit f A B …` for a program `f`: in the float type of the tensors
`A B …` (compiled once per program and float type, then cached). Lean checks, when `jit` is
used, that the program is `Faithful`, so what runs is proven to compute `f` on exact values
(`jit_computes`). -/
def jitOf {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape} [Traceable (F Tracer) ins out]
    {ft : FloatType} [RunsIn ft] {G : Type} [Curry ft ins (IO (Tensor out ft)) G]
    (f : ∀ {A : Shape → Type} [ArrayOps A], F A)
    (_faithful : Faithful @f := by exact ⟨_, rfl, HEq.rfl⟩) : G :=
  let text := (compileFn ft (f (A := Tracer))).map (·.toModule)
  Curry.curry (ft := ft) (ins := ins) fun xs => do
    match text with
    | some text => return (← StableHLO.Prog.run.runModule (r := [out]) ft text xs).1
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

/-- **What `jit f` runs computes `f` on exact values.** For a faithful program (every program
`jit` accepts), the StableHLO it compiles to computes `f` at `A := Value`, on every input. -/
theorem jit_computes {F : (Shape → Type) → Type} {ins : List Shape} {out : Shape}
    [Traceable (F Tracer) ins out] (ft : FloatType) (f : ∀ {A : Shape → Type} [ArrayOps A], F A)
    (hf : Faithful @f) {p : Prog (ins.map (ty ft)) [ty ft out]}
    (h : compileFn ft (f (A := Tracer)) = some p) :
    ∃ g : ValueFn ins (Value out), HEq g (f (A := Value)) ∧
      ∀ xs, p.meaning (toVals ft xs) = Vals.single (ValueFn.uncurry ins g xs) := by
  obtain ⟨g, hg, hfg⟩ := hf
  exact ⟨g, hfg, fun xs => compileFn_computes ft f g hg h xs⟩

end Axle
