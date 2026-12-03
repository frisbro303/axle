import Axle.Program.Kinds
import Axle.Program.Tensor
import Axle.Trusted.Axioms

/-! # Programs

A program has inputs of shapes `ins`, which are the variables in scope of its body, the first
innermost, and results of shapes `outs`. `Program.meaning` is the function of real tensors it computes, and
`Program.compile` the StableHLO program it compiles to, which computes the same
(`Program.compile_meaning`). `Program.run` runs that StableHLO on XLA, through PJRT. What it returns
is `Program.xla`, and `Program.xla_eq` proves that is the program's meaning, from Axle's one
assumption, `StableHLO.xla_computes`. -/

namespace Axle

open StableHLO

/-- **A program**, with inputs of shapes `ins` and results of shapes `outs`. -/
structure Program (ins outs : List Shape) where
  /-- The body computing the results, with the inputs in scope. -/
  body : Body (ins.map .tensor) outs

/-- A program with one result, computed by the expression `e`. -/
def Program.one {ins : List Shape} {out : Shape} (e : Expr (ins.map .tensor) out) : Program ins [out] :=
  ⟨e⟩

/-! ## Meaning -/

/-- The inputs, given the values `vs`. -/
def inputEnv : (ins : List Shape) → Values ins → Env (ins.map .tensor)
  | [], _ => ()
  | _ :: ins, vs => (vs.1, inputEnv ins vs.2)

/-- Functions of values of shapes `ins`, taking them one by one. -/
@[reducible] def ValueFn : List Shape → Type → Type
  | [], R => R
  | s :: ss, R => Value s → ValueFn ss R

/-- A function of several values, taking them one by one. -/
def ValueFn.curry {R : Type} : (ins : List Shape) → (Values ins → R) → ValueFn ins R
  | [], f => f ()
  | _ :: ss, f => fun v => ValueFn.curry ss fun vs => f (v, vs)

/-- A function of several values, taking them all at once. -/
def ValueFn.uncurry {R : Type} : (ins : List Shape) → ValueFn ins R → Values ins → R
  | [], f, _ => f
  | _ :: ss, f, vs => ValueFn.uncurry ss (f vs.1) vs.2

theorem ValueFn.curry_uncurry {R : Type} : (ins : List Shape) → (f : ValueFn ins R) →
    ValueFn.curry ins (ValueFn.uncurry ins f) = f
  | [], _ => rfl
  | _ :: ss, f => funext fun v => ValueFn.curry_uncurry ss (f v)

theorem ValueFn.uncurry_curry {R : Type} : (ins : List Shape) → (g : Values ins → R) →
    (xs : Values ins) → ValueFn.uncurry ins (ValueFn.curry ins g) xs = g xs
  | [], _, _ => rfl
  | _ :: ss, g, xs => ValueFn.uncurry_curry ss (fun vs => g (xs.1, vs)) xs.2

/-- **What a program means**, the function of real tensors it computes, taking its inputs one by
one. -/
noncomputable def Program.meaning {ins outs : List Shape} (P : Program ins outs) :
    ValueFn ins (Values outs) :=
  ValueFn.curry ins fun xs => P.body.eval (inputEnv ins xs)

/-! ## Compiling -/

/-- Where the inputs are, as StableHLO variables: in the same order. -/
def inputVars (ft : FloatType) : (ins : List Shape) → VarMap ft (ins.map .tensor) (ins.map (ty ft))
  | [], _, x => nomatch x
  | s :: ins, _, x => VarMap.cons (k := .tensor s) .here (fun y => .there (inputVars ft ins y)) x

/-- **The StableHLO program** `P` compiles to, computing in `ft`, or `none` if `P` has a loop of `2³¹`
steps or more. `Program.compile_isSome` proves it compiles otherwise (`Program.Bound`), and `@[jit]`
proves that for every program it builds (`f.compiles`). -/
def Program.compile {ins outs : List Shape} (ft : FloatType) (P : Program ins outs) :
    Option (Prog (ins.map (ty ft)) (outs.map (ty ft))) :=
  P.body.compile ft _ (inputVars ft ins)

/-- **`P` compiles** when every loop has fewer than `2³¹` steps. -/
def Program.Bound {ins outs : List Shape} (P : Program ins outs) : Bool :=
  P.body.Bound

/-- **Bound programs compile**, in every float type. -/
theorem Program.compile_isSome {ins outs : List Shape} (P : Program ins outs)
    (h : P.Bound) (ft : FloatType) : (P.compile ft).isSome :=
  Body.compile_isSome P.body _ _ h

theorem inputVars_agrees (ft : FloatType) : (ins : List Shape) → (xs : Values ins) →
    VarMap.Agrees (inputVars ft ins) (inputEnv ins xs) (toVals ft xs)
  | [], _ => fun x => nomatch x
  | _ :: ins, xs => VarMap.Agrees.cons
      (VarMap.Agrees.rename (inputVars_agrees ft ins xs.2) (f := fun w => Var.there w)
        (ρ' := toVals ft (ss := _ :: ins) xs) (fun _ => rfl)) rfl

/-- **What runs is what the program means.** The StableHLO program `P` compiles to, the one
`P.run` runs, computes `P.meaning` on every input. -/
theorem Program.compile_meaning {ins outs : List Shape} (ft : FloatType)
    (P : Program ins outs) {p : Prog (ins.map (ty ft)) (outs.map (ty ft))} (h : P.compile ft = some p)
    (xs : Values ins) : p.meaning (toVals ft xs) = toVals ft (ValueFn.uncurry ins P.meaning xs) := by
  rw [Program.meaning, ValueFn.uncurry_curry]
  exact Body.compile_spec P.body _ _ (inputEnv ins xs) _ (inputVars_agrees ft ins xs) h

namespace StableHLO

/-! ## What follows from Axle's axioms -/

/-- Every operation, as Axle prints it, computes its meaning. -/
theorem spec_op_meaning : {ins : List TensorType} → {t : TensorType} → (o : Op ins t) →
    spec.op o = o.meaning
  | _, _, .constant t c => spec_constant t c
  | _, _, .iota s dim => spec_iota s dim
  | _, _, .unary .negate ft s => spec_negate ft s
  | _, _, .unary .abs ft s => spec_abs ft s
  | _, _, .unary .sqrt ft s => spec_sqrt ft s
  | _, _, .unary .exponential ft s => spec_exponential ft s
  | _, _, .unary .sign ft s => spec_sign ft s
  | _, _, .binary .add ft s => spec_add ft s
  | _, _, .binary .subtract ft s => spec_subtract ft s
  | _, _, .binary .multiply ft s => spec_multiply ft s
  | _, _, .binary .divide ft s => spec_divide ft s
  | _, _, .compare .eq t => spec_compare_eq t
  | _, _, .select t => spec_select t
  | _, _, .broadcast e s t => spec_broadcast e s t
  | _, _, .dotGeneral ft b m k n lt rt => spec_dotGeneral ft b m k n lt rt
  | _, _, .transpose e b s t => spec_transpose e b s t
  | _, _, .dynamicSlice e n s => spec_dynamicSlice e n s
  | _, _, .reshape t s h => spec_reshape t s h

/-- **XLA computes what a program means.** Running the StableHLO Axle prints for a program computes,
on exact values, the program's meaning. -/
theorem xla_computes {ins out : List TensorType} (p : Prog ins out) :
    exec p = p.meaning := by
  rw [xla_implements_spec, spec_module, ← Prog.meaningWith_meaning]
  congr
  funext _ _ o
  exact spec_op_meaning o

/-- **XLA computes what a program means**, from the axioms about the operations it has. -/
theorem xla_computes_of {ins out : List TensorType} (p : Prog ins out) (h : p.MeetsSpec) :
    exec p = p.meaning := by
  rw [xla_implements_spec, spec_module, Prog.meaningWith_meetsSpec p h]

end StableHLO

/-! ## What XLA computes -/

/-- **What `P.run` returns**, on exact values, when it returns. That is what XLA computes
(`StableHLO.exec`) running the StableHLO `P` compiles to, in `ft`. If `P` does not compile, `P.run`
fails instead of returning, and this is `P.meaning`. -/
noncomputable def Program.xla {ins outs : List Shape} (ft : FloatType)
    (P : Program ins outs) : ValueFn ins (Values outs) :=
  ValueFn.curry ins fun xs =>
    match P.compile ft with
    | some p => ofVals ft (StableHLO.exec p (toVals ft xs))
    | none => ValueFn.uncurry ins P.meaning xs

/-- **What runs computes the program.** What `P.run` returns, when it returns, is `P.meaning`. This
follows from `StableHLO.xla_computes`, which rests on Axle's axioms, that XLA computes the meaning of
the StableHLO Axle prints. -/
theorem Program.xla_eq {ins outs : List Shape} (ft : FloatType) (P : Program ins outs) :
    P.xla ft = P.meaning := by
  rw [← ValueFn.curry_uncurry ins P.meaning, Program.xla]
  congr 1
  funext xs
  split
  · next p h =>
    rw [StableHLO.xla_computes, Program.compile_meaning ft P h xs, ofVals_toVals]
  · rfl

/-- The operations of the StableHLO a program compiles to compute their meanings, if its kinds
are `OK`. -/
theorem Program.compile_meetsSpec {ins outs : List Shape} {ft : FloatType}
    (P : Program ins outs) (h : AxiomsHold P.body.kinds)
    {p : Prog (ins.map (ty ft)) (outs.map (ty ft))} (hp : P.compile ft = some p) : p.MeetsSpec :=
  Body.compile_meetsSpec P.body _ _ h hp

/-- **What runs computes the program**, from the axioms about the kinds of operation it compiles to:
what `P.run` returns is `P.meaning`. `@[jit]` proves `f.run_spec` this way, so that
`#print axioms f.run_spec` lists only the axioms `f` needs. -/
theorem Program.xla_eq_kinds {ins outs : List Shape} (ft : FloatType) (P : Program ins outs)
    (h : AxiomsHold P.body.kinds) : P.xla ft = P.meaning := by
  rw [← ValueFn.curry_uncurry ins P.meaning, Program.xla]
  congr 1
  funext xs
  split
  · next p hp =>
    rw [StableHLO.xla_computes_of p (P.compile_meetsSpec h hp), Program.compile_meaning ft P hp xs,
      ofVals_toVals]
  · rfl

/-- **What `@[jit]` checks of a program by evaluating it once**: that it compiles (`Bound`), and
that each of its operations is of one of the kinds `ks`. The kernel checks it in `f.certified`, and
`f.compiles` and `f.run_spec` follow from it. -/
def Program.Certified {ins outs : List Shape} (ks : List OpKind) (P : Program ins outs) : Bool :=
  P.Bound && P.body.kinds.all ks.contains

theorem Program.Certified.bound {ins outs : List Shape} {ks : List OpKind} {P : Program ins outs}
    (h : P.Certified ks = true) : P.Bound = true := by
  simp only [Program.Certified, Bool.and_eq_true] at h
  exact h.1

theorem Program.Certified.axiomsHold {ins outs : List Shape} {ks : List OpKind} {P : Program ins outs}
    (hk : AxiomsHold ks) (h : P.Certified ks = true) : AxiomsHold P.body.kinds := by
  simp only [Program.Certified, Bool.and_eq_true] at h
  exact AxiomsHold.of_all hk h.2

/-! ## Running -/

/-- Functions of tensors of shapes `ins`, taking them one by one: `G` is
`Tensor s₀ ft → Tensor s₁ ft → … → R`. -/
class Curry (ft : FloatType) (ins : List Shape) (R : Type) (G : outParam Type) where
  /-- The function taking its tensors one by one. -/
  curry : (Tensors ft ins → R) → G

instance {ft : FloatType} {R : Type} : Curry ft [] R R := ⟨fun f => f ()⟩

instance {ft : FloatType} {s : Shape} {ss : List Shape} {R G : Type} [Curry ft ss R G] :
    Curry ft (s :: ss) R (Tensor s ft → G) :=
  ⟨fun f t => Curry.curry (ins := ss) fun ts => f (t, ts)⟩

/-- The float types programs run in. `f32` is the default, chosen when nothing else fixes the float
type. -/
class RunsIn (ft : FloatType) : Prop

@[default_instance] instance : RunsIn .f32 := ⟨⟩
instance : RunsIn .f64 := ⟨⟩

/-- The results of a program, `Tensors ft outs`, as what `run` returns: one tensor for one result,
and a tuple of tensors for several. -/
class Results (ft : FloatType) (outs : List Shape) (R : outParam Type) where
  /-- The results, as `R`. -/
  ofTensors : Tensors ft outs → R

instance {ft : FloatType} {s : Shape} : Results ft [s] (Tensor s ft) := ⟨fun ts => ts.1⟩

instance {ft : FloatType} {s s' : Shape} {ss : List Shape} {R : Type} [Results ft (s' :: ss) R] :
    Results ft (s :: s' :: ss) (Tensor s ft × R) := ⟨fun ts => (ts.1, Results.ofTensors ts.2)⟩

/-- The StableHLO module of `P`, computing in `ft`: `Program.compile`, printed, or `none` if it
does not compile. -/
def Program.module {ins outs : List Shape} (ft : FloatType) (P : Program ins outs) : Option String :=
  (P.compile ft).map (·.toModule)

/-- **Run the printed module `text` of `P` on XLA** (`P.module`), in the float type of its tensors,
returning one tensor for one result and a tuple for several. XLA compiles it once and caches it. `P`
gives only the types of its inputs and results. -/
def Program.runModule {ins outs : List Shape} {ft : FloatType} [RunsIn ft] {R G : Type}
    [Results ft outs R] [Curry ft ins (IO R) G] (_P : Program ins outs) (text : Option String) : G :=
  Curry.curry (ft := ft) (ins := ins) fun xs => do
    match text with
    | some text =>
      return Results.ofTensors (← StableHLO.Prog.run.runModule (r := outs) ft text xs)
    | none => throw (IO.userError "axle: the program does not compile: it has a loop of 2^31 steps or more")

/-- **Run a program on XLA**, in the float type of its tensors (`f32` by default), returning one
tensor for one result and a tuple for several. It runs the StableHLO the program compiles to
(`Program.compile_meaning`), compiled by XLA once and cached. -/
def Program.run {ins outs : List Shape} {ft : FloatType} [RunsIn ft] {R G : Type}
    [Results ft outs R] [Curry ft ins (IO R) G] (P : Program ins outs) : G :=
  P.runModule (ft := ft) (P.module ft)

/-- The modules of a program in each float type, printed once: what `@[jit]` keeps for `f.run`,
so that a call does not print the module again. -/
structure Modules where
  /-- The module computing in `f32`. -/
  f32 : Option String
  /-- The module computing in `f64`. -/
  f64 : Option String

/-- The module computing in `ft`. -/
def Modules.get (m : Modules) : FloatType → Option String
  | .f32 => m.f32
  | .f64 => m.f64

/-- The modules of `P`, in each float type. -/
def Program.modules {ins outs : List Shape} (P : Program ins outs) : Modules :=
  ⟨P.module .f32, P.module .f64⟩

/-- **Running the module kept for `ft` is `P.run`.** -/
theorem Program.runModule_modules {ins outs : List Shape} {ft : FloatType} [RunsIn ft] {R G : Type}
    [Results ft outs R] [Curry ft ins (IO R) G] (P : Program ins outs) :
    P.runModule (ft := ft) (G := G) (P.modules.get ft) = Program.run (ft := ft) (G := G) P := by
  cases ft <;> rfl

/-- The StableHLO module `P.run` runs, in `ft`. -/
def Program.stablehlo {ins outs : List Shape} {ft : FloatType} [RunsIn ft]
    (P : Program ins outs) : String :=
  match P.compile ft with
  | some p => p.toModule
  | none => "axle: the program does not compile: it has a loop of 2^31 steps or more"

end Axle
