import Axle.Program.Correct
import Axle.Trusted.Runtime.PJRT
import Axle.Trusted.Axioms

/-! # Programs

A program has inputs of shapes `ins`, which its expression reads as `input 0`, `input 1`, …, and a
result of shape `out`. `Program.meaning` is the function of real tensors it computes, and
`Program.compile` the StableHLO program it compiles to, which computes the same
(`Program.compile_meaning`). `Program.run` runs that StableHLO on XLA, through PJRT. What it returns
is `Program.xla`, and `Program.xla_eq` proves that is the program's meaning, from Axle's one
assumption, `StableHLO.xla_computes`. -/

namespace Axle

open StableHLO

/-- **A program**, with inputs of shapes `ins` and a result of shape `out`. -/
structure Program (ins : List Shape) (out : Shape) where
  /-- The expression for the result, which reads the inputs as `input 0`, `input 1`, …. -/
  body : Expr out

/-! ## Meaning -/

/-- The inputs `i, i+1, …` named with the values `vs`. -/
noncomputable def inputEnv : (ins : List Shape) → ℕ → Values ins → NEnv
  | [], _, _ => default
  | s :: ins, i, vs => (inputEnv ins (i + 1) vs.2).set s (.input i) vs.1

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
noncomputable def Program.meaning {ins : List Shape} {out : Shape} (P : Program ins out) :
    ValueFn ins (Value out) :=
  ValueFn.curry ins fun xs => P.body.eval (inputEnv ins 0 xs)

/-! ## Compiling -/

/-- The names of inputs `i, i+1, …` in scope. -/
def inputNames (ft : FloatType) : (ins : List Shape) → ℕ → NameMap ft (ins.map (ty ft))
  | [], _ => []
  | s :: ins, i =>
    (.input i, ⟨.tensor s, .here⟩) :: (inputNames ft ins (i + 1)).rename (fun v => .there v)

/-- **The StableHLO program** `P` compiles to, computing in `ft`, or `none` if `P` reads a name it
never bound or has a loop of `2³¹` steps or more. `Program.compile_isSome` proves it compiles
otherwise (`Program.Bound`), and `@[jit]` proves that for every program it builds (`f.compiles`). -/
def Program.compile {ins : List Shape} {out : Shape} (ft : FloatType) (P : Program ins out) :
    Option (Prog (ins.map (ty ft)) [ty ft out]) :=
  P.body.compile ft _ (inputNames ft ins 0) fun _ _ v => some (.ret (.cons v .nil))

/-- The names of inputs `i, i+1, …`, as tensors of shapes `ins`. -/
def inputBindings : (ins : List Shape) → ℕ → List Binding
  | [], _ => []
  | s :: ins, i => (.input i, .tensor s) :: inputBindings ins (i + 1)

/-- **`P` compiles** when every name it reads is bound, an input or a variable of `share` or `loop`
in scope, and every loop has fewer than `2³¹` steps. -/
def Program.Bound {ins : List Shape} {out : Shape} (P : Program ins out) : Bool :=
  P.body.Bound (inputBindings ins 0)

theorem inputNames_keys (ft : FloatType) : (ins : List Shape) → (i : ℕ) →
    (inputNames ft ins i).keys = inputBindings ins i
  | [], _ => rfl
  | s :: ins, i => by
    rw [inputNames, NameMap.keys_cons, NameMap.keys_rename, inputNames_keys ft ins (i + 1)]
    rfl

/-- **Bound programs compile**, in every float type. -/
theorem Program.compile_isSome {ins : List Shape} {out : Shape} (P : Program ins out)
    (h : P.Bound) (ft : FloatType) : (P.compile ft).isSome :=
  Expr.compile_isSome P.body _ _ _
    ((NameMap.covers_iff _ _).2 fun b hb => by rwa [inputNames_keys]) h fun _ _ _ => rfl

/-- Values of tensors, as StableHLO values. -/
def toVals (ft : FloatType) : {ss : List Shape} → Values ss → Vals (ss.map (ty ft))
  | [], _ => ()
  | _ :: _, vs => Vals.cons vs.1 (toVals ft vs.2)

theorem inputNames_names (ft : FloatType) : (ins : List Shape) → (i : ℕ) →
    ∀ e ∈ inputNames ft ins i, ∃ j, i ≤ j ∧ e.1 = .input j
  | [], _, _, he => by simp [inputNames] at he
  | s :: ins, i, e, he => by
    simp only [inputNames, List.mem_cons, NameMap.rename, List.mem_map] at he
    rcases he with rfl | ⟨e', he', rfl⟩
    · exact ⟨i, le_rfl, rfl⟩
    · obtain ⟨j, hj, h⟩ := inputNames_names ft ins (i + 1) e' he'
      exact ⟨j, by omega, h⟩

theorem inputNames_consistent (ft : FloatType) : (ins : List Shape) → (i : ℕ) → (xs : Values ins) →
    (inputNames ft ins i).Consistent (inputEnv ins i xs) (toVals ft xs)
  | [], _, _ => fun _ he => by simp [inputNames] at he
  | s :: ins, i, xs => by
    intro e he
    simp only [inputNames, List.mem_cons] at he
    rcases he with rfl | he
    · show xs.1 = ((inputEnv ins (i + 1) xs.2).set s (.input i) xs.1).val s (.input i)
      simp [NEnv.set]
    · have h1 := NameMap.Consistent.rename (inputNames_consistent ft ins (i + 1) xs.2)
        (f := fun w => Var.there w) (ρ' := toVals ft (ss := s :: ins) xs) (fun _ => rfl) e he
      simp only [NameMap.rename, List.mem_map] at he
      obtain ⟨e', he', rfl⟩ := he
      obtain ⟨j, hj, hn⟩ := inputNames_names ft ins (i + 1) e' he'
      obtain ⟨n, k, w⟩ := e'
      simp only at hn
      subst hn
      cases k with
      | tensor t =>
        show _ = ((inputEnv ins (i + 1) xs.2).set s (.input i) xs.1).val t (.input j)
        simp only [NEnv.set]
        split_ifs with h
        · exact absurd h.2 (by simp; omega)
        · exact h1
      | counter => exact h1

/-- **What runs is what the program means.** The StableHLO program `P` compiles to, the one
`P.run` runs, computes `P.meaning` on every input. -/
theorem Program.compile_meaning {ins : List Shape} {out : Shape} (ft : FloatType)
    (P : Program ins out) {p : Prog (ins.map (ty ft)) [ty ft out]} (h : P.compile ft = some p)
    (xs : Values ins) : p.meaning (toVals ft xs) = Vals.single (ValueFn.uncurry ins P.meaning xs) := by
  rw [Program.meaning, ValueFn.uncurry_curry]
  exact Expr.compile_spec P.body _ _ _ (inputEnv ins 0 xs) _ (fun V => Vals.single V)
    (inputNames_consistent ft ins 0 xs) (fun _ _ _ _ p' _ hp' => by
      simp only [Option.some.injEq] at hp'
      subst hp'
      rfl) h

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
  | _, _, .dotGeneral ft b m k n => spec_dotGeneral ft b m k n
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

/-- **Each operation of `p` computes its meaning**, as the axiom about it says. `@[jit]` proves it
for each function from the axioms of the operations its program has, and no others. -/
def Prog.SpecOK : {Γ : Scope} → {r : List TensorType} → Prog Γ r → Prop
  | _, _, .ret _ => True
  | _, _, .op o _ body => spec.op o = o.meaning ∧ body.SpecOK
  | _, _, .loop _ _ step body => step.SpecOK ∧ body.SpecOK

theorem Prog.meaningWith_specOK : {Γ : Scope} → {r : List TensorType} → (p : Prog Γ r) →
    p.SpecOK → p.meaningWith (fun o => spec.op o) = p.meaning
  | _, _, .ret _, _ => rfl
  | _, _, .op o _ body, h => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, h.1, Prog.meaningWith_specOK body h.2]
  | _, _, .loop _ _ step body, h => by
    funext ρ
    simp only [Prog.meaningWith, Prog.meaning, Prog.meaningWith_specOK step h.1,
      Prog.meaningWith_specOK body h.2]

/-- **XLA computes what a program means**, from the axioms about the operations it has. -/
theorem xla_computes_of {ins out : List TensorType} (p : Prog ins out) (h : p.SpecOK) :
    exec p = p.meaning := by
  rw [xla_implements_spec, spec_module, Prog.meaningWith_specOK p h]

end StableHLO

/-! ## What XLA computes -/

/-- **What `P.run` returns**, on exact values, when it returns. That is what XLA computes
(`StableHLO.exec`) running the StableHLO `P` compiles to, in `ft`. If `P` does not compile, `P.run`
fails instead of returning, and this is `P.meaning`. -/
noncomputable def Program.xla {ins : List Shape} {out : Shape} (ft : FloatType)
    (P : Program ins out) : ValueFn ins (Value out) :=
  ValueFn.curry ins fun xs =>
    match P.compile ft with
    | some p => (StableHLO.exec p (toVals ft xs)).1
    | none => ValueFn.uncurry ins P.meaning xs

/-- **What runs computes the program.** What `P.run` returns, when it returns, is `P.meaning`. This
follows from `StableHLO.xla_computes`, which rests on Axle's axioms, that XLA computes the meaning of
the StableHLO Axle prints. -/
theorem Program.xla_eq {ins : List Shape} {out : Shape} (ft : FloatType) (P : Program ins out) :
    P.xla ft = P.meaning := by
  rw [← ValueFn.curry_uncurry ins P.meaning, Program.xla]
  congr 1
  funext xs
  split
  · next p h =>
    rw [StableHLO.xla_computes, Program.compile_meaning ft P h xs]
    rfl
  · rfl

/-- **What runs computes the program**, from the axioms about the operations of the StableHLO it
compiles to: what `P.run` returns is `P.meaning`. `@[jit]` proves `f.run_spec` this way, so that
`#print axioms f.run_spec` lists only the axioms `f` needs. -/
theorem Program.xla_eq_of {ins : List Shape} {out : Shape} (ft : FloatType) (P : Program ins out)
    (p : Prog (ins.map (ty ft)) [ty ft out]) (hp : P.compile ft = some p) (hs : p.SpecOK) :
    P.xla ft = P.meaning := by
  rw [← ValueFn.curry_uncurry ins P.meaning, Program.xla]
  congr 1
  funext xs
  rw [hp]
  show (StableHLO.exec p (toVals ft xs)).1 = _
  rw [StableHLO.xla_computes_of p hs, Program.compile_meaning ft P hp xs]
  rfl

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

/-- **Run a program on XLA**, in the float type of its tensors (`f32` by default). It runs the
StableHLO the program compiles to (`Program.compile_meaning`), compiled by XLA once and cached. -/
def Program.run {ins : List Shape} {out : Shape} {ft : FloatType} [RunsIn ft] {G : Type}
    [Curry ft ins (IO (Tensor out ft)) G] (P : Program ins out) : G :=
  let text := (P.compile ft).map (·.toModule)
  Curry.curry (ft := ft) (ins := ins) fun xs => do
    match text with
    | some text => return (← StableHLO.Prog.run.runModule (r := [out]) ft text xs).1
    | none => throw (IO.userError "axle: the program does not compile: it reads a name it never bound, or has a loop of 2^31 steps or more")

/-- The StableHLO module `P.run` runs, in `ft`. -/
def Program.stablehlo {ins : List Shape} {out : Shape} {ft : FloatType} [RunsIn ft]
    (P : Program ins out) : String :=
  match P.compile ft with
  | some p => p.toModule
  | none => "axle: the program does not compile: it reads a name it never bound, or has a loop of 2^31 steps or more"

end Axle
