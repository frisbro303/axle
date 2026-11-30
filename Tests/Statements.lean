import Tests.Jit

/-! # The guarantees say what they say

Pins the exact statements of the theorems that make what runs compute the function, and the
definitions they are about, so that none of them can be weakened, or redefined, without this file
changing with it, in a commit that says why (`CONTRIBUTING.md`). A proof that no longer goes through
must be fixed, not the statement made easier.

* `Expr.compile_spec` and `Program.compile_meaning`: the compiler is correct, and `Program.run`
  runs exactly the StableHLO `Program.compile` produces.
* `Program.compile_isSome`, and the theorem `@[jit]` declares from it (here `loss.compiles`):
  programs whose names are bound compile, so `Program.run` does not fail before reaching XLA.
* `back_gradient`, `view_gradientOf` and `grad_view`: the backward pass computes Mathlib's gradient.
* `meaning_eq`, and the theorem `@[jit]` declares for a function (here `loss.run_computes`): the
  program is the function, as stated for users.
* Axle's axioms (`Axle/Trusted/Axioms.lean`), `Program.xla` and `Program.xla_eq`, and the theorem
  `@[jit]` declares that what runs computes the function (here `loss.run_spec`): what is assumed,
  and what follows from it. -/

/--
info: @Axle.Expr.compile_spec : ∀ {ft : Axle.StableHLO.FloatType} {r : List Axle.StableHLO.TensorType} {s : Axle.Shape}
  (e : Axle.Expr s) (Γ : Axle.StableHLO.Scope) (σ : Axle.NameMap ft Γ) (K : Axle.Cont Γ (Axle.StableHLO.ty ft s) r)
  (ρN : Axle.NEnv) (ρ : Axle.StableHLO.Vals Γ) (Φ : Axle.Value s → Axle.StableHLO.Vals r) {p : Axle.StableHLO.Prog Γ r},
  σ.Consistent ρN ρ →
    Axle.ContSpec K ρ Φ → Axle.Expr.compile ft e Γ σ K = some p → p.meaning ρ = Φ (Axle.Expr.eval ρN e)
-/
#guard_msgs in #check @Axle.Expr.compile_spec

/--
info: @Axle.Program.compile_meaning : ∀ {ins : List Axle.Shape} {out : Axle.Shape} (ft : Axle.StableHLO.FloatType)
  (P : Axle.Program ins out) {p : Axle.StableHLO.Prog (List.map (Axle.StableHLO.ty ft) ins) [Axle.StableHLO.ty ft out]},
  Axle.Program.compile ft P = some p →
    ∀ (xs : Axle.Values ins),
      p.meaning (Axle.toVals ft xs) = Axle.StableHLO.Vals.single (Axle.ValueFn.uncurry ins P.meaning xs)
-/
#guard_msgs in #check @Axle.Program.compile_meaning

/--
info: def Axle.Program.meaning : {ins : List Axle.Shape} →
  {out : Axle.Shape} → Axle.Program ins out → Axle.ValueFn ins (Axle.Value out) :=
fun {ins} {out} P => Axle.ValueFn.curry ins fun xs => Axle.Expr.eval (Axle.inputEnv ins 0 xs) P.body
-/
#guard_msgs in #print Axle.Program.meaning

/--
info: def Axle.Program.run : {ins : List Axle.Shape} →
  {out : Axle.Shape} →
    {ft : Axle.StableHLO.FloatType} →
      [Axle.RunsIn ft] → {G : Type} → [Axle.Curry ft ins (IO (Axle.Tensor out ft)) G] → Axle.Program ins out → G :=
fun {ins} {out} {ft} [Axle.RunsIn ft] {G} [Axle.Curry ft ins (IO (Axle.Tensor out ft)) G] P =>
  have text := Option.map (fun x => x.toModule) (Axle.Program.compile ft P);
  Axle.Curry.curry fun xs =>
    match text with
    | some text => do
      let __do_lift ← Axle.StableHLO.Prog.run.runModule ft text xs
      pure __do_lift.1
    | none => throw (IO.userError "axle: the program reads a name it never bound")
-/
#guard_msgs in #print Axle.Program.run

/--
info: @Axle.back_gradient : ∀ {x : Axle.Ident} {sx : Axle.Shape} {ρ : Axle.NEnv} {v : Axle.Value sx} (e : Axle.Expr []),
  Axle.Supported e = true →
    Axle.Smooth (ρ.set sx x v) e →
      Axle.Expr.eval (ρ.set sx x v) (Axle.back x sx e (Axle.Expr.cst [] 1)) =
        Axle.gradientOf (fun w => Axle.Expr.eval (ρ.set sx x w) e ()) v
-/
#guard_msgs in #check @Axle.back_gradient

/--
info: @Axle.view_gradientOf : ∀ {n : ℕ} (φ : (Fin n → ℝ) → ℝ) (v : Axle.Value [n]),
  (Axle.gradientOf (fun w => φ w.view) v).view = ∇ φ v.view
-/
#guard_msgs in #check @Axle.view_gradientOf

/--
info: Axle.Reify.grad_view : ∀ (ρ : Axle.NEnv) (n : ℕ) (k : Axle.Ident) (a : Axle.Expr [n]) (b : Axle.Expr []) (X : Fin n → ℝ)
  (φ : (Fin n → ℝ) → ℝ),
  (Axle.Expr.eval ρ a).view = X →
    (∀ (u : Axle.Value [n]), (Axle.Expr.eval (ρ.set [n] k u) b).view = φ u.view) →
      Axle.Gradable b = true → (Axle.Expr.eval ρ (Axle.Reify.gradE n k a b)).view = ∇ φ X
-/
#guard_msgs in #check @Axle.Reify.grad_view

/--
info: @Axle.Reify.meaning_eq : ∀ {ins : List Axle.Shape} {out : Axle.Shape} (P : Axle.Program ins out)
  (B : Axle.Values ins → Axle.View out),
  (∀ (xs : Axle.Values ins), (Axle.Expr.eval (Axle.inputEnv ins 0 xs) P.body).view = B xs) →
    P.meaning = Axle.ValueFn.curry ins fun xs => Axle.Value.ofView (B xs)
-/
#guard_msgs in #check @Axle.Reify.meaning_eq

/--
info: Axle.Tests.Jit.loss.run_computes :
  Axle.Tests.Jit.loss.program.meaning =
    Axle.ValueFn.curry [[3, 2], [2], [3]] fun ys =>
      Axle.Value.ofView
        (let X := ys.1.view;
        let w := ys.2.1.view;
        let y := ys.2.2.1.view;
        Axle.Tests.Jit.loss X w y)
-/
#guard_msgs in #check Axle.Tests.Jit.loss.run_computes

/--
info: Axle.StableHLO.spec_constant : ∀ (t : Axle.StableHLO.TensorType) (c : t.elem.Lit),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.constant t c).form [] t = (Axle.StableHLO.Op.constant t c).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_constant

/--
info: Axle.StableHLO.spec_iota : ∀ (s : Axle.Shape) (dim : Fin (List.length s)),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.iota s dim).form [] { shape := s, elem := Axle.StableHLO.ElemType.i32 } =
    (Axle.StableHLO.Op.iota s dim).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_iota

/--
info: Axle.StableHLO.spec_negate : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.negate ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.negate ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_negate

/--
info: Axle.StableHLO.spec_abs : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.abs ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.abs ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_abs

/--
info: Axle.StableHLO.spec_sqrt : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sqrt ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sqrt ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_sqrt

/--
info: Axle.StableHLO.spec_exponential : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.exponential ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.exponential ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_exponential

/--
info: Axle.StableHLO.spec_sign : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sign ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.unary Axle.StableHLO.UnaryFn.sign ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_sign

/--
info: Axle.StableHLO.spec_add : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.add ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.add ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_add

/--
info: Axle.StableHLO.spec_subtract : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.subtract ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.subtract ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_subtract

/--
info: Axle.StableHLO.spec_multiply : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.multiply ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.multiply ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_multiply

/--
info: Axle.StableHLO.spec_divide : ∀ (ft : Axle.StableHLO.FloatType) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.divide ft s).form
      [{ shape := s, elem := Axle.StableHLO.ElemType.float ft },
        { shape := s, elem := Axle.StableHLO.ElemType.float ft }]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.binary Axle.StableHLO.BinaryFn.divide ft s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_divide

/--
info: Axle.StableHLO.spec_compare_eq : ∀ (t : Axle.StableHLO.TensorType),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.compare Axle.StableHLO.CompareDir.eq t).form [t, t]
      { shape := t.shape, elem := Axle.StableHLO.ElemType.i1 } =
    (Axle.StableHLO.Op.compare Axle.StableHLO.CompareDir.eq t).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_compare_eq

/--
info: Axle.StableHLO.spec_select : ∀ (t : Axle.StableHLO.TensorType),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.select t).form
      [{ shape := t.shape, elem := Axle.StableHLO.ElemType.i1 }, t, t] t =
    (Axle.StableHLO.Op.select t).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_select

/--
info: Axle.StableHLO.spec_broadcast : ∀ (e : Axle.StableHLO.ElemType) (s t : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.broadcast e s t).form [{ shape := t, elem := e }]
      { shape := s ++ t, elem := e } =
    (Axle.StableHLO.Op.broadcast e s t).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_broadcast

/--
info: Axle.StableHLO.spec_dotGeneral : ∀ (ft : Axle.StableHLO.FloatType) (b m k n : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.dotGeneral ft b m k n).form
      [{ shape := b ++ (m ++ k), elem := Axle.StableHLO.ElemType.float ft },
        { shape := b ++ (k ++ n), elem := Axle.StableHLO.ElemType.float ft }]
      { shape := b ++ (m ++ n), elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.dotGeneral ft b m k n).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_dotGeneral

/--
info: Axle.StableHLO.spec_transpose : ∀ (e : Axle.StableHLO.ElemType) (b s t : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.transpose e b s t).form [{ shape := b ++ (s ++ t), elem := e }]
      { shape := b ++ (t ++ s), elem := e } =
    (Axle.StableHLO.Op.transpose e b s t).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_transpose

/--
info: Axle.StableHLO.spec_reduce_add : ∀ (ft : Axle.StableHLO.FloatType) (s t : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.reduce Axle.StableHLO.ReduceFn.add ft s t).form
      [{ shape := s ++ t, elem := Axle.StableHLO.ElemType.float ft },
        Axle.StableHLO.TensorType.scalar (Axle.StableHLO.ElemType.float ft)]
      { shape := s, elem := Axle.StableHLO.ElemType.float ft } =
    (Axle.StableHLO.Op.reduce Axle.StableHLO.ReduceFn.add ft s t).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_reduce_add

/--
info: Axle.StableHLO.spec_dynamicSlice : ∀ (e : Axle.StableHLO.ElemType) (n : ℕ) (s : Axle.Shape),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.dynamicSlice e n s).form
      ({ shape := n :: s, elem := e } ::
        List.replicate (List.length s + 1) (Axle.StableHLO.TensorType.scalar Axle.StableHLO.ElemType.i32))
      { shape := 1 :: s, elem := e } =
    (Axle.StableHLO.Op.dynamicSlice e n s).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_dynamicSlice

/--
info: Axle.StableHLO.spec_reshape : ∀ (t : Axle.StableHLO.TensorType) (s : Axle.Shape) (h : t.shape.size = s.size),
  Axle.StableHLO.spec.op (Axle.StableHLO.Op.reshape t s h).form [t] { shape := s, elem := t.elem } =
    (Axle.StableHLO.Op.reshape t s h).meaning
-/
#guard_msgs in #check @Axle.StableHLO.spec_reshape

/--
info: @Axle.StableHLO.spec_module : ∀ {ins out : List Axle.StableHLO.TensorType} (p : Axle.StableHLO.Prog ins out),
  Axle.StableHLO.spec.module p.toModule ins out =
    Axle.StableHLO.Prog.meaningWith (fun {ins} {t} o => Axle.StableHLO.spec.op o.form ins t) p
-/
#guard_msgs in #check @Axle.StableHLO.spec_module

/--
info: @Axle.StableHLO.xla_implements_spec : ∀ {ins out : List Axle.StableHLO.TensorType} (p : Axle.StableHLO.Prog ins out),
  Axle.StableHLO.exec p.toModule ins out = Axle.StableHLO.spec.module p.toModule ins out
-/
#guard_msgs in #check @Axle.StableHLO.xla_implements_spec

/--
info: def Axle.Program.xla : {ins : List Axle.Shape} →
  {out : Axle.Shape} → Axle.StableHLO.FloatType → Axle.Program ins out → Axle.ValueFn ins (Axle.Value out) :=
fun {ins} {out} ft P =>
  Axle.ValueFn.curry ins fun xs =>
    match Axle.Program.compile ft P with
    | some p =>
      (Axle.StableHLO.exec p.toModule (List.map (Axle.StableHLO.ty ft) ins) [Axle.StableHLO.ty ft out]
          (Axle.toVals ft xs)).1
    | none => Axle.ValueFn.uncurry ins P.meaning xs
-/
#guard_msgs in #print Axle.Program.xla

/--
info: @Axle.Program.compile_isSome : ∀ {ins : List Axle.Shape} {out : Axle.Shape} (P : Axle.Program ins out),
  P.Bound = true → ∀ (ft : Axle.StableHLO.FloatType), (Axle.Program.compile ft P).isSome = true
-/
#guard_msgs in #check @Axle.Program.compile_isSome

/--
info: Axle.Tests.Jit.loss.compiles (ft : Axle.StableHLO.FloatType) :
  (Axle.Program.compile ft Axle.Tests.Jit.loss.program).isSome = true
-/
#guard_msgs in #check Axle.Tests.Jit.loss.compiles

/--
info: @Axle.Program.xla_eq : ∀ {ins : List Axle.Shape} {out : Axle.Shape} (ft : Axle.StableHLO.FloatType)
  (P : Axle.Program ins out), Axle.Program.xla ft P = P.meaning
-/
#guard_msgs in #check @Axle.Program.xla_eq

/--
info: Axle.Tests.Jit.loss.run_spec (ft : Axle.StableHLO.FloatType) :
  Axle.Program.xla ft Axle.Tests.Jit.loss.program =
    Axle.ValueFn.curry [[3, 2], [2], [3]] fun ys =>
      Axle.Value.ofView
        (let X := ys.1.view;
        let w := ys.2.1.view;
        let y := ys.2.2.1.view;
        Axle.Tests.Jit.loss X w y)
-/
#guard_msgs in #check Axle.Tests.Jit.loss.run_spec
