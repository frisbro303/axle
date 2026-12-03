import Tests.Jit

/-! # The guarantees say what they say

Pins the exact statements of the theorems that make what runs compute the function, and the
definitions they are about, so that none of them can be weakened, or redefined, without this file
changing with it, in a commit that says why (`CONTRIBUTING.md`). A proof that no longer goes through
must be fixed, not the statement made easier.

* `Expr.compile_spec` and `Program.compile_meaning`: the compiler is correct, and `Program.run`
  runs exactly the StableHLO `Program.compile` produces (`Program.module`, `Program.runModule`).
  `Program.runModule_modules`, and the theorem `@[jit]` declares from it (here `loss.run_eq`): what
  `f.run` runs, the module printed once, is `Program.run` of the program.
* `Program.compile_isSome`, and the theorem `@[jit]` declares from it (here `loss.compiles`):
  programs whose names are bound compile, so `Program.run` does not fail before reaching XLA.
* `Expr.simp_eval`: a simplified program computes the same function.
* `Expr.vmap_eval`: a batched program, at each position of the batch, is the program on that
  slice.
* `back_gradient`, `gradExpr_eval`, `view_gradientOf`, `grad_view` and `nabla_vector`: the backward
  pass computes Mathlib's gradient, of a function of a tensor of any shape, and on vectors that is
  the derivative along each unit vector. `tangent_spec`, `jvpExpr_eval` and `jvp_view`: the tangent
  computes Mathlib's derivative along a direction.
* `diffAt_back` and `diffAt_tangent`: the backward pass and the tangent of a smooth program are
  differentiable, so they can be differentiated again, and `smoothAt_back` and
  `smoothAt_tangent`: they are smooth too, so derivatives nest to any depth.
* `meaning_eq`, and the theorem `@[jit]` declares for a function (here `loss.run_computes`): the
  program is the function, as stated for users.
* What Axle assumes, the hypothesis `XlaComputes` (`Axle/Trusted/Xla.lean`), `Program.xla` and
  `Program.xla_eq`, and the theorem `@[jit]` declares that what runs computes the function (here
  `loss.run_spec`): what is assumed, and what follows from it. -/

/--
info: @Axle.Expr.compile_spec : ∀ {ft : Axle.StableHLO.FloatType} {r : List Axle.StableHLO.TensorType} {Γc : Axle.Ctx}
  {s : Axle.Shape} (e : Axle.Expr Γc s) (Γ : Axle.StableHLO.Scope) (σ : Axle.VarMap ft Γc Γ)
  (K : Axle.Cont Γ (Axle.StableHLO.ty ft s) r) (ρE : Axle.Env Γc) (ρ : Axle.StableHLO.Vals Γ)
  (Φ : Axle.Value s → Axle.StableHLO.Vals r) {p : Axle.StableHLO.Prog Γ r},
  σ.Agrees ρE ρ →
    Axle.ContSpec K ρ Φ → Axle.Expr.compile ft e Γ (fun {k} => σ) K = some p → p.meaning ρ = Φ (Axle.Expr.eval ρE e)
-/
#guard_msgs in #check @Axle.Expr.compile_spec

/--
info: @Axle.Program.compile_meaning : ∀ {ins outs : List Axle.Shape} (ft : Axle.StableHLO.FloatType)
  (P : Axle.Program ins outs)
  {p : Axle.StableHLO.Prog (List.map (Axle.StableHLO.ty ft) ins) (List.map (Axle.StableHLO.ty ft) outs)},
  Axle.Program.compile ft P = some p →
    ∀ (xs : Axle.Values ins), p.meaning (Axle.toVals ft xs) = Axle.toVals ft (Axle.ValueFn.uncurry ins P.meaning xs)
-/
#guard_msgs in #check @Axle.Program.compile_meaning

/--
info: def Axle.Program.meaning : {ins outs : List Axle.Shape} → Axle.Program ins outs → Axle.ValueFn ins (Axle.Values outs) :=
fun {ins outs} P => Axle.ValueFn.curry ins fun xs => Axle.Body.eval (Axle.inputEnv ins xs) P.body
-/
#guard_msgs in #print Axle.Program.meaning

/--
info: def Axle.Program.run : {ins outs : List Axle.Shape} →
  {ft : Axle.StableHLO.FloatType} →
    [Axle.RunsIn ft] →
      {R G : Type} → [Axle.Results ft outs R] → [Axle.Curry ft ins (IO R) G] → Axle.Program ins outs → G :=
fun {ins outs} {ft} [Axle.RunsIn ft] {R G} [Axle.Results ft outs R] [Axle.Curry ft ins (IO R) G] P =>
  P.runModule (Axle.Program.module ft P)
-/
#guard_msgs in #print Axle.Program.run

/--
info: def Axle.Program.runModule : {ins outs : List Axle.Shape} →
  {ft : Axle.StableHLO.FloatType} →
    [Axle.RunsIn ft] →
      {R G : Type} →
        [Axle.Results ft outs R] → [Axle.Curry ft ins (IO R) G] → Axle.Program ins outs → Option String → G :=
fun {ins outs} {ft} [Axle.RunsIn ft] {R G} [Axle.Results ft outs R] [Axle.Curry ft ins (IO R) G] _P text =>
  Axle.Curry.curry fun xs =>
    match text with
    | some text => do
      let __do_lift ← Axle.StableHLO.Prog.run.runModule ft text xs
      pure (Axle.Results.ofTensors __do_lift)
    | none => throw (IO.userError "axle: the program does not compile: it has a loop of 2^31 steps or more")
-/
#guard_msgs in #print Axle.Program.runModule

/--
info: def Axle.Program.module : {ins outs : List Axle.Shape} →
  Axle.StableHLO.FloatType → Axle.Program ins outs → Option String :=
fun {ins outs} ft P => Option.map (fun x => x.toModule) (Axle.Program.compile ft P)
-/
#guard_msgs in #print Axle.Program.module

/--
info: @Axle.Program.runModule_modules : ∀ {ins outs : List Axle.Shape} {ft : Axle.StableHLO.FloatType} [inst : Axle.RunsIn ft]
  {R G : Type} [inst_1 : Axle.Results ft outs R] [inst_2 : Axle.Curry ft ins (IO R) G] (P : Axle.Program ins outs),
  P.runModule (P.modules.get ft) = P.run
-/
#guard_msgs in #check @Axle.Program.runModule_modules

/--
info: @Axle.back_gradient : ∀ {Γ : Axle.Ctx} {sx : Axle.Shape} {ρ : Axle.Env Γ} {v : Axle.Value sx}
  (e : Axle.Expr (Axle.Kind.tensor sx :: Γ) []),
  Axle.DiffAt (v, ρ) e →
    Axle.Expr.eval (v, ρ) (Axle.back (fun {k} y => y) Axle.Idx.here e (Axle.Expr.cst [] 1)) =
      Axle.gradientOf (fun w => Axle.Expr.eval (w, ρ) e ()) v
-/
#guard_msgs in #check @Axle.back_gradient

/--
info: @Axle.view_gradientOf : ∀ {s : Axle.Shape} (φ : Axle.View s → ℝ) (v : Axle.Value s),
  (Axle.gradientOf (fun w => φ w.view) v).view = Axle.gradView φ v.view
-/
#guard_msgs in #check @Axle.view_gradientOf

/--
info: @Axle.Reify.grad_view : ∀ {Γ : Axle.Ctx} (ρ : Axle.Env Γ) (s : Axle.Shape) (a : Axle.Expr Γ s)
  (b : Axle.Expr (Axle.Kind.tensor s :: Γ) []) (X : Axle.View s) (φ : Axle.View s → ℝ),
  (Axle.Expr.eval ρ a).view = X →
    (∀ (u : Axle.Value s), (Axle.Expr.eval (u, ρ) b).view = φ u.view) →
      Axle.DiffAt (Axle.Expr.eval ρ a, ρ) b → (Axle.Expr.eval ρ (Axle.gradExpr s a b)).view = Axle.gradView φ X
-/
#guard_msgs in #check @Axle.Reify.grad_view

/--
info: @Axle.tangent_spec : ∀ {W : Type} [inst : NormedAddCommGroup W] [inst_1 : NormedSpace ℝ W] {Γ Δ : Axle.Ctx}
  (F : Axle.Family W Δ) (f : Axle.Rename Γ Δ) (dw : W)
  (T : {s : Axle.Shape} → Axle.Idx Γ (Axle.Kind.tensor s) → Axle.Expr Δ s),
  (∀ {s : Axle.Shape} (y : Axle.Idx Γ (Axle.Kind.tensor s)), Axle.Expr.eval (F.E F.w0) (T y) = (F.D (f y)) dw) →
    ∀ {t : Axle.Shape} (e : Axle.Expr Γ t),
      Axle.DiffAt (Axle.Env.pull (fun {k} => f) (F.E F.w0)) e → Axle.TangentSpec F (fun {k} => f) dw (fun {s} => T) e
-/
#guard_msgs in #check @Axle.tangent_spec

/--
info: @Axle.Reify.jvp_view : ∀ {Γ : Axle.Ctx} (ρ : Axle.Env Γ) (s t : Axle.Shape) (a dv : Axle.Expr Γ s)
  (b : Axle.Expr (Axle.Kind.tensor s :: Γ) t) (X V : Axle.View s) (φ : Axle.View s → Axle.View t),
  (Axle.Expr.eval ρ a).view = X →
    (Axle.Expr.eval ρ dv).view = V →
      (∀ (u : Axle.Value s), (Axle.Expr.eval (u, ρ) b).view = φ u.view) →
        Axle.DiffAt (Axle.Expr.eval ρ a, ρ) b → (Axle.Expr.eval ρ (Axle.jvpExpr s t a dv b)).view = Axle.jvpView φ X V
-/
#guard_msgs in #check @Axle.Reify.jvp_view

/--
info: @Axle.gradExpr_eval : ∀ {Γ : Axle.Ctx} (ρ : Axle.Env Γ) (s : Axle.Shape) (a : Axle.Expr Γ s)
  (b : Axle.Expr (Axle.Kind.tensor s :: Γ) []),
  Axle.DiffAt (Axle.Expr.eval ρ a, ρ) b →
    Axle.Expr.eval ρ (Axle.gradExpr s a b) = Axle.gradientOf (fun w => Axle.Expr.eval (w, ρ) b ()) (Axle.Expr.eval ρ a)
-/
#guard_msgs in #check @Axle.gradExpr_eval

/--
info: @Axle.jvpExpr_eval : ∀ {Γ : Axle.Ctx} (ρ : Axle.Env Γ) (s t : Axle.Shape) (a dv : Axle.Expr Γ s)
  (b : Axle.Expr (Axle.Kind.tensor s :: Γ) t),
  Axle.DiffAt (Axle.Expr.eval ρ a, ρ) b →
    Axle.Expr.eval ρ (Axle.jvpExpr s t a dv b) =
      (fderiv ℝ (fun w => Axle.Expr.eval (w, ρ) b) (Axle.Expr.eval ρ a)) (Axle.Expr.eval ρ dv)
-/
#guard_msgs in #check @Axle.jvpExpr_eval

/--
info: @Axle.diffAt_back : ∀ {Γ Δ : Axle.Ctx} {sx : Axle.Shape} (f : Axle.Rename Γ Δ) (x : Axle.Idx Δ (Axle.Kind.tensor sx))
  (ρ : Axle.Env Δ) {t : Axle.Shape} (e : Axle.Expr Γ t) (ct : Axle.Expr Δ t),
  Axle.SmoothAt (Axle.Env.pull (fun {k} => f) ρ) e → Axle.DiffAt ρ ct → Axle.DiffAt ρ (Axle.back (fun {k} => f) x e ct)
-/
#guard_msgs in #check @Axle.diffAt_back

/--
info: @Axle.diffAt_tangent : ∀ {Γ Δ : Axle.Ctx} (f : Axle.Rename Γ Δ)
  (T : {s : Axle.Shape} → Axle.Idx Γ (Axle.Kind.tensor s) → Axle.Expr Δ s) (ρ : Axle.Env Δ),
  (∀ {s : Axle.Shape} (y : Axle.Idx Γ (Axle.Kind.tensor s)), Axle.DiffAt ρ (T y)) →
    ∀ {t : Axle.Shape} (e : Axle.Expr Γ t),
      Axle.SmoothAt (Axle.Env.pull (fun {k} => f) ρ) e → Axle.DiffAt ρ (Axle.tangent (fun {k} => f) (fun {s} => T) e)
-/
#guard_msgs in #check @Axle.diffAt_tangent

/--
info: @Axle.smoothAt_back : ∀ {Γ Δ : Axle.Ctx} {sx : Axle.Shape} (f : Axle.Rename Γ Δ) (x : Axle.Idx Δ (Axle.Kind.tensor sx))
  (ρ : Axle.Env Δ) {t : Axle.Shape} (e : Axle.Expr Γ t) (ct : Axle.Expr Δ t),
  Axle.SmoothAt (Axle.Env.pull (fun {k} => f) ρ) e →
    Axle.SmoothAt ρ ct → Axle.SmoothAt ρ (Axle.back (fun {k} => f) x e ct)
-/
#guard_msgs in #check @Axle.smoothAt_back

/--
info: @Axle.smoothAt_tangent : ∀ {Γ Δ : Axle.Ctx} (f : Axle.Rename Γ Δ)
  (T : {s : Axle.Shape} → Axle.Idx Γ (Axle.Kind.tensor s) → Axle.Expr Δ s) (ρ : Axle.Env Δ),
  (∀ {s : Axle.Shape} (y : Axle.Idx Γ (Axle.Kind.tensor s)), Axle.SmoothAt ρ (T y)) →
    ∀ {t : Axle.Shape} (e : Axle.Expr Γ t),
      Axle.SmoothAt (Axle.Env.pull (fun {k} => f) ρ) e → Axle.SmoothAt ρ (Axle.tangent (fun {k} => f) (fun {s} => T) e)
-/
#guard_msgs in #check @Axle.smoothAt_tangent

/--
info: @Axle.nabla_vector : ∀ {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ), ∇ f x = fun j => (fderiv ℝ f x) (Pi.single j 1)
-/
#guard_msgs in #check @Axle.nabla_vector

/--
info: @Axle.Expr.vmap_eval : ∀ {n : ℕ} (b : Fin n) {Γ Γ' : Axle.Ctx} (β : Axle.Batch n Γ Γ') (ρ : Axle.Env Γ')
  {s : Axle.Shape} (e : Axle.Expr Γ s) (i : Axle.Index s),
  Axle.Expr.eval ρ (Axle.Expr.vmap β e) (b, i) = Axle.Expr.eval (Axle.Batch.slice b β ρ) e i
-/
#guard_msgs in #check @Axle.Expr.vmap_eval

/--
info: @Axle.Expr.simp_eval : ∀ {Γ : Axle.Ctx} (ρ : Axle.Env Γ) {s : Axle.Shape} (e : Axle.Expr Γ s),
  Axle.Expr.eval ρ e.simp = Axle.Expr.eval ρ e
-/
#guard_msgs in #check @Axle.Expr.simp_eval

/--
info: @Axle.Reify.meaning_eq : ∀ {ins outs : List Axle.Shape} (P : Axle.Program ins outs)
  (B : Axle.Values ins → Axle.Values outs),
  (∀ (xs : Axle.Values ins), Axle.Body.eval (Axle.inputEnv ins xs) P.body = B xs) → P.meaning = Axle.ValueFn.curry ins B
-/
#guard_msgs in #check @Axle.Reify.meaning_eq

/--
info: Axle.Tests.Jit.loss.run_computes :
  Axle.Tests.Jit.loss.program.meaning =
    Axle.ValueFn.curry [[3, 2], [2], [3]] fun ys =>
      let X := ys.1.view;
      let w := ys.2.1.view;
      let y := ys.2.2.1.view;
      (Axle.Value.ofView (Axle.Tests.Jit.loss X w y), ())
-/
#guard_msgs in #check Axle.Tests.Jit.loss.run_computes

/--
info: Axle.Tests.Jit.loss.run_eq {ft : Axle.StableHLO.FloatType} [Axle.RunsIn ft] :
  Axle.Tests.Jit.loss.run = Axle.Tests.Jit.loss.program.run
-/
#guard_msgs in #check Axle.Tests.Jit.loss.run_eq

/--
info: def Axle.StableHLO.XlaComputes : Prop :=
∀ {ins out : List Axle.StableHLO.TensorType} (p : Axle.StableHLO.Prog ins out), Axle.StableHLO.exec p = p.meaning
-/
#guard_msgs in #print Axle.StableHLO.XlaComputes

/--
info: def Axle.Program.xla : {ins outs : List Axle.Shape} →
  Axle.StableHLO.FloatType → Axle.Program ins outs → Axle.ValueFn ins (Axle.Values outs) :=
fun {ins outs} ft P =>
  Axle.ValueFn.curry ins fun xs =>
    match Axle.Program.compile ft P with
    | some p => Axle.ofVals ft (Axle.StableHLO.exec p (Axle.toVals ft xs))
    | none => Axle.ValueFn.uncurry ins P.meaning xs
-/
#guard_msgs in #print Axle.Program.xla

/--
info: @Axle.Program.compile_isSome : ∀ {ins outs : List Axle.Shape} (P : Axle.Program ins outs),
  P.Bound = true → ∀ (ft : Axle.StableHLO.FloatType), (Axle.Program.compile ft P).isSome = true
-/
#guard_msgs in #check @Axle.Program.compile_isSome

/--
info: Axle.Tests.Jit.loss.compiles (ft : Axle.StableHLO.FloatType) :
  (Axle.Program.compile ft Axle.Tests.Jit.loss.program).isSome = true
-/
#guard_msgs in #check Axle.Tests.Jit.loss.compiles

/--
info: @Axle.Program.xla_eq : ∀ {ins outs : List Axle.Shape},
  Axle.StableHLO.XlaComputes →
    ∀ (ft : Axle.StableHLO.FloatType) (P : Axle.Program ins outs), Axle.Program.xla ft P = P.meaning
-/
#guard_msgs in #check @Axle.Program.xla_eq


/--
info: Axle.Tests.Jit.loss.run_spec (h : Axle.StableHLO.XlaComputes) (ft : Axle.StableHLO.FloatType) :
  Axle.Program.xla ft Axle.Tests.Jit.loss.program =
    Axle.ValueFn.curry [[3, 2], [2], [3]] fun ys =>
      let X := ys.1.view;
      let w := ys.2.1.view;
      let y := ys.2.2.1.view;
      (Axle.Value.ofView (Axle.Tests.Jit.loss X w y), ())
-/
#guard_msgs in #check Axle.Tests.Jit.loss.run_spec
