import Tests.Jit

/-! # The guarantees say what they say

Pins the exact statements of the theorems that make what runs compute the function, and the
definitions they are about, so that none of them can be weakened, or redefined, without this file
changing with it, in a commit that says why (`CONTRIBUTING.md`). A proof that no longer goes through
must be fixed, not the statement made easier.

* `Expr.compile_spec` and `Program.compile_meaning`: the compiler is correct, and `Program.run`
  runs exactly the StableHLO `Program.compile` produces.
* `back_gradient`, `view_gradientOf` and `grad_view`: the backward pass computes Mathlib's gradient.
* `meaning_eq`, and the theorem `@[jit]` declares for a function (here `loss.run_computes`): the
  program is the function, as stated for users. -/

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
