import Axle.Program.Api
import Axle.Derivative.Gradient

/-! # Gradients of programs

`grad f` is the gradient of a scalar program `f`, itself a program (it runs on XLA and can be
used inside other programs). `grad_correct`: it is the derivative of `meaning f`. -/

namespace Axle

/-- **The gradient of `f` at `A`**, as a program (reverse mode). -/
def grad {s : Shape} (f : Expr s → Scalar) (A : Expr s) : Expr s :=
  match compileFn f with
  | some t =>
    match gradTerm t with
    | some g => .call g (.cons A .nil)
    | none => Expr.const s 0
  | none => Expr.const s 0

/-- `f` compiles to a program whose operations are all differentiable everywhere (no loops,
divisions, roots, `abs`, `sign`, solves, factorizations): then `grad_correct` needs no further
condition. Decidable. -/
def Op.smoothEverywhere {ins outs : List Shape} : Op ins outs → Bool
  | .constant .. | .identity _ | .add _ | .multiply _ | .negate _ | .contract .. | .sum ..
  | .swap .. | .broadcast .. | .reshape .. | .triangle .. | .concat .. | .slice .. | .updateSlice .. =>
    true
  | _ => false

def Term.smoothEverywhere : {Γ : Scope} → {r : List Shape} → Term Γ r → Bool
  | _, _, .ret _ => true
  | _, _, .op o _ _ body => o.smoothEverywhere && body.smoothEverywhere
  | _, _, .loop .. => false

theorem Term.defined_of_smoothEverywhere {Γ : Scope} {r : List Shape} (t : Term Γ r)
    (h : t.smoothEverywhere) : ∀ ρ, t.Defined ρ := by
  induction t with
  | ret _ => intro; trivial
  | op o ι xs body ih =>
    simp only [Term.smoothEverywhere, Bool.and_eq_true] at h
    intro ρ
    refine ⟨?_, ih h.2 _⟩
    cases o <;> simp_all [Op.smoothEverywhere, Op.derivative, constDerivative, addDerivative,
      multiplyDerivative, negateDerivative, contractDerivative, sumDerivative, swapDerivative,
      broadcastDerivative, reshapeDerivative, triangleDerivative, concatDerivative, sliceDerivative,
      updateSliceDerivative]
  | loop => simp [Term.smoothEverywhere] at h

/-- `f` is differentiable at `A`: its compiled program's operations are. -/
def Smooth {s : Shape} (f : Expr s → Scalar) (A : Value s) : Prop :=
  ∀ t, compileFn f = some t → t.Defined (Env.ofValues ((A, ()) : Values [s]))

/-- `f` uses only operations differentiable everywhere (decidable). -/
def SmoothEverywhere {s : Shape} (f : Expr s → Scalar) : Bool :=
  match compileFn f with
  | some t => t.smoothEverywhere
  | none => false

theorem Smooth.of_smoothEverywhere {s : Shape} {f : Expr s → Scalar}
    (h : SmoothEverywhere f = true) (A : Value s) : Smooth f A := by
  intro t ht
  unfold SmoothEverywhere at h
  rw [ht] at h
  exact Term.defined_of_smoothEverywhere t h _

/-- `f` has a gradient program (it compiles, without loops). Decidable. -/
def HasGradient {s : Shape} (f : Expr s → Scalar) : Bool :=
  match compileFn f with
  | some t => (gradTerm t).isSome
  | none => false

/-- **`grad` computes the gradient.** At every point `A` where `f` is differentiable, and in
every direction `D`, the derivative of `τ ↦ meaning f (A + τ D)` at `0` is `Σᵢ (∇f(A))ᵢ Dᵢ`, where
`∇f(A)` is `meaning (grad f) A`. -/
theorem grad_correct {s : Shape} (f : Expr s → Scalar) (A D : Value s)
    (hs : Smooth f A) (hg : HasGradient f = true := by decide) :
    HasDerivAt (fun τ => meaning (ins := [s]) (out := []) f (Values.single fun i => A i + τ * D i) ())
      (∑ i, meaning (ins := [s]) (out := s) (grad f) (Values.single A) i * D i) 0 := by
  unfold HasGradient at hg
  split at hg
  · next t ht =>
    obtain ⟨g, hgt⟩ := Option.isSome_iff_exists.mp hg
    have key := gradTerm_correct t hgt ((A, ()) : Values [s]) ((D, ()) : Values [s]) (hs t ht)
    have hf : ∀ τ, meaning (ins := [s]) (out := []) f (Values.single fun i => A i + τ * D i) () =
        (t.meaning (Env.ofValues (Values.line [s] (A, ()) (D, ()) τ))).1 () := by
      intro τ
      rw [compileFn_meaning f ht]; rfl
    have hgrad : meaning (ins := [s]) (out := s) (grad f) (Values.single A) =
        (g.meaning (Env.ofValues ((A, ()) : Values [s]))).1 := by
      show (grad f (.arg (.input 0))).eval _ = _
      simp only [grad, ht, hgt]
      simp [Expr.eval, Exprs.eval, inputEnv, NEnv.set, Env.ofValues, Values.single]
    rw [funext hf, hgrad]
    convert key using 1
    show _ = (∑ i, (g.meaning (Env.ofValues ((A, ()) : Values [s]))).1 i * D i) + 0
    rw [add_zero]
  · simp at hg

end Axle
