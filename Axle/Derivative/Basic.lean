import Axle.Term.Build

/-! # Derivatives of operations

For each differentiable operation: where it is differentiable (`defined`), its derivative
(`jvp`, the change of its results for a change `dx` of its inputs), and its gradient rule (`rule`:
a small program computing the input cotangents from the output cotangents). The laws: `jvp` is
the derivative, and `rule` is its adjoint for the entrywise inner product. Reverse mode for whole
programs (`Axle/Derivative/Reverse.lean`) is built from these. -/

namespace Axle

/-- The entrywise inner product `Σ aᵢ bᵢ` of values. -/
def Values.dot : (ss : List Shape) → Values ss → Values ss → ℝ
  | [], _, _ => 0
  | _ :: ss, a, b => (∑ i, a.1 i * b.1 i) + Values.dot ss a.2 b.2

/-- A curve of values whose entries have derivatives `dx` at `0`. -/
def Values.HasDeriv : (ss : List Shape) → (ℝ → Values ss) → Values ss → Prop
  | [], _, _ => True
  | _ :: ss, x, (d, ds) =>
    (∀ i, HasDerivAt (fun τ => (x τ).1 i) (d i) 0) ∧ Values.HasDeriv ss (fun τ => (x τ).2) ds

/-- **The derivative of an operation**, with its laws. -/
structure Derivative {ins outs : List Shape} (o : Op ins outs) where
  /-- Where the operation is differentiable. -/
  defined : (Fin o.indices → ℕ) → Values ins → Prop
  /-- The change of the results for a change `dx` of the inputs at `x`. -/
  jvp : (Fin o.indices → ℕ) → Values ins → Values ins → Values outs
  /-- `jvp` is the derivative. -/
  jvpLaw : ∀ ι (x : ℝ → Values ins) dx, Values.HasDeriv ins x dx → defined ι (x 0) →
    Values.HasDeriv outs (fun τ => o.meaning ι (x τ)) (jvp ι (x 0) dx)
  /-- The gradient: input cotangents from inputs `x` and output cotangents `y`. -/
  vjp : (Fin o.indices → ℕ) → Values ins → Values outs → Values ins
  /-- `vjp` is the adjoint of `jvp`. -/
  adjoint : ∀ ι x y dx, defined ι x →
    Values.dot outs y (jvp ι x dx) = Values.dot ins (vjp ι x y) dx

/-- Unfolds the inner products in an adjoint law to sums over entries. -/
macro "adjoint_tac" : tactic => `(tactic| (
  simp only [Values.dot, Term.meaning, Op.meaning, Args.get, Env.push, add_zero];
  try simp only [← Finset.sum_add_distrib];
  try refine Finset.sum_congr rfl fun i _ => ?_))

/-! ## Entrywise operations -/

theorem hasDerivAt_abs_comp {f : ℝ → ℝ} {f' : ℝ} (hf : HasDerivAt f f' 0) (h0 : f 0 ≠ 0) :
    HasDerivAt (fun τ => |f τ|) ((if 0 ≤ f 0 then 1 else -1) * f') 0 := by
  rcases lt_or_gt_of_ne h0 with hneg | hpos
  · have hev : (fun τ => |f τ|) =ᶠ[nhds 0] fun τ => -f τ := by
      filter_upwards [hf.continuousAt.eventually (gt_mem_nhds hneg)] with τ hτ
      exact abs_of_neg hτ
    simpa [not_le.mpr hneg] using hf.neg.congr_of_eventuallyEq hev
  · have hev : (fun τ => |f τ|) =ᶠ[nhds 0] f := by
      filter_upwards [hf.continuousAt.eventually (lt_mem_nhds hpos)] with τ hτ
      exact abs_of_pos hτ
    simpa [hpos.le] using hf.congr_of_eventuallyEq hev

theorem hasDerivAt_sign_comp {f : ℝ → ℝ} {f' : ℝ} (hf : HasDerivAt f f' 0) (h0 : f 0 ≠ 0) :
    HasDerivAt (fun τ => if 0 ≤ f τ then (1 : ℝ) else -1) 0 0 := by
  have hev : (fun τ => if 0 ≤ f τ then (1 : ℝ) else -1) =ᶠ[nhds 0]
      fun _ => if 0 ≤ f 0 then 1 else -1 := by
    rcases lt_or_gt_of_ne h0 with hneg | hpos
    · filter_upwards [hf.continuousAt.eventually (gt_mem_nhds hneg)] with τ hτ
      simp [not_le.mpr hτ, not_le.mpr hneg]
    · filter_upwards [hf.continuousAt.eventually (lt_mem_nhds hpos)] with τ hτ
      simp [hτ.le, hpos.le]
  exact (hasDerivAt_const _ _).congr_of_eventuallyEq hev

end Axle
