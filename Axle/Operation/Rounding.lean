import Axle.Operation.Op
import Axle.Float.Sums

/-! # How an operation rounds

What `Float32` hardware may return for an operation, and a proven bound on how far that is from
the exact meaning. Factorizations computed by XLA (`qr`, `eigh`, …) have no such rule: their
results are checked afterwards by certificates instead. -/

namespace Axle

/-- Float inputs (as reals) `X` within `E` of exact inputs `x`, entrywise. -/
def Values.Close : (ss : List Shape) → Values ss → Values ss → Values ss → Prop
  | [], _, _, _ => True
  | _ :: ss, (X, Xs), (x, xs), (E, Es) => (∀ i, |X i - x i| ≤ E i) ∧ Values.Close ss Xs xs Es

/-- All entries of every tensor are nonnegative. -/
def Values.Nonneg : (ss : List Shape) → Values ss → Prop
  | [], _ => True
  | _ :: ss, (E, Es) => (∀ i, 0 ≤ E i) ∧ Values.Nonneg ss Es

/-- How an operation with `k` run-time indices rounds in `Float32`.

* `allowed u ι X C`: `C` is a result the hardware may return on float inputs `X` (as reals);
* `dimSafe u`, `dataSafe ι x E`: side conditions (on shapes; on exact inputs and their errors);
* `bound u ι x E`: an entrywise bound on the error of any allowed result, from the exact inputs
  `x` and the inputs' own errors `E`;
* `law`: every allowed result is within `bound` of the meaning. -/
structure Rounding (k : ℕ) (ins outs : List Shape)
    (meaning : (Fin k → ℕ) → Values ins → Values outs) where
  allowed : ℝ → (Fin k → ℕ) → Values ins → Values outs → Prop
  dimSafe : ℝ → Prop
  dataSafe : (Fin k → ℕ) → Values ins → Values ins → Prop
  bound : ℝ → (Fin k → ℕ) → Values ins → Values ins → Values outs
  bound_nonneg : ∀ u, 0 ≤ u → dimSafe u → ∀ ι x E, Values.Nonneg ins E →
    Values.Nonneg outs (bound u ι x E)
  law : ∀ u, 0 ≤ u → dimSafe u → ∀ ι X x E C, allowed u ι X C → Values.Close ins X x E →
    dataSafe ι x E → Values.Close outs C (meaning ι x) (bound u ι x E)

end Axle
