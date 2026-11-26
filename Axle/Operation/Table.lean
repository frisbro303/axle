import Axle.Operation.Elementwise
import Axle.Operation.Contract
import Axle.Operation.Structural
import Axle.Operation.Constant
import Axle.Operation.Factorization

/-! # Every operation's meaning and rounding rule

One `match` each, collecting the definitions from the operations' own files. A new operation
(a new constructor of `Op`) fails to build here until it is given both. -/

namespace Axle

/-- The run-time offset of `slice` and `updateSlice`. -/
def offset0 {k : ℕ} (ι : Fin k → ℕ) : ℕ := if h : 0 < k then ι ⟨0, h⟩ else 0

/-- **What an operation means**: its exact result on exact inputs, given its run-time indices. -/
noncomputable def Op.meaning : {ins outs : List Shape} → (op : Op ins outs) →
    (Fin op.indices → ℕ) → Values ins → Values outs
  | _, _, .constant s c, _, _ => (constantMeaning s c, ())
  | _, _, .identity n, _, _ => (identityMeaning n, ())
  | _, _, .add _, _, v => (fun i => v.1 i + v.2.1 i, ())
  | _, _, .multiply _, _, v => (fun i => v.1 i * v.2.1 i, ())
  | _, _, .negate _, _, v => (fun i => -v.1 i, ())
  | _, _, .divide _, _, v => (fun i => v.1 i / v.2.1 i, ())
  | _, _, .sqrt _, _, v => (fun i => Real.sqrt (v.1 i), ())
  | _, _, .abs _, _, v => (fun i => |v.1 i|, ())
  | _, _, .sign _, _, v => (fun i => if 0 ≤ v.1 i then 1 else -1, ())
  | _, _, .contract b m k n, _, v => (contractMeaning b m k n v.1 v.2.1, ())
  | _, _, .sum s t, _, v => (sumMeaning s t v.1, ())
  | _, _, .swap a x y, _, v => (fun o => v.1 (swapSel a x y o), ())
  | _, _, .reshape s t h, _, v => (fun o => v.1 (reshapeSel s t h o), ())
  | _, _, .broadcast p s, _, v => (fun o => v.1 (broadcastSel p s o), ())
  | _, _, .triangle b n lower, _, v => (maskMeaning (triangleKeep b n lower) v.1, ())
  | _, _, .concat a b s, _, v => (fun o => pick₂ v.1 v.2.1 (concatSel a b s o), ())
  | _, _, .slice n w s h, ι, v => (fun o => v.1 (sliceSel n w s h (offset0 ι) o), ())
  | _, _, .updateSlice n w s _, ι, v =>
    (fun o => pick₂ v.1 v.2.1 (updateSliceSel n w s (offset0 ι) o), ())
  | _, _, .cholesky b n, _, v => (batched₁ b (choleskyMeaning n) v.1, ())
  | _, _, .solveLower b n k, _, v => (batched₂ b (solveLowerMeaning n k) v.1 v.2.1, ())
  | _, _, .solveUpper b n k, _, v => (batched₂ b (solveUpperMeaning n k) v.1 v.2.1, ())
  | _, _, .qr b m n _, _, v =>
    (batched₁ b (fun A => (qrMeaning m n A).1) v.1, batched₁ b (fun A => (qrMeaning m n A).2) v.1, ())
  | _, _, .eigh b n, _, v =>
    (batched₁ b (fun A => (eighMeaning n A).1) v.1, batched₁ b (fun A => (eighMeaning n A).2) v.1, ())

/-- **How an operation rounds in `Float32`**, with a proven error bound; `none` for XLA's
factorizations, whose results are checked by certificates instead. -/
noncomputable def Op.rounding : {ins outs : List Shape} → (op : Op ins outs) →
    Option (Rounding op.indices ins outs op.meaning)
  | _, _, .constant s c => some (constantRounding s c)
  | _, _, .identity n => some (identityRounding n)
  | _, _, .add s => some (addRounding s)
  | _, _, .multiply s => some (multiplyRounding s)
  | _, _, .negate s => some (negateRounding s)
  | _, _, .divide s => some (divideRounding s)
  | _, _, .sqrt s => some (sqrtRounding s)
  | _, _, .abs s => some (absRounding s)
  | _, _, .sign s => some (signRounding s)
  | _, _, .contract b m k n => some (contractRounding b m k n)
  | _, _, .sum s t => some (sumRounding s t)
  | _, _, .swap a x y => some (Rounding.moves₁ 0 _ _ fun _ => swapSel a x y)
  | _, _, .reshape s t h => some (Rounding.moves₁ 0 _ _ fun _ => reshapeSel s t h)
  | _, _, .broadcast p s => some (Rounding.moves₁ 0 _ _ fun _ => broadcastSel p s)
  | _, _, .triangle b n lower => some (Rounding.masks₁ (b ++ [n, n]) (triangleKeep b n lower))
  | _, _, .concat a b s => some (Rounding.moves₂ 0 _ _ _ fun _ => concatSel a b s)
  | _, _, .slice n w s h => some (Rounding.moves₁ 1 _ _ fun ι => sliceSel n w s h (offset0 ι))
  | _, _, .updateSlice n w s _ =>
    some (Rounding.moves₂ 1 _ _ _ fun ι => updateSliceSel n w s (offset0 ι))
  | _, _, .cholesky .. => none
  | _, _, .solveLower .. => none
  | _, _, .solveUpper .. => none
  | _, _, .qr .. => none
  | _, _, .eigh .. => none

end Axle
