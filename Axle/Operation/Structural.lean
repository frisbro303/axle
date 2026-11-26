import Axle.Operation.Rounding

/-! # Operations that move entries

`swap`, `reshape`, `broadcast`, `concat`, `slice`, `updateSlice`: each output entry is one input
entry, chosen by a selector. They are exact in floating point, and an input's error bound moves
with its entries. -/

namespace Axle

/-! ## Selectors: which input entry each output entry is -/

/-- `swap`: exchange the last two groups of dimensions. -/
def swapSel (a x y : Shape) (o : Index (a ++ y ++ x)) : Index (a ++ x ++ y) :=
  let ay := Index.fst x o
  Index.append y (Index.append x (Index.fst y ay) (Index.snd x o)) (Index.snd y ay)

/-- `reshape`: the same entries in row-major order. -/
def reshapeSel (s t : Shape) (h : s.size = t.size) (o : Index t) : Index s :=
  (Index.equivFin s).symm (finCongr h.symm (Index.equivFin t o))

/-- `broadcast`: copies along new leading dimensions. -/
def broadcastSel (p s : Shape) (o : Index (p ++ s)) : Index s := Index.snd s o

/-- The start of a block of width `w` in `n`, clamped to fit. -/
def clampOffset (n w k : ℕ) : ℕ := min k (n - w)

theorem clampOffset_add_lt {n w k r : ℕ} (h : w ≤ n) (hr : r < w) : clampOffset n w k + r < n := by
  unfold clampOffset; omega

/-- `slice`: the block of width `w` along the leading dimension, from offset `k`. -/
def sliceSel (n w : ℕ) (s : Shape) (h : w ≤ n) (k : ℕ) (o : Index (w :: s)) : Index (n :: s) :=
  (⟨clampOffset n w k + o.1.val, clampOffset_add_lt h o.1.isLt⟩, o.2)

/-- `concat`: `x` above `y` along the leading dimension. -/
def concatSel (a b : ℕ) (s : Shape) (o : Index ((a + b) :: s)) : Index (a :: s) ⊕ Index (b :: s) :=
  if h : o.1.val < a then .inl (⟨o.1.val, h⟩, o.2) else .inr (⟨o.1.val - a, by omega⟩, o.2)

/-- `updateSlice`: `x` with the block from offset `k` replaced by `y`. -/
def updateSliceSel (n w : ℕ) (s : Shape) (k : ℕ) (o : Index (n :: s)) :
    Index (n :: s) ⊕ Index (w :: s) :=
  if hr : clampOffset n w k ≤ o.1.val ∧ o.1.val < clampOffset n w k + w then
    .inr (⟨o.1.val - clampOffset n w k, by omega⟩, o.2)
  else .inl o

/-- Which entries of an `n × n` matrix the lower (or upper) triangle keeps. -/
def triKeep (n : ℕ) (lower : Bool) (o : Index [n, n]) : Bool :=
  if lower then decide (o.2.1.val ≤ o.1.val) else decide (o.1.val ≤ o.2.1.val)

/-- `triangle`: which entries of a batch of `n × n` matrices it keeps. -/
def triangleKeep (b : Shape) (n : ℕ) (lower : Bool) (o : Index (b ++ [n, n])) : Bool :=
  triKeep n lower (Index.snd [n, n] o)

/-- The entries where `keep` holds; `0` elsewhere. -/
def maskMeaning {s : Shape} (keep : Index s → Bool) (v : Value s) : Value s :=
  fun o => if keep o then v o else 0

/-- The value a two-input selector picks. -/
def pick₂ {s₁ s₂ : Shape} {α : Type} (x : Index s₁ → α) (y : Index s₂ → α) :
    Index s₁ ⊕ Index s₂ → α
  | .inl i => x i
  | .inr j => y j

/-! ## Rounding: exact, errors move with the entries -/

/-- A one-input operation whose output entry `o` is input entry `sel ι o`. -/
def Rounding.moves₁ (k : ℕ) (s t : Shape) (sel : (Fin k → ℕ) → Index t → Index s) :
    Rounding k [s] [t] (fun ι v => (fun o => v.1 (sel ι o), ())) where
  allowed _ ι X C := ∀ o, C.1 o = X.1 (sel ι o)
  dimSafe _ := True
  dataSafe _ _ _ := True
  bound _ ι _ E := (fun o => E.1 (sel ι o), ())
  bound_nonneg _ _ _ ι _ E hE := ⟨fun o => hE.1 _, trivial⟩
  law _ _ _ ι X x E C hC hX _ := ⟨fun o => by rw [hC o]; exact hX.1 _, trivial⟩

/-- A two-input operation whose output entry `o` is the entry `sel ι o` of one of its inputs. -/
def Rounding.moves₂ (k : ℕ) (s₁ s₂ t : Shape) (sel : (Fin k → ℕ) → Index t → Index s₁ ⊕ Index s₂) :
    Rounding k [s₁, s₂] [t] (fun ι v => (fun o => pick₂ v.1 v.2.1 (sel ι o), ())) where
  allowed _ ι X C := ∀ o, C.1 o = pick₂ X.1 X.2.1 (sel ι o)
  dimSafe _ := True
  dataSafe _ _ _ := True
  bound _ ι _ E := (fun o => pick₂ E.1 E.2.1 (sel ι o), ())
  bound_nonneg _ _ _ ι _ E hE := ⟨fun o => by
    show 0 ≤ pick₂ E.1 E.2.1 (sel ι o)
    generalize sel ι o = q
    cases q with
    | inl i => exact hE.1 i
    | inr j => exact hE.2.1 j, trivial⟩
  law _ _ _ ι X x E C hC hX _ := ⟨fun o => by
    rw [hC o]
    show |pick₂ X.1 X.2.1 (sel ι o) - pick₂ x.1 x.2.1 (sel ι o)| ≤ pick₂ E.1 E.2.1 (sel ι o)
    generalize sel ι o = q
    cases q with
    | inl i => exact hX.1 i
    | inr j => exact hX.2.1 j, trivial⟩

/-- An operation keeping some entries and setting the others to `0`: exact. -/
def Rounding.masks₁ (s : Shape) (keep : Index s → Bool) :
    Rounding 0 [s] [s] (fun _ v => (maskMeaning keep v.1, ())) where
  allowed _ _ X C := ∀ o, C.1 o = maskMeaning keep X.1 o
  dimSafe _ := True
  dataSafe _ _ _ := True
  bound _ _ _ E := (maskMeaning keep E.1, ())
  bound_nonneg _ _ _ _ _ E hE := ⟨fun o => by
    unfold maskMeaning; split
    · exact hE.1 o
    · exact le_rfl, trivial⟩
  law _ _ _ _ X x E C hC hX _ := ⟨fun o => by
    rw [hC o]; unfold maskMeaning; split
    · exact hX.1 o
    · simp, trivial⟩

end Axle
