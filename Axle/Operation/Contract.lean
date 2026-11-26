import Axle.Operation.Rounding

/-! # Contraction and summation

`contract` (`dot_general`): `out[b, i, j] = Σₖ x[b, i, k] · y[b, k, j]`, and `sum`:
`out[i] = Σⱼ x[i, j]`. Both may be summed by the hardware in any order (`FlSum`), and their error
is bounded with Higham's `γₙ`, `n` the number of summed terms. -/

namespace Axle

theorem Index.card (s : Shape) : Fintype.card (Index s) = s.size := by
  simpa using Fintype.card_congr (Index.equivFin s)

/-! ## Contraction -/

/-- The position `[b, i, k]` of the first factor. -/
def contractLeft {b m k : Shape} (bi : Index b) (i : Index m) (l : Index k) : Index (b ++ m ++ k) :=
  Index.append k (Index.append m bi i) l

/-- The position `[b, k, j]` of the second factor. -/
def contractRight {b k n : Shape} (bi : Index b) (l : Index k) (j : Index n) : Index (b ++ k ++ n) :=
  Index.append n (Index.append k bi l) j

/-- The batch, row and column parts of an output position `[b, i, j]`. -/
def Index.split3 {b m n : Shape} (o : Index (b ++ m ++ n)) : Index b × Index m × Index n :=
  (Index.fst m (Index.fst n o), Index.snd m (Index.fst n o), Index.snd n o)

/-- The meaning of `contract`. -/
noncomputable def contractMeaning (b m k n : Shape) (x : Value (b ++ m ++ k))
    (y : Value (b ++ k ++ n)) : Value (b ++ m ++ n) := fun o =>
  let p := Index.split3 o
  ∑ l : Index k, x (contractLeft p.1 p.2.1 l) * y (contractRight p.1 l p.2.2)

/-- How `contract` rounds: each entry is any rounded sum of the exact products' rounded values. -/
noncomputable def contractRounding (b m k n : Shape) :
    Rounding 0 [b ++ m ++ k, b ++ k ++ n] [b ++ m ++ n]
      (fun _ v => (contractMeaning b m k n v.1 v.2.1, ())) where
  allowed u _ X C := ∀ o, let p := Index.split3 o
    FlSum u (fun l => X.1 (contractLeft p.1 p.2.1 l) * X.2.1 (contractRight p.1 l p.2.2))
      Finset.univ (C.1 o)
  dimSafe u := (k.size : ℝ) * u < 1
  dataSafe _ _ _ := True
  bound u _ x E := (fun o => let p := Index.split3 o
    (∑ l, prodErr (x.1 (contractLeft p.1 p.2.1 l)) (E.1 (contractLeft p.1 p.2.1 l))
        (x.2.1 (contractRight p.1 l p.2.2)) (E.2.1 (contractRight p.1 l p.2.2)))
      + gamma u k.size * (∑ l, |x.1 (contractLeft p.1 p.2.1 l)| * |x.2.1 (contractRight p.1 l p.2.2)|
        + ∑ l, prodErr (x.1 (contractLeft p.1 p.2.1 l)) (E.1 (contractLeft p.1 p.2.1 l))
            (x.2.1 (contractRight p.1 l p.2.2)) (E.2.1 (contractRight p.1 l p.2.2))), ())
  bound_nonneg u hu hd _ x E hE := ⟨fun o => by
    have hγ := gamma_nonneg hu hd
    have h1 : 0 ≤ ∑ l : Index k, prodErr (x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
        (E.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
        (x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2))
        (E.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)) :=
      Finset.sum_nonneg fun l _ => by
        unfold prodErr
        have := hE.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)
        have := hE.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)
        positivity
    have h2 : 0 ≤ ∑ l : Index k, |x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)| *
        |x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)| :=
      Finset.sum_nonneg fun l _ => by positivity
    positivity, trivial⟩
  law u hu hd _ X x E C hC hX _ := ⟨fun o => by
    have := FlSum.dot_error (hC o) hu (by rwa [Index.card]) (fun l => hX.1 _) (fun l => hX.2.1 _)
    rw [Index.card] at this
    exact this, trivial⟩

/-! ## Summation -/

/-- One entry of a float sum: approximate terms `X ≈ x`, summed in any order. -/
lemma FlSum.sum_error {ι : Type*} [Fintype ι] [DecidableEq ι] {u C : ℝ} {X x E : ι → ℝ}
    (hC : FlSum u X Finset.univ C) (hu : 0 ≤ u) (hn : (Fintype.card ι : ℝ) * u < 1)
    (hX : ∀ k, |X k - x k| ≤ E k) :
    |C - ∑ k, x k| ≤ ∑ k, E k + gamma u (Fintype.card ι) * (∑ k, |x k| + ∑ k, E k) := by
  have hsum := hC.error hu (by simpa using hn)
  simp only [Finset.card_univ] at hsum
  have hin : |∑ k, X k - ∑ k, x k| ≤ ∑ k, E k := by
    rw [← Finset.sum_sub_distrib]
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun k _ => hX k)
  have hmag : ∑ k, |X k| ≤ ∑ k, |x k| + ∑ k, E k := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun k _ => by
      have := abs_sub_abs_le_abs_sub (X k) (x k); linarith [hX k]
  have hm := mul_le_mul_of_nonneg_left hmag (gamma_nonneg hu hn)
  have htri := abs_sub_le C (∑ k, X k) (∑ k, x k)
  linarith

/-- The meaning of `sum`. -/
noncomputable def sumMeaning (s t : Shape) (x : Value (s ++ t)) : Value s := fun i =>
  ∑ j : Index t, x (Index.append t i j)

/-- How `sum` rounds: each entry is any rounded sum of its terms. -/
noncomputable def sumRounding (s t : Shape) :
    Rounding 0 [s ++ t] [s] (fun _ v => (sumMeaning s t v.1, ())) where
  allowed u _ X C := ∀ i, FlSum u (fun j => X.1 (Index.append t i j)) Finset.univ (C.1 i)
  dimSafe u := (t.size : ℝ) * u < 1
  dataSafe _ _ _ := True
  bound u _ x E := (fun i => ∑ j, E.1 (Index.append t i j)
    + gamma u t.size * (∑ j, |x.1 (Index.append t i j)| + ∑ j, E.1 (Index.append t i j)), ())
  bound_nonneg u hu hd _ x E hE := ⟨fun i => by
    have hγ := gamma_nonneg hu hd
    have h1 : 0 ≤ ∑ j : Index t, E.1 (Index.append t i j) := Finset.sum_nonneg fun j _ => hE.1 _
    have h2 : 0 ≤ ∑ j : Index t, |x.1 (Index.append t i j)| := Finset.sum_nonneg fun j _ => by
      positivity
    positivity, trivial⟩
  law u hu hd _ X x E C hC hX _ := ⟨fun i => by
    have := FlSum.sum_error (hC i) hu (by rwa [Index.card]) (fun j => hX.1 _)
    rw [Index.card] at this
    exact this, trivial⟩

end Axle
