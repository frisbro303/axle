import Axle.Operation.Table

/-! # Operations in certificates

A certificate checks computed results with a short program (a residual such as `Q R - A`). Such a
check may use the operations whose rounding is bounded relative to their size: `add`, `multiply`,
`negate`, `abs`, `contract`, `sum`, the constants, and the operations that move entries. For each:

* `majorant`: the same operation on absolute values (`negate` becomes `abs`, `constant c` becomes
  `constant |c|`), which bounds the size of the exact result;
* `amp`: how much it amplifies relative error, depending only on shapes;
* `certLaw`: its error is at most `amp - 1` times the majorant. -/

namespace Axle

/-- Whether an operation may be used in a certificate check. -/
def Op.checkable {ins outs : List Shape} : Op ins outs → Bool
  | .constant .. | .identity _ | .add _ | .multiply _ | .negate _ | .abs _ | .contract .. | .sum ..
  | .swap .. | .reshape .. | .broadcast .. | .concat .. | .slice .. | .updateSlice ..
  | .triangle .. => true
  | .divide _ | .sqrt _ | .sign _ | .cholesky .. | .solveLower .. | .solveUpper .. | .qr .. | .eigh .. =>
    false

/-- The operation on absolute values. -/
def Op.majorant {ins outs : List Shape} : Op ins outs → Op ins outs
  | .constant s c => .constant s |c|
  | .negate s => .abs s
  | o => o

theorem Op.indices_majorant {ins outs : List Shape} (o : Op ins outs) :
    o.majorant.indices = o.indices := by
  cases o <;> rfl

/-- Amplification factors, one per tensor. -/
def Ampl : List Shape → Type
  | [] => Unit
  | _ :: ss => ℝ × Ampl ss

/-- `|x| ≤ X` entrywise. -/
def Values.Major : (ss : List Shape) → Values ss → Values ss → Prop
  | [], _, _ => True
  | _ :: ss, (x, xs), (X, Xs) => (∀ i, |x i| ≤ X i) ∧ Values.Major ss xs Xs

/-- Errors `E` relative to majorants `X`: `0 ≤ E ≤ (α - 1) X`, with `α ≥ 1`. -/
def Values.RelErr : (ss : List Shape) → Values ss → Values ss → Ampl ss → Prop
  | [], _, _, _ => True
  | _ :: ss, (E, Es), (X, Xs), (α, αs) =>
    1 ≤ α ∧ (∀ i, 0 ≤ E i ∧ E i ≤ (α - 1) * X i) ∧ Values.RelErr ss Es Xs αs

/-- How much an operation amplifies relative error. -/
noncomputable def Op.amp (u : ℝ) {ins outs : List Shape} : Op ins outs → Ampl ins → Ampl outs
  | .constant _ _, _ => (1 + 2 * u, ())
  | .add _, (α, β, ()) => ((1 + u) * max α β, ())
  | .multiply _, (α, β, ()) => ((1 + u) * (α * β), ())
  | .negate _, (α, ()) => (α, ())
  | .abs _, (α, ()) => (α, ())
  | .contract _ _ k _, (α, β, ()) => ((1 + gamma u k.size) * (α * β), ())
  | .sum _ t, (α, ()) => ((1 + gamma u t.size) * α, ())
  | .swap .., (α, ()) => (α, ())
  | .reshape .., (α, ()) => (α, ())
  | .broadcast .., (α, ()) => (α, ())
  | .slice .., (α, ()) => (α, ())
  | .triangle .., (α, ()) => (α, ())
  | .concat .., (α, β, ()) => (max α β, ())
  | .updateSlice .., (α, β, ()) => (max α β, ())
  | .identity _, _ => (1, ())
  | .divide _, _ => (1, ())
  | .sqrt _, _ => (1, ())
  | .sign _, _ => (1, ())
  | .cholesky .., _ => (1, ())
  | .solveLower .., _ => (1, ())
  | .solveUpper .., _ => (1, ())
  | .qr .., _ => (1, 1, ())
  | .eigh .., _ => (1, 1, ())

/-- **The certificate law of an operation**: on inputs bounded by majorants `X` and with errors
`E` relative to them, the exact result is bounded by the majorant operation, and the rounding
error relative to that by `amp`. -/
def Op.CertLaw (u : ℝ) {ins outs : List Shape} (o : Op ins outs) : Prop :=
  o.checkable → ∀ R, o.rounding = some R → R.dimSafe u →
    ∀ (ι : Fin o.indices → ℕ) (x X E : Values ins) (α : Ampl ins),
      Values.Major ins x X → Values.RelErr ins E X α →
      Values.Major outs (o.meaning ι x)
          (o.majorant.meaning (fun j => ι (Fin.cast o.indices_majorant j)) X) ∧
        Values.RelErr outs (R.bound u ι x E)
          (o.majorant.meaning (fun j => ι (Fin.cast o.indices_majorant j)) X) (o.amp u α) ∧
        R.dataSafe ι x E

/-! ## The laws -/

theorem prodErr_le_amp {x Ex y Ey X Y α β : ℝ} (hα : 1 ≤ α) (hβ : 1 ≤ β)
    (hx : |x| ≤ X) (hEx0 : 0 ≤ Ex) (hEx : Ex ≤ (α - 1) * X)
    (hy : |y| ≤ Y) (hEy0 : 0 ≤ Ey) (hEy : Ey ≤ (β - 1) * Y) :
    prodErr x Ex y Ey ≤ (α * β - 1) * (X * Y) := by
  have hX : 0 ≤ X := (abs_nonneg x).trans hx
  have hY : 0 ≤ Y := (abs_nonneg y).trans hy
  have h1 : Ex * (|y| + Ey) ≤ ((α - 1) * X) * (β * Y) :=
    mul_le_mul hEx (by nlinarith) (by positivity) (by nlinarith)
  have h2 : |x| * Ey ≤ X * ((β - 1) * Y) := mul_le_mul hx hEy hEy0 hX
  unfold prodErr
  nlinarith

theorem prodErr_nonneg {x Ex y Ey : ℝ} (hEx : 0 ≤ Ex) (hEy : 0 ≤ Ey) : 0 ≤ prodErr x Ex y Ey := by
  unfold prodErr; positivity

theorem one_le_mul_amp {u α β : ℝ} (hu : 0 ≤ u) (hα : 1 ≤ α) (hβ : 1 ≤ β) :
    1 ≤ (1 + u) * (α * β) := by
  have : 1 ≤ α * β := by nlinarith
  nlinarith

/-- A sum of majorized terms is majorized by the sum of the majorants. -/
theorem abs_sum_le_of_major {ι : Type*} [Fintype ι] {x X : ι → ℝ} (h : ∀ i, |x i| ≤ X i) :
    |∑ i, x i| ≤ ∑ i, X i :=
  (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => h i)

theorem pick₂_major {s₁ s₂ : Shape} {x₁ X₁ : Value s₁} {x₂ X₂ : Value s₂}
    (h₁ : ∀ i, |x₁ i| ≤ X₁ i) (h₂ : ∀ i, |x₂ i| ≤ X₂ i) (q : Index s₁ ⊕ Index s₂) :
    |pick₂ x₁ x₂ q| ≤ pick₂ X₁ X₂ q := by
  cases q with
  | inl i => exact h₁ i
  | inr j => exact h₂ j

theorem pick₂_relErr {s₁ s₂ : Shape} {E₁ X₁ x₁ : Value s₁} {E₂ X₂ x₂ : Value s₂} {α β : ℝ}
    (hα : 1 ≤ α) (hβ : 1 ≤ β) (hx₁ : ∀ i, |x₁ i| ≤ X₁ i) (hx₂ : ∀ i, |x₂ i| ≤ X₂ i)
    (h₁ : ∀ i, 0 ≤ E₁ i ∧ E₁ i ≤ (α - 1) * X₁ i) (h₂ : ∀ i, 0 ≤ E₂ i ∧ E₂ i ≤ (β - 1) * X₂ i)
    (q : Index s₁ ⊕ Index s₂) :
    0 ≤ pick₂ E₁ E₂ q ∧ pick₂ E₁ E₂ q ≤ (max α β - 1) * pick₂ X₁ X₂ q := by
  cases q with
  | inl i => exact ⟨(h₁ i).1, (h₁ i).2.trans (mul_le_mul_of_nonneg_right
      (by linarith [le_max_left α β]) ((abs_nonneg _).trans (hx₁ i)))⟩
  | inr j => exact ⟨(h₂ j).1, (h₂ j).2.trans (mul_le_mul_of_nonneg_right
      (by linarith [le_max_right α β]) ((abs_nonneg _).trans (hx₂ j)))⟩

theorem Op.certLaw (u : ℝ) (hu : 0 ≤ u) {ins outs : List Shape} : ∀ o : Op ins outs, o.CertLaw u
  | .constant s c => fun _ R hR _ ι x X E α _ _ => by
    obtain rfl := Option.some.inj hR
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨by linarith, fun i => ⟨by positivity, ?_⟩, trivial⟩, trivial⟩
    · simp [Op.majorant, Op.meaning, constantMeaning]
    · simp [Op.majorant, Op.meaning, constantMeaning, constantRounding, Op.amp]
  | .identity n => fun _ R hR _ ι x X E α _ _ => by
    obtain rfl := Option.some.inj hR
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨le_rfl, fun i => ⟨le_rfl, by simp [identityRounding]⟩, trivial⟩,
      trivial⟩
    exact le_of_eq (abs_of_nonneg (by
      simp only [identityMeaning, Value.ofMatrix, Matrix.one_apply]; split_ifs <;> norm_num))
  | .add s => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, β, ⟨⟩⟩ := α
    have hα := hE.1; have hEa := hE.2.1; have hβ := hE.2.2.1; have hEb := hE.2.2.2.1
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨?_, fun i => ⟨?_, ?_⟩, trivial⟩, fun _ => trivial⟩
    · exact (abs_add_le _ _).trans (add_le_add (hx.1 i) (hx.2.1 i))
    · nlinarith [le_max_left α β]
    · have := (hEa i).1; have := (hEb i).1
      simp only [addRounding, Rounding.rounded₂]; positivity
    · have hX := (abs_nonneg _).trans (hx.1 i)
      have hY := (abs_nonneg _).trans (hx.2.1 i)
      have hxy := (abs_add_le (x.1 i) (x.2.1 i)).trans (add_le_add (hx.1 i) (hx.2.1 i))
      have h1 : (α - 1) * X.1 i ≤ (max α β - 1) * X.1 i :=
        mul_le_mul_of_nonneg_right (by linarith [le_max_left α β]) hX
      have h2 : (β - 1) * X.2.1 i ≤ (max α β - 1) * X.2.1 i :=
        mul_le_mul_of_nonneg_right (by linarith [le_max_right α β]) hY
      have := (hEa i).2; have := (hEb i).2
      simp only [addRounding, Rounding.rounded₂, Op.majorant, Op.meaning, Op.amp]
      nlinarith
  | .multiply s => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, β, ⟨⟩⟩ := α
    have hα := hE.1; have hEa := hE.2.1; have hβ := hE.2.2.1; have hEb := hE.2.2.2.1
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨one_le_mul_amp hu hα hβ, fun i => ⟨?_, ?_⟩, trivial⟩,
      fun _ => trivial⟩
    · show |x.1 i * x.2.1 i| ≤ X.1 i * X.2.1 i
      rw [abs_mul]
      exact mul_le_mul (hx.1 i) (hx.2.1 i) (abs_nonneg _) ((abs_nonneg _).trans (hx.1 i))
    · have := prodErr_nonneg (x := x.1 i) (y := x.2.1 i) (hEa i).1 (hEb i).1
      simp only [multiplyRounding, Rounding.rounded₂]; positivity
    · have hp := prodErr_le_amp hα hβ (hx.1 i) (hEa i).1 (hEa i).2 (hx.2.1 i) (hEb i).1 (hEb i).2
      have hxy : |x.1 i * x.2.1 i| ≤ X.1 i * X.2.1 i := by
        rw [abs_mul]; exact mul_le_mul (hx.1 i) (hx.2.1 i) (abs_nonneg _) ((abs_nonneg _).trans (hx.1 i))
      simp only [multiplyRounding, Rounding.rounded₂, Op.majorant, Op.meaning, Op.amp]
      nlinarith
  | .negate s => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, ⟨⟩⟩ := α
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨hE.1, fun i => ?_, trivial⟩, fun _ => trivial⟩
    · simp only [Op.majorant, Op.meaning, abs_neg]
      rw [abs_of_nonneg ((abs_nonneg _).trans (hx.1 i))]; exact hx.1 i
    · simp only [Op.majorant, Op.meaning, negateRounding, Rounding.exact₁, Op.amp]
      rw [abs_of_nonneg ((abs_nonneg _).trans (hx.1 i))]; exact hE.2.1 i
  | .abs s => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, ⟨⟩⟩ := α
    refine ⟨⟨fun i => ?_, trivial⟩, ⟨hE.1, fun i => ?_, trivial⟩, fun _ => trivial⟩
    · simp only [Op.majorant, Op.meaning, abs_abs]
      rw [abs_of_nonneg ((abs_nonneg _).trans (hx.1 i))]; exact hx.1 i
    · simp only [Op.majorant, Op.meaning, absRounding, Rounding.exact₁, Op.amp]
      rw [abs_of_nonneg ((abs_nonneg _).trans (hx.1 i))]; exact hE.2.1 i
  | .contract b m k n => fun _ R hR hd ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, β, ⟨⟩⟩ := α
    have hα := hE.1; have hEa := hE.2.1; have hβ := hE.2.2.1; have hEb := hE.2.2.2.1
    have hγ : 0 ≤ gamma u k.size := gamma_nonneg hu hd
    refine ⟨⟨fun o => ?_, trivial⟩, ⟨?_, fun o => ⟨?_, ?_⟩, trivial⟩, trivial⟩
    · exact abs_sum_le_of_major fun l => by
        rw [abs_mul]; exact mul_le_mul (hx.1 _) (hx.2.1 _) (abs_nonneg _) ((abs_nonneg _).trans (hx.1 _))
    · have : 1 ≤ α * β := by nlinarith
      nlinarith
    · simp only [contractRounding]
      have h1 := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) =>
        prodErr_nonneg (x := x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
          (y := x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2))
          (hEa (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)).1
          (hEb (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)).1
      have h2 : 0 ≤ ∑ l : Index k, |x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)| *
          |x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)| :=
        Finset.sum_nonneg fun l _ => by positivity
      positivity
    · simp only [contractRounding, Op.majorant, Op.meaning, contractMeaning, Op.amp]
      set S := ∑ l : Index k, X.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l) *
        X.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)
      have hP : ∑ l : Index k, prodErr (x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
          (E.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
          (x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2))
          (E.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)) ≤ (α * β - 1) * S := by
        rw [Finset.mul_sum]
        exact Finset.sum_le_sum fun l _ => prodErr_le_amp hα hβ (hx.1 _) (hEa _).1 (hEa _).2
          (hx.2.1 _) (hEb _).1 (hEb _).2
      have hA : ∑ l : Index k, |x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)| *
          |x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)| ≤ S :=
        Finset.sum_le_sum fun l _ =>
          mul_le_mul (hx.1 _) (hx.2.1 _) (abs_nonneg _) ((abs_nonneg _).trans (hx.1 _))
      have hP0 := Finset.sum_nonneg fun l (_ : l ∈ Finset.univ) =>
        prodErr_nonneg (x := x.1 (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l))
          (y := x.2.1 (contractRight (Index.split3 o).1 l (Index.split3 o).2.2))
          (hEa (contractLeft (Index.split3 o).1 (Index.split3 o).2.1 l)).1
          (hEb (contractRight (Index.split3 o).1 l (Index.split3 o).2.2)).1
      have hαβ : 1 ≤ α * β := by nlinarith
      have h3 := mul_le_mul_of_nonneg_left (add_le_add hA hP) hγ
      nlinarith
  | .sum s t => fun _ R hR hd ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, ⟨⟩⟩ := α
    have hα := hE.1; have hEa := hE.2.1
    have hγ : 0 ≤ gamma u t.size := gamma_nonneg hu hd
    refine ⟨⟨fun i => abs_sum_le_of_major fun j => hx.1 _, trivial⟩, ⟨?_, fun i => ⟨?_, ?_⟩, trivial⟩,
      trivial⟩
    · nlinarith
    · simp only [sumRounding]
      have h1 := Finset.sum_nonneg fun j (_ : j ∈ (Finset.univ : Finset (Index t))) =>
        (hEa (Index.append t i j)).1
      have h2 : 0 ≤ ∑ j : Index t, |x.1 (Index.append t i j)| :=
        Finset.sum_nonneg fun j _ => abs_nonneg _
      positivity
    · simp only [sumRounding, Op.majorant, Op.meaning, sumMeaning, Op.amp]
      set S := ∑ j : Index t, X.1 (Index.append t i j)
      have hE1 : ∑ j : Index t, E.1 (Index.append t i j) ≤ (α - 1) * S := by
        rw [Finset.mul_sum]; exact Finset.sum_le_sum fun j _ => (hEa _).2
      have hA : ∑ j : Index t, |x.1 (Index.append t i j)| ≤ S :=
        Finset.sum_le_sum fun j _ => hx.1 _
      have hE0 := Finset.sum_nonneg fun j (_ : j ∈ (Finset.univ : Finset (Index t))) =>
        (hEa (Index.append t i j)).1
      have h3 := mul_le_mul_of_nonneg_left (add_le_add hA hE1) hγ
      nlinarith
  | .swap .. | .reshape .. | .broadcast .. | .slice .. => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, ⟨⟩⟩ := α
    exact ⟨⟨fun o => hx.1 _, trivial⟩, ⟨hE.1, fun o => hE.2.1 _, trivial⟩, trivial⟩
  | .triangle .. => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, ⟨⟩⟩ := α
    refine ⟨⟨fun o => ?_, trivial⟩, ⟨hE.1, fun o => ?_, trivial⟩, trivial⟩
    · show |maskMeaning _ x.1 o| ≤ maskMeaning _ X.1 o
      unfold maskMeaning; split
      · exact hx.1 o
      · simp
    · show 0 ≤ maskMeaning _ E.1 o ∧ maskMeaning _ E.1 o ≤ (α - 1) * maskMeaning _ X.1 o
      unfold maskMeaning; split
      · exact hE.2.1 o
      · simp
  | .concat .. | .updateSlice .. => fun _ R hR _ ι x X E α hx hE => by
    obtain rfl := Option.some.inj hR
    obtain ⟨α, β, ⟨⟩⟩ := α
    exact ⟨⟨fun o => pick₂_major hx.1 hx.2.1 _, trivial⟩,
      ⟨hE.1.trans (le_max_left _ _), fun o => pick₂_relErr hE.1 hE.2.2.1 hx.1 hx.2.1 hE.2.1 hE.2.2.2.1 _,
        trivial⟩, trivial⟩
  | .divide _ | .sqrt _ | .sign _ | .cholesky .. | .solveLower .. | .solveUpper .. | .qr .. | .eigh .. =>
    fun h => by simp [Op.checkable] at h

end Axle
