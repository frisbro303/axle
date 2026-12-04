import Mathlib.Analysis.Calculus.FDeriv.Pi
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.Calculus.Deriv.Inv
import Axle.Compile.Notation

/-! # Gradients

`∇ f x` is the gradient of `f` at `x`, defined from Mathlib's derivative: the tensor `g` with
`⟪v, g⟫ = fderiv ℝ f x v` for every `v`, for the dot product of tensors (`Dot`). `@[axle]` computes it
by reverse-mode differentiation, as a Mathlib term: `HasRev h x A` says that `A` is the backward
step of `h` at `x`, so that `A ct acc` adds to `acc` the transpose of `h`'s derivative applied to the
cotangent `ct`. There is one rule per operation (`rev_add`, `rev_dot`, …), each proven from Mathlib's
derivatives, and `HasRev.nabla` turns the backward step of `f` into its gradient. -/

namespace Axle

open scoped Matrix

/-- **A dot product** of tensors, with which gradients are tensors: bilinear, symmetric and
nondegenerate, so that each linear functional `L` is `⟪·, riesz L⟫`. -/
class Dot (E : Type) [NormedAddCommGroup E] [NormedSpace ℝ E] where
  /-- The dot product. -/
  dot : E → E → ℝ
  /-- It is additive. -/
  dot_add : ∀ a b c, dot (a + b) c = dot a c + dot b c
  /-- It is homogeneous. -/
  dot_smul : ∀ (r : ℝ) a b, dot (r • a) b = r * dot a b
  /-- It is symmetric. -/
  dot_comm : ∀ a b, dot a b = dot b a
  /-- The tensor of a linear functional. -/
  riesz : (E →L[ℝ] ℝ) → E
  /-- Each linear functional is the dot product with its tensor. -/
  dot_riesz : ∀ L v, dot v (riesz L) = L v
  /-- Tensors with the same dot products are equal. -/
  ext : ∀ a b, (∀ v, dot v a = dot v b) → a = b

namespace Dot

variable {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E]

/-- The dot product is additive on the right. -/
theorem dot_add_right (a b c : E) : dot a (b + c) = dot a b + dot a c := by
  rw [dot_comm, dot_add, dot_comm b, dot_comm c]

/-- The dot product is homogeneous on the right. -/
theorem dot_smul_right (r : ℝ) (a b : E) : dot a (r • b) = r * dot a b := by
  rw [dot_comm, dot_smul, dot_comm]

/-- The dot product with `0` on the left is `0`. -/
theorem dot_zero_left (b : E) : dot 0 b = 0 := by
  simpa using dot_smul (0 : ℝ) (0 : E) b

/-- The dot product with `0` on the right is `0`. -/
theorem dot_zero_right (a : E) : dot a 0 = 0 := by
  rw [dot_comm, dot_zero_left]

/-- The dot product with a negation on the right. -/
theorem dot_neg_right (a b : E) : dot a (-b) = -dot a b := by
  rw [← neg_one_smul ℝ b, dot_smul_right]; ring

/-- The dot product with a sum on the right. -/
theorem dot_sum_right {ι : Type} (s : Finset ι) (a : E) (g : ι → E) :
    dot a (∑ i ∈ s, g i) = ∑ i ∈ s, dot a (g i) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [dot_zero_right]
  | insert i s hi ih => rw [Finset.sum_insert hi, Finset.sum_insert hi, dot_add_right, ih]

end Dot

open Dot

noncomputable instance : Dot ℝ where
  dot a b := a * b
  dot_add _ _ _ := add_mul _ _ _
  dot_smul _ _ _ := mul_assoc _ _ _
  dot_comm _ _ := mul_comm _ _
  riesz L := L 1
  dot_riesz L v := by
    show v * L 1 = L v
    rw [← smul_eq_mul, ← L.map_smul, smul_eq_mul, mul_one]
  ext a b h := by simpa using h 1

/-- The dot product of numbers is their product. -/
theorem dot_real (a b : ℝ) : dot a b = a * b := rfl

noncomputable instance {n : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E] :
    Dot (Fin n → E) where
  dot a b := ∑ i, dot (a i) (b i)
  dot_add a b c := by simp [dot_add, Finset.sum_add_distrib]
  dot_smul r a b := by simp [dot_smul, Finset.mul_sum]
  dot_comm a b := by simp [dot_comm]
  riesz L i := riesz (L.comp (ContinuousLinearMap.single ℝ (fun _ => E) i))
  dot_riesz L v := by
    simp only [dot_riesz, ContinuousLinearMap.comp_apply, ContinuousLinearMap.single_apply]
    rw [← map_sum, Finset.univ_sum_single]
  ext a b h := by
    funext i
    refine Dot.ext _ _ fun w => ?_
    have key : ∀ c : Fin n → E, ∑ j, dot ((Pi.single i w : Fin n → E) j) (c j) = dot w (c i) := by
      intro c
      rw [Finset.sum_eq_single i (fun j _ hj => by simp [hj, dot_zero_left])
        (by simp)]
      simp
    have := h (Pi.single i w)
    rwa [key, key] at this

/-- The dot product of vectors, and of tensors of higher rank, is the sum of the dot products of
their entries. -/
theorem dot_pi {n : ℕ} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E]
    (a b : Fin n → E) : dot a b = ∑ i, dot (a i) (b i) := rfl

/-- Matrices are normed as Mathlib's `Fin m → Fin n → ℝ`, the largest entry. -/
noncomputable instance {m n : ℕ} : NormedAddCommGroup (Matrix (Fin m) (Fin n) ℝ) :=
  Pi.normedAddCommGroup

/-- Matrices are a normed space as Mathlib's `Fin m → Fin n → ℝ`. -/
noncomputable instance {m n : ℕ} : NormedSpace ℝ (Matrix (Fin m) (Fin n) ℝ) := Pi.normedSpace

/-- The dot product of matrices, the sum of the products of their entries. -/
noncomputable instance {m n : ℕ} : Dot (Matrix (Fin m) (Fin n) ℝ) :=
  inferInstanceAs (Dot (Fin m → Fin n → ℝ))

/-- The dot product of matrices is the sum of the dot products of their rows. -/
theorem dot_matrix {m n : ℕ} (a b : Matrix (Fin m) (Fin n) ℝ) : dot a b = ∑ i, dot (a i) (b i) :=
  rfl

variable {W E : Type} [NormedAddCommGroup W] [NormedSpace ℝ W] [Dot W]
  [NormedAddCommGroup E] [NormedSpace ℝ E] [Dot E]

/-- `∇ f x` is the gradient of `f` at `x`: the tensor whose dot product with each `v` is the
derivative of `f` along `v`. Where `f` is not differentiable, Mathlib's derivative, and so the
gradient, is `0`. -/
noncomputable def nabla (f : W → ℝ) (x : W) : W := riesz (fderiv ℝ f x)

@[inherit_doc nabla]
notation "∇" => nabla

/-- **What `∇` is**: its dot product with each `v` is the derivative of `f` along `v`. With the dot
products of `dot_real` and `dot_pi`, this determines it (`Dot.ext`). -/
theorem dot_nabla (f : W → ℝ) (x v : W) : dot v (∇ f x) = fderiv ℝ f x v := dot_riesz _ _

/-- On vectors, `∇ f x` at `j` is the derivative of `f` along the unit vector `j`. -/
theorem nabla_vector {n : ℕ} (f : (Fin n → ℝ) → ℝ) (x : Fin n → ℝ) :
    ∇ f x = fun j => fderiv ℝ f x (Pi.single j 1) := rfl

/-- **`A` is the backward step of `h` at `x`**: `h` has a derivative `L` at `x`, and `A ct acc` is
`acc` plus the transpose of `L` applied to `ct`. -/
def HasRev (h : W → E) (x : W) (A : E → W → W) : Prop :=
  ∃ L : W →L[ℝ] E, HasFDerivAt h L x ∧ ∀ v ct acc, dot v (A ct acc) = dot v acc + dot (L v) ct

/-- **The gradient is the backward step from `1`.** -/
theorem HasRev.nabla {f : W → ℝ} {x : W} {A : ℝ → W → W} (h : HasRev f x A) : ∇ f x = A 1 0 := by
  obtain ⟨L, hL, hA⟩ := h
  refine Dot.ext _ _ fun v => ?_
  rw [Axle.nabla, hL.fderiv, dot_riesz, hA, dot_zero_right, dot_real]
  ring

/-- The backward step of the variable adds the cotangent. -/
theorem rev_id (x : W) : HasRev (fun w : W => w) x (fun ct acc => acc + ct) :=
  ⟨ContinuousLinearMap.id ℝ W, hasFDerivAt_id x, by intros; simp [dot_add_right]⟩

/-- The backward step of a constant adds nothing. -/
theorem rev_const (c : E) (x : W) : HasRev (fun _ : W => c) x (fun _ acc => acc) :=
  ⟨0, hasFDerivAt_const c x, by intros; simp [dot_zero_left]⟩

/-- The backward step of `f + g` is that of `g` after that of `f`, each with the same cotangent. -/
theorem rev_add {f g : W → E} {x : W} {A B : E → W → W} (hf : HasRev f x A) (hg : HasRev g x B) :
    HasRev (fun w => f w + g w) x (fun ct acc => B ct (A ct acc)) := by
  obtain ⟨L, hL, hA⟩ := hf
  obtain ⟨M, hM, hB⟩ := hg
  refine ⟨L + M, hL.fun_add hM, fun v ct acc => ?_⟩
  rw [hB, hA, add_apply, dot_add]; ring

/-- The backward step of `f - g`: `f`'s with the cotangent, `g`'s with its negation. -/
theorem rev_sub {f g : W → E} {x : W} {A B : E → W → W} (hf : HasRev f x A) (hg : HasRev g x B) :
    HasRev (fun w => f w - g w) x (fun ct acc => B (-ct) (A ct acc)) := by
  obtain ⟨L, hL, hA⟩ := hf
  obtain ⟨M, hM, hB⟩ := hg
  refine ⟨L - M, hL.fun_sub hM, fun v ct acc => ?_⟩
  rw [hB, hA, sub_apply, sub_eq_add_neg, dot_add, dot_neg_right,
    ← neg_one_smul ℝ (M v), dot_smul]; ring

/-- The backward step of `-f` is `f`'s with the cotangent negated. -/
theorem rev_neg {f : W → E} {x : W} {A : E → W → W} (hf : HasRev f x A) :
    HasRev (fun w => -f w) x (fun ct acc => A (-ct) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨-L, hL.fun_neg, fun v ct acc => ?_⟩
  rw [hA, dot_neg_right, neg_apply, ← neg_one_smul ℝ (L v), dot_smul]; ring

/-- The backward step of `c • f`: `c`'s with `⟪ct, f x⟫`, `f`'s with `c x • ct`. -/
theorem rev_smul {c : W → ℝ} {f : W → E} {x : W} {A : ℝ → W → W} {B : E → W → W}
    (hc : HasRev c x A) (hf : HasRev f x B) :
    HasRev (fun w => c w • f w) x (fun ct acc => B (c x • ct) (A (dot (f x) ct) acc)) := by
  obtain ⟨L, hL, hA⟩ := hc
  obtain ⟨M, hM, hB⟩ := hf
  refine ⟨c x • M + L.smulRight (f x), hL.fun_smul hM, fun v ct acc => ?_⟩
  simp only [hB, hA, dot_smul_right, add_apply,
    smul_apply, ContinuousLinearMap.smulRight_apply, dot_add, dot_smul, dot_real]
  ring

/-- The backward step of `Real.exp (f w)` is `f`'s with `ct · Real.exp (f x)`. -/
theorem rev_exp {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) :
    HasRev (fun w => Real.exp (f w)) x (fun ct acc => A (ct * Real.exp (f x)) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨Real.exp (f x) • L, hL.exp, fun v ct acc => ?_⟩
  simp only [hA, dot_real, smul_apply, smul_eq_mul]; ring

/-- The backward step of `Real.sqrt (f w)`, where `f x ≠ 0`, is `f`'s with `ct / (2 √(f x))`. -/
theorem rev_sqrt {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) (h : f x ≠ 0) :
    HasRev (fun w => Real.sqrt (f w)) x (fun ct acc => A (ct / (2 * Real.sqrt (f x))) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨(1 / (2 * Real.sqrt (f x))) • L, hL.sqrt h, fun v ct acc => ?_⟩
  simp only [hA, dot_real, smul_apply, smul_eq_mul]; ring

/-- The backward step of `|f w|`, where `f x ≠ 0`, is `f`'s with `ct · f x / |f x|`. -/
theorem rev_abs {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) (h : f x ≠ 0) :
    HasRev (fun w => |f w|) x (fun ct acc => A (ct * (f x / |f x|)) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨(SignType.sign (f x) : ℝ) • L, hL.abs h, fun v ct acc => ?_⟩
  have hs : (SignType.sign (f x) : ℝ) = f x / |f x| := by
    rcases h.lt_or_gt with h | h
    · simp [h, abs_of_neg h, h.ne]
    · simp [h, abs_of_pos h, h.ne']
  simp only [hA, dot_real, smul_apply, smul_eq_mul, hs]; ring

/-- The backward step of `f w ^ 2` is `f`'s with `ct · 2 f x`. -/
theorem rev_sq {f : W → ℝ} {x : W} {A : ℝ → W → W} (hf : HasRev f x A) :
    HasRev (fun w => f w ^ 2) x (fun ct acc => A (ct * (2 * f x)) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨(2 • f x ^ (2 - 1)) • L, hL.pow 2, fun v ct acc => ?_⟩
  simp only [hA, dot_real, smul_apply, smul_eq_mul, nsmul_eq_mul]; ring

/-- The backward step of `f w ^ n`, for `n = m + 1`, is `f`'s with `ct · c · f x ^ m`, where `c` is
`n` as a real number. -/
theorem rev_pow {f : W → ℝ} {x : W} {A : ℝ → W → W} (n m : ℕ) (c : ℝ) (hn : n = m + 1)
    (hc : (n : ℝ) = c) (hf : HasRev f x A) :
    HasRev (fun w => f w ^ n) x (fun ct acc => A (ct * (c * f x ^ m)) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨(n • f x ^ (n - 1)) • L, hL.pow n, fun v ct acc => ?_⟩
  subst hn hc
  simp only [hA, dot_real, smul_apply, smul_eq_mul, nsmul_eq_mul, Nat.add_sub_cancel]; ring

/-- The backward step of `f w / g w`, where `g x ≠ 0`: `f`'s with `ct / g x`, `g`'s with
`-(ct · f x / g x ^ 2)`. -/
theorem rev_div {f g : W → ℝ} {x : W} {A B : ℝ → W → W} (hf : HasRev f x A) (hg : HasRev g x B)
    (h : g x ≠ 0) :
    HasRev (fun w => f w / g w) x
      (fun ct acc => B (-(ct * f x / g x ^ 2)) (A (ct / g x) acc)) := by
  obtain ⟨L, hL, hA⟩ := hf
  obtain ⟨M, hM, hB⟩ := hg
  have hi := (hasFDerivAt_inv h).comp x hM
  refine ⟨_, (hL.fun_mul hi).congr_of_eventuallyEq
    (Filter.Eventually.of_forall fun w => div_eq_mul_inv (f w) (g w)), fun v ct acc => ?_⟩
  simp only [hB, hA, dot_real, add_apply, smul_apply,
    ContinuousLinearMap.comp_apply, ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul,
    Function.comp_apply]
  field_simp
  ring

omit [Dot W] [Dot E] in
/-- The derivative of an entry. -/
theorem hasFDerivAt_entry {n : ℕ} {f : W → Fin n → E} {L : W →L[ℝ] Fin n → E} {x : W}
    (hf : HasFDerivAt f L x) (i : Fin n) :
    HasFDerivAt (fun w => f w i) ((ContinuousLinearMap.proj i).comp L) x := by
  have := (hasFDerivAt_apply (𝕜 := ℝ) i (f x)).comp x hf
  exact this

/-- The backward step of the entry `f w i` is `f`'s with the cotangent at `i` and `0` elsewhere. -/
theorem rev_apply {n : ℕ} {f : W → Fin n → E} {x : W} {A : (Fin n → E) → W → W}
    (hf : HasRev f x A) (i : Fin n) :
    HasRev (fun w => f w i) x
      (fun ct acc => A (fun j => (1 : Matrix (Fin n) (Fin n) ℝ) j i • ct) acc) := by
  obtain ⟨L, hL, hA⟩ := hf
  refine ⟨_, hasFDerivAt_entry hL i, fun v ct acc => ?_⟩
  rw [hA, dot_pi, Finset.sum_eq_single i (fun j _ hj => by
    simp [hj, dot_zero_right]) (by simp)]
  simp

/-- The one-hot cotangents of `rev_apply`, summed, are the cotangent itself. -/
theorem sum_one_smul {n : ℕ} {F : Type} [AddCommGroup F] [Module ℝ F] (c : Fin n → F) (j : Fin n) :
    ∑ i, (1 : Matrix (Fin n) (Fin n) ℝ) j i • c i = c j := by
  simp [Matrix.one_apply, ite_smul]

/-- A sum of matrices at an entry, which `Pi.add_apply` does not match, applied to two indices. -/
theorem add_apply₂ {m n : ℕ} (f g : Fin m → Fin n → ℝ) (a : Fin m) (b : Fin n) :
    (f + g) a b = f a b + g a b := rfl

/-- The zero matrix at an entry. -/
theorem zero_apply₂ {m n : ℕ} (a : Fin m) (b : Fin n) : (0 : Fin m → Fin n → ℝ) a b = 0 := rfl

/-- A sum of products at an entry is the product of the sum, so that the sum reaches the one-hot
cotangents (`sum_one_smul`). -/
theorem sum_mulVec_apply {m n k : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (v : Fin k → Fin n → ℝ)
    (a : Fin m) : ∑ i, (M *ᵥ v i) a = (M *ᵥ fun j => ∑ i, v i j) a := by
  rw [← Finset.sum_apply, ← Matrix.mulVec_sum, Finset.sum_fn]

/-- The backward step of the tensor with entries `f i w` adds the backward steps of its entries,
each with its entry of the cotangent. -/
theorem rev_pi {n : ℕ} {f : Fin n → W → E} {x : W} {A : Fin n → E → W → W}
    (hf : ∀ i, HasRev (f i) x (A i)) :
    HasRev (fun w i => f i w) x (fun ct acc => acc + ∑ i, A i (ct i) 0) := by
  choose L hL hA using hf
  refine ⟨ContinuousLinearMap.pi L, hasFDerivAt_pi.2 hL, fun v ct acc => ?_⟩
  simp only [dot_add_right, dot_sum_right, hA, dot_zero_right, zero_add, dot_pi,
    ContinuousLinearMap.pi_apply]

/-- The backward step of `∑ i, f i w` adds the backward steps of its terms, each with the cotangent.
-/
theorem rev_sum {n : ℕ} {f : Fin n → W → ℝ} {x : W} {A : Fin n → ℝ → W → W}
    (hf : ∀ i, HasRev (f i) x (A i)) :
    HasRev (fun w => ∑ i, f i w) x (fun ct acc => acc + ∑ i, A i ct 0) := by
  choose L hL hA using hf
  refine ⟨∑ i, L i, HasFDerivAt.fun_sum fun i _ => hL i, fun v ct acc => ?_⟩
  simp only [dot_add_right, dot_sum_right, hA, dot_zero_right, zero_add, dot_real,
    sum_apply, Finset.sum_mul]

/-- The backward step of `⟪f w, g w⟫`: `f`'s with `ct • g x`, `g`'s with `ct • f x`. -/
theorem rev_dot {n : ℕ} {f g : W → Fin n → ℝ} {x : W} {A B : (Fin n → ℝ) → W → W}
    (hf : HasRev f x A) (hg : HasRev g x B) :
    HasRev (fun w => f w ⬝ᵥ g w) x (fun ct acc => B (ct • f x) (A (ct • g x) acc)) := by
  obtain ⟨L, hL, hA⟩ := hf
  obtain ⟨M, hM, hB⟩ := hg
  refine ⟨_, HasFDerivAt.fun_sum fun i _ => (hasFDerivAt_entry hL i).fun_mul (hasFDerivAt_entry hM i),
    fun v ct acc => ?_⟩
  simp only [hB, hA, dot_pi, dot_real, sum_apply, add_apply,
    smul_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply,
    smul_eq_mul, Pi.smul_apply, Finset.sum_mul]
  rw [add_assoc, ← Finset.sum_add_distrib]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- The product of matrices, of tensors of rank two. -/
local notation:70 a " ⬝ₘ " b => @HMul.hMul (Matrix _ _ ℝ) (Matrix _ _ ℝ) (Matrix _ _ ℝ) _ a b

/-- A sum of products at an entry is the product of the sum. -/
theorem sum_mul_apply {m n p k : ℕ} (M : Fin m → Fin n → ℝ) (N : Fin k → Fin n → Fin p → ℝ)
    (a : Fin m) (b : Fin p) : ∑ i, (M ⬝ₘ N i) a b = (M ⬝ₘ fun j l => ∑ i, N i j l) a b := by
  change ∑ i, ∑ j, M a j * N i j b = ∑ j, M a j * ∑ i, N i j b
  simp only [Finset.mul_sum]
  exact Finset.sum_comm

/-- A sum of products at an entry is the product of the sum. -/
theorem sum_apply_mul {m n p k : ℕ} (N : Fin k → Fin m → Fin n → ℝ) (M : Fin n → Fin p → ℝ)
    (a : Fin m) (b : Fin p) : ∑ i, (N i ⬝ₘ M) a b = ((fun j l => ∑ i, N i j l) ⬝ₘ M) a b := by
  change ∑ i, ∑ j, N i a j * M j b = ∑ j, (∑ i, N i a j) * M j b
  simp only [Finset.sum_mul]
  exact Finset.sum_comm

/-- The sums of the backward step of a matrix times a vector. -/
private theorem mulVec_sums {m n : ℕ} (Lv M : Fin m → Fin n → ℝ) (Kv u : Fin n → ℝ)
    (ct : Fin m → ℝ) :
    ∑ i, ∑ j, Lv i j * (ct i * u j) + ∑ j, Kv j * (∑ i, M i j * ct i) =
      ∑ i, (∑ j, M i j * Kv j + ∑ j, u j * Lv i j) * ct i := by
  simp only [Finset.mul_sum, Finset.sum_mul, add_mul, Finset.sum_add_distrib]
  rw [add_comm, Finset.sum_comm (s := Finset.univ) (t := Finset.univ)
    (f := fun j i => Kv j * (M i j * ct i))]
  congr 1 <;> refine Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

/-- The sums of the backward step of a product of matrices. -/
private theorem mul_sums {m k n : ℕ} (Lv M : Fin m → Fin k → ℝ) (Kv N : Fin k → Fin n → ℝ)
    (ct : Fin m → Fin n → ℝ) :
    ∑ i, ∑ j, Lv i j * (∑ l, ct i l * N j l) + ∑ j, ∑ l, Kv j l * (∑ i, M i j * ct i l) =
      ∑ i, ∑ l, (∑ j, (M i j * Kv j l + N j l * Lv i j)) * ct i l := by
  open Finset in
  have h1 : ∑ j, ∑ l, Kv j l * (∑ i, M i j * ct i l) = ∑ i, ∑ l, ∑ j, M i j * Kv j l * ct i l :=
    calc ∑ j, ∑ l, Kv j l * (∑ i, M i j * ct i l) = ∑ j, ∑ i, ∑ l, M i j * Kv j l * ct i l := by
          refine sum_congr rfl fun j _ => ?_
          rw [sum_comm]; simp only [mul_sum]
          exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
      _ = _ := by rw [sum_comm]; exact sum_congr rfl fun _ _ => sum_comm
  open Finset in
  have h2 : ∑ i, ∑ j, Lv i j * (∑ l, ct i l * N j l) = ∑ i, ∑ l, ∑ j, N j l * Lv i j * ct i l := by
    refine sum_congr rfl fun i _ => ?_
    simp only [mul_sum]; rw [sum_comm]
    exact sum_congr rfl fun _ _ => sum_congr rfl fun _ _ => by ring
  rw [h1, h2, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [Finset.sum_mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- The backward step of `M w *ᵥ u w`: `M`'s with the outer product of the cotangent and `u x`,
`u`'s with `(M x)ᵀ *ᵥ ct`. -/
theorem rev_mulVec {m n : ℕ} {M : W → Fin m → Fin n → ℝ} {u : W → Fin n → ℝ} {x : W}
    {A : (Fin m → Fin n → ℝ) → W → W} {B : (Fin n → ℝ) → W → W}
    (hM : HasRev M x A) (hu : HasRev u x B) :
    HasRev (fun w => Matrix.mulVec (M w) (u w)) x
      (fun ct acc => B (Matrix.mulVec (Matrix.transpose (M x)) ct) (A (fun i j => ct i * u x j) acc)) := by
  obtain ⟨L, hL, hA⟩ := hM
  obtain ⟨K, hK, hB⟩ := hu
  have hd := hasFDerivAt_pi.2 fun i => HasFDerivAt.fun_sum (u := Finset.univ) fun j _ =>
    (hasFDerivAt_entry (hasFDerivAt_entry hL i) j).fun_mul (hasFDerivAt_entry hK j)
  refine ⟨_, hd, fun v ct acc => ?_⟩
  rw [hB, hA]
  simp only [dot_pi, dot_real, ContinuousLinearMap.pi_apply, sum_apply, add_apply,
    smul_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply, smul_eq_mul,
    Matrix.mulVec, dotProduct, Matrix.transpose, Matrix.of_apply]
  rw [add_assoc, mulVec_sums]
  exact congrArg _ (Finset.sum_congr rfl fun i _ => by rw [Finset.sum_add_distrib])

/-- The backward step of `M w * N w`: `M`'s with `ct * (N x)ᵀ`, `N`'s with `(M x)ᵀ * ct`. -/
theorem rev_mul {m k n : ℕ} {M : W → Fin m → Fin k → ℝ} {N : W → Fin k → Fin n → ℝ}
    {x : W} {A : (Fin m → Fin k → ℝ) → W → W} {B : (Fin k → Fin n → ℝ) → W → W}
    (hM : HasRev M x A) (hN : HasRev N x B) :
    HasRev (fun w i l => (M w ⬝ₘ N w) i l) x
      (fun ct acc => B (fun j l => (Matrix.transpose (M x) ⬝ₘ ct) j l)
        (A (fun i j => (ct ⬝ₘ Matrix.transpose (N x)) i j) acc)) := by
  obtain ⟨L, hL, hA⟩ := hM
  obtain ⟨K, hK, hB⟩ := hN
  have hd := hasFDerivAt_pi.2 fun i => hasFDerivAt_pi.2 fun l =>
    HasFDerivAt.fun_sum (u := Finset.univ) fun j _ =>
      (hasFDerivAt_entry (hasFDerivAt_entry hL i) j).fun_mul
        (hasFDerivAt_entry (hasFDerivAt_entry hK j) l)
  refine ⟨_, hd, fun v ct acc => ?_⟩
  have e1 : (fun j l => (Matrix.transpose (M x) ⬝ₘ ct) j l) = fun j l => ∑ i, M x i j * ct i l :=
    rfl
  have e2 : (fun i j => (ct ⬝ₘ Matrix.transpose (N x)) i j) = fun i j => ∑ l, ct i l * N x j l :=
    rfl
  beta_reduce
  erw [e1, e2, hB, hA]
  simp only [dot_pi, dot_real, ContinuousLinearMap.pi_apply, sum_apply, add_apply,
    smul_apply, ContinuousLinearMap.comp_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  rw [add_assoc, mul_sums]

/-- The backward step of `(M w)ᵀ` is `M`'s with the cotangent transposed. -/
theorem rev_transpose {m n : ℕ} {M : W → Fin m → Fin n → ℝ} {x : W}
    {A : (Fin m → Fin n → ℝ) → W → W} (hM : HasRev M x A) :
    HasRev (fun w j i => M w i j) x (fun ct acc => A (fun i j => ct j i) acc) := by
  obtain ⟨L, hL, hA⟩ := hM
  have hd := hasFDerivAt_pi.2 fun j => hasFDerivAt_pi.2 fun i =>
    hasFDerivAt_entry (hasFDerivAt_entry hL i) j
  refine ⟨_, hd, fun v ct acc => ?_⟩
  beta_reduce
  erw [hA]
  simp only [dot_pi, dot_real, ContinuousLinearMap.pi_apply, ContinuousLinearMap.comp_apply,
    ContinuousLinearMap.proj_apply]
  rw [Finset.sum_comm]

end Axle
