import Axle.Program.Grad

/-! # Signs, and when the backward pass is exact

The backward pass computes the gradient wherever every operation is differentiable at its inputs
(`Smooth`), so where no absolute value, square root, sign or division meets a zero. Whether it does
depends on the inputs. `sgnOf` decides, for every input at once, that each entry of a program is
positive, nonnegative or nonzero, from constants, `exp`, squares, `‖x‖₂²`, and sums, products and
quotients, and `sgnOf_holds` proves it sound. `Gradable` uses it to decide a sufficient condition
for `Smooth` at every input (`Gradable.supported_smooth`), which `@[jit]` checks before it compiles
`∇`. -/

namespace Axle

open StableHLO

/-- What is known of every entry of a tensor, whatever the inputs: that it is positive,
nonnegative or nonzero, or nothing. -/
inductive Sgn where
  /-- Positive. -/
  | pos
  /-- Nonnegative. -/
  | nonneg
  /-- Nonzero. -/
  | nonzero
  /-- Nothing is known. -/
  | any
  deriving DecidableEq, Repr

namespace Sgn

/-- `x` is as `σ` says. -/
def Holds : Sgn → ℝ → Prop
  | pos, x => 0 < x
  | nonneg, x => 0 ≤ x
  | nonzero, x => x ≠ 0
  | any, _ => True

/-- Positive. -/
def isPos : Sgn → Bool
  | pos => true
  | _ => false

/-- Nonnegative, or positive. -/
def isNonneg : Sgn → Bool
  | pos | nonneg => true
  | _ => false

/-- Nonzero, or positive. -/
def isNonzero : Sgn → Bool
  | pos | nonzero => true
  | _ => false

theorem pos_of {σ : Sgn} {x : ℝ} (hσ : σ.isPos = true) (h : σ.Holds x) : 0 < x := by
  cases σ <;> simp_all [isPos, Holds]

theorem nonneg_of {σ : Sgn} {x : ℝ} (hσ : σ.isNonneg = true) (h : σ.Holds x) : 0 ≤ x := by
  cases σ <;> simp_all [isNonneg, Holds]
  exact le_of_lt h

theorem nonzero_of {σ : Sgn} {x : ℝ} (hσ : σ.isNonzero = true) (h : σ.Holds x) : x ≠ 0 := by
  cases σ <;> simp_all [isNonzero, Holds]
  exact ne_of_gt h

/-- What is known of `x` from whether it is known positive, nonnegative or nonzero. -/
def ofFacts (p n z : Bool) : Sgn :=
  if p then pos else if n then nonneg else if z then nonzero else any

theorem ofFacts_holds {p n z : Bool} {x : ℝ} (hp : p = true → 0 < x) (hn : n = true → 0 ≤ x)
    (hz : z = true → x ≠ 0) : (ofFacts p n z).Holds x := by
  unfold ofFacts
  split_ifs with h1 h2 h3
  · exact hp h1
  · exact hn h2
  · exact hz h3
  · trivial

/-- A rational constant. -/
def ofConst (q : ℚ) : Sgn := ofFacts (decide (0 < q)) (decide (0 ≤ q)) (q != 0)

theorem ofConst_holds (q : ℚ) : (ofConst q).Holds (q : ℝ) :=
  ofFacts_holds (fun h => by exact_mod_cast of_decide_eq_true h)
    (fun h => by exact_mod_cast of_decide_eq_true h) (fun h => by simpa using h)

/-- An entrywise function of one argument, applied to an argument known `σ`. -/
def unary : UnaryFn → Sgn → Sgn
  | .negate, σ => ofFacts false false σ.isNonzero
  | .abs, σ => ofFacts σ.isNonzero true σ.isNonzero
  | .sqrt, σ => ofFacts σ.isPos true σ.isPos
  | .exponential, _ => pos
  | .sign, σ => ofFacts σ.isPos σ.isNonneg σ.isNonzero

theorem unary_holds (f : UnaryFn) {σ : Sgn} {x : ℝ} (h : σ.Holds x) : (unary f σ).Holds (f.eval x) := by
  cases f with
  | negate => exact ofFacts_holds (by simp) (by simp) fun hz => neg_ne_zero.2 (nonzero_of hz h)
  | abs =>
    exact ofFacts_holds (fun hz => abs_pos.2 (nonzero_of hz h)) (fun _ => abs_nonneg x)
      (fun hz => abs_ne_zero.2 (nonzero_of hz h))
  | sqrt =>
    exact ofFacts_holds (fun hp => Real.sqrt_pos.2 (pos_of hp h)) (fun _ => Real.sqrt_nonneg x)
      (fun hp => (Real.sqrt_pos.2 (pos_of hp h)).ne')
  | exponential => exact Real.exp_pos x
  | sign =>
    refine ofFacts_holds (fun hp => ?_) (fun hn => ?_) (fun hz => ?_)
    · simp [UnaryFn.eval, sign_pos (pos_of hp h)]
    · rcases (nonneg_of hn h).lt_or_eq with h' | h'
      · simp [UnaryFn.eval, sign_pos h']
      · simp [UnaryFn.eval, ← h']
    · rcases lt_or_gt_of_ne (nonzero_of hz h) with h' | h'
      · simp [UnaryFn.eval, sign_neg h']
      · simp [UnaryFn.eval, sign_pos h']

/-- An entrywise function of two arguments, applied to arguments known `σ` and `τ`. -/
def binary : BinaryFn → Sgn → Sgn → Sgn
  | .add, σ, τ => ofFacts ((σ.isPos && τ.isNonneg) || (σ.isNonneg && τ.isPos))
      (σ.isNonneg && τ.isNonneg) false
  | .subtract, _, _ => any
  | .multiply, σ, τ => ofFacts (σ.isPos && τ.isPos) (σ.isNonneg && τ.isNonneg)
      (σ.isNonzero && τ.isNonzero)
  | .divide, σ, τ => ofFacts (σ.isPos && τ.isPos) (σ.isNonneg && τ.isNonneg)
      (σ.isNonzero && τ.isNonzero)

theorem binary_holds (f : BinaryFn) {σ τ : Sgn} {x y : ℝ} (hx : σ.Holds x) (hy : τ.Holds y) :
    (binary f σ τ).Holds (f.eval x y) := by
  cases f with
  | add =>
    refine ofFacts_holds (fun h => ?_) (fun h => ?_) (by simp)
    · simp only [Bool.or_eq_true, Bool.and_eq_true] at h
      rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
      · exact add_pos_of_pos_of_nonneg (pos_of h1 hx) (nonneg_of h2 hy)
      · exact add_pos_of_nonneg_of_pos (nonneg_of h1 hx) (pos_of h2 hy)
    · simp only [Bool.and_eq_true] at h
      exact add_nonneg (nonneg_of h.1 hx) (nonneg_of h.2 hy)
  | subtract => trivial
  | multiply =>
    refine ofFacts_holds (fun h => ?_) (fun h => ?_) (fun h => ?_) <;>
      simp only [Bool.and_eq_true] at h
    · exact mul_pos (pos_of h.1 hx) (pos_of h.2 hy)
    · exact mul_nonneg (nonneg_of h.1 hx) (nonneg_of h.2 hy)
    · exact mul_ne_zero (nonzero_of h.1 hx) (nonzero_of h.2 hy)
  | divide =>
    refine ofFacts_holds (fun h => ?_) (fun h => ?_) (fun h => ?_) <;>
      simp only [Bool.and_eq_true] at h
    · exact div_pos (pos_of h.1 hx) (pos_of h.2 hy)
    · exact div_nonneg (nonneg_of h.1 hx) (nonneg_of h.2 hy)
    · exact div_ne_zero (nonzero_of h.1 hx) (nonzero_of h.2 hy)

/-- A sum over the positions of a shape of size `n`, of terms known `σ`. -/
def sum (n : ℕ) (σ : Sgn) : Sgn := ofFacts (σ.isPos && decide (0 < n)) σ.isNonneg false

theorem sum_holds {t : Shape} {σ : Sgn} (f : Index t → ℝ) (h : ∀ j, σ.Holds (f j)) :
    (sum t.size σ).Holds (sumIdx f) := by
  rw [sumIdx_eq]
  refine ofFacts_holds (fun hp => ?_) (fun hn => Finset.sum_nonneg fun j _ => nonneg_of hn (h j))
    (by simp)
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hp
  have : Nonempty (Index t) := ⟨(Index.equivFin t).symm ⟨0, hp.2⟩⟩
  exact Finset.sum_pos (fun j _ => pos_of hp.1 (h j)) Finset.univ_nonempty

end Sgn

/-- What is known of the values that `share` names, by shape and name, the first of each. -/
abbrev Signs := List (Shape × Ident × Sgn)

/-- What `Γ` knows of the value named `n` at shape `s`. -/
def Signs.get : Signs → Shape → Ident → Sgn
  | [], _, _ => .any
  | (t, b, σ) :: Γ, s, n => if s = t ∧ n = b then σ else Signs.get Γ s n

/-- Every value `ρ` names is as `Γ` says. -/
def Signs.Holds (Γ : Signs) (ρ : NEnv) : Prop := ∀ s n i, (Γ.get s n).Holds (ρ.val s n i)

theorem Signs.holds_nil (ρ : NEnv) : Signs.Holds [] ρ := fun _ _ _ => trivial

theorem Signs.Holds.set {Γ : Signs} {ρ : NEnv} (h : Γ.Holds ρ) {t : Shape} (b : Ident) {σ : Sgn}
    {u : Value t} (hu : ∀ i, σ.Holds (u i)) : Signs.Holds ((t, b, σ) :: Γ) (ρ.set t b u) := by
  intro s n i
  by_cases hs : s = t ∧ n = b
  · obtain ⟨rfl, rfl⟩ := hs
    simpa [Signs.get, NEnv.set] using hu i
  · simpa [Signs.get, hs, NEnv.set] using h s n i

/-- Both arguments the same name, as in `x * x`, which is never negative. -/
def sameArg {s : Shape} : Expr s → Expr s → Bool
  | .arg x, .arg y => x == y
  | _, _ => false

theorem sameArg_eq {s : Shape} : (a b : Expr s) → sameArg a b = true → a = b
  | .arg x, .arg y, h => by simp only [sameArg, beq_iff_eq] at h; rw [h]
  | .arg _, .op .., h | .arg _, .index .., h | .arg _, .share .., h | .arg _, .loop .., h
  | .op .., _, h | .index .., _, h | .share .., _, h | .loop .., _, h => by simp [sameArg] at h

/-- A contraction of a named value with itself over all its trailing dimensions, a sum of squares,
as `‖x‖₂²` is. -/
def selfDot : (b m k n : Shape) → Expr (b ++ (m ++ k)) → Expr (b ++ (k ++ n)) → Bool
  | _, [], _, [], .arg x, .arg y => x == y
  | _, _, _, _, _, _ => false

theorem Index.append_nil_heq : {k : Shape} → (j : Index k) → HEq (Index.append [] j ()) j
  | [], () => HEq.rfl
  | _ :: k, (a, j) => by
    have h := Index.append_nil_heq j
    have hk : k ++ [] = k := List.append_nil k
    show HEq ((a, Index.append [] j ()) : Fin _ × Index (k ++ [])) ((a, j) : Fin _ × Index k)
    revert h
    generalize Index.append [] j () = y
    revert y
    rw [hk]
    intro y h
    rw [eq_of_heq h]

theorem selfDot_nonneg (ρ : NEnv) : (b m k n : Shape) → (a : Expr (b ++ (m ++ k))) →
    (c : Expr (b ++ (k ++ n))) → selfDot b m k n a c = true →
      ∀ i, 0 ≤ (Expr.op (.contract b m k n) (.cons a (.cons c .nil))).eval ρ i
  | b, [], k, [], .arg x, .arg y, h, i => by
    simp only [selfDot, beq_iff_eq] at h
    subst h
    simp only [Expr.eval, Exprs.eval, FOp.meaning, sumIdx_eq]
    refine Finset.sum_nonneg fun j _ => ?_
    have key : ∀ (k' : Shape) (hk : k' = k) (y : Index k') (_ : HEq y j),
        ρ.val (b ++ k') x (Index.append k' (Index.fst ([] ++ []) i) y) =
          ρ.val (b ++ k) x (Index.append k (Index.fst ([] ++ []) i) j) := by
      intro k' hk y hy
      subst hk
      rw [eq_of_heq hy]
    have := key (k ++ []) (List.append_nil k) _ (Index.append_nil_heq j)
    simp only [List.nil_append] at this ⊢
    erw [this]
    exact mul_self_nonneg _
  | _, [], _, _ :: _, _, _, h, _ | _, _ :: _, _, _, _, _, h, _ => by simp [selfDot] at h
  | _, [], _, [], .arg _, .op .., h, _ | _, [], _, [], .arg _, .index .., h, _
  | _, [], _, [], .arg _, .share .., h, _ | _, [], _, [], .arg _, .loop .., h, _
  | _, [], _, [], .op .., _, h, _ | _, [], _, [], .index .., _, h, _
  | _, [], _, [], .share .., _, h, _ | _, [], _, [], .loop .., _, h, _ => by simp [selfDot] at h

mutual

/-- What is known of every entry of `e`, whatever its inputs, with `Γ` for the values `share`
names. -/
def sgnOf (Γ : Signs) : {s : Shape} → Expr s → Sgn
  | s, .arg n => Γ.get s n
  | _, .op o args => sgnOfOp Γ o args
  | _, .index .. => .any
  | _, .share (t := t) b v body => sgnOf ((t, b, sgnOf Γ v) :: Γ) body
  | _, .loop .. => .any

/-- What is known of every entry of an operation applied to `args`. -/
def sgnOfOp (Γ : Signs) : {ins : List Shape} → {s : Shape} → FOp ins s → Exprs ins → Sgn
  | _, _, .const _ q, .nil => Sgn.ofConst q
  | _, _, .eye _, .nil => .nonneg
  | _, _, .unary f _, .cons a .nil => Sgn.unary f (sgnOf Γ a)
  | _, _, .binary f _, .cons a (.cons b .nil) =>
    if f == .multiply && sameArg a b then
      Sgn.ofFacts (sgnOf Γ a).isNonzero true (sgnOf Γ a).isNonzero
    else Sgn.binary f (sgnOf Γ a) (sgnOf Γ b)
  | _, _, .broadcast .., .cons a .nil => sgnOf Γ a
  | _, _, .contract b m k n, .cons a (.cons c .nil) =>
    if selfDot b m k n a c then .nonneg
    else Sgn.sum k.size (Sgn.binary .multiply (sgnOf Γ a) (sgnOf Γ c))
  | _, _, .transpose .., .cons a .nil => sgnOf Γ a
  | _, _, .sum _ t, .cons a .nil => Sgn.sum t.size (sgnOf Γ a)
  | _, _, .reshape .., .cons a .nil => sgnOf Γ a

end

mutual

theorem sgnOf_holds (Γ : Signs) (ρ : NEnv) (hΓ : Γ.Holds ρ) : {s : Shape} → (e : Expr s) →
    ∀ i, (sgnOf Γ e).Holds (e.eval ρ i)
  | s, .arg n, i => hΓ s n i
  | _, .op o args, i => sgnOfOp_holds Γ ρ hΓ o args i
  | _, .index .., _ => trivial
  | _, .share (t := t) b v body, i =>
    sgnOf_holds ((t, b, sgnOf Γ v) :: Γ) (ρ.set t b (v.eval ρ))
      (hΓ.set b (sgnOf_holds Γ ρ hΓ v)) body i
  | _, .loop .., _ => trivial

theorem sgnOfOp_holds (Γ : Signs) (ρ : NEnv) (hΓ : Γ.Holds ρ) : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (args : Exprs ins) → ∀ i, (sgnOfOp Γ o args).Holds ((Expr.op o args).eval ρ i)
  | _, _, .const _ q, .nil, _ => Sgn.ofConst_holds q
  | _, _, .eye _, .nil, i => by
    show (0 : ℝ) ≤ (if i.1 = i.2.1 then 1 else 0)
    split_ifs <;> norm_num
  | _, _, .unary f _, .cons a .nil, i => Sgn.unary_holds f (sgnOf_holds Γ ρ hΓ a i)
  | _, _, .binary f _, .cons a (.cons b .nil), i => by
    show (if f == .multiply && sameArg a b then
      Sgn.ofFacts (sgnOf Γ a).isNonzero true (sgnOf Γ a).isNonzero
      else Sgn.binary f (sgnOf Γ a) (sgnOf Γ b)).Holds (f.eval (a.eval ρ i) (b.eval ρ i))
    split_ifs with h
    · simp only [Bool.and_eq_true, beq_iff_eq] at h
      obtain ⟨rfl, h⟩ := h
      cases sameArg_eq a b h
      have ha := sgnOf_holds Γ ρ hΓ a i
      exact Sgn.ofFacts_holds (fun hz => mul_self_pos.2 (Sgn.nonzero_of hz ha))
        (fun _ => mul_self_nonneg _) (fun hz => mul_ne_zero (Sgn.nonzero_of hz ha) (Sgn.nonzero_of hz ha))
    · exact Sgn.binary_holds f (sgnOf_holds Γ ρ hΓ a i) (sgnOf_holds Γ ρ hΓ b i)
  | _, _, .broadcast _ t, .cons a .nil, i => sgnOf_holds Γ ρ hΓ a (Index.snd t i)
  | _, _, .contract b m k n, .cons a (.cons c .nil), i => by
    show (if selfDot b m k n a c then Sgn.nonneg else _).Holds _
    split_ifs with h
    · exact selfDot_nonneg ρ b m k n a c h i
    · exact Sgn.sum_holds _ fun j =>
        Sgn.binary_holds .multiply (sgnOf_holds Γ ρ hΓ a _) (sgnOf_holds Γ ρ hΓ c _)
  | _, _, .transpose _ s t, .cons a .nil, i => sgnOf_holds Γ ρ hΓ a _
  | _, _, .sum _ t, .cons a .nil, i => Sgn.sum_holds _ fun j => sgnOf_holds Γ ρ hΓ a _
  | _, _, .reshape .., .cons a .nil, i => sgnOf_holds Γ ρ hΓ a _

end

mutual

/-- A program whose gradient the reifier compiles: made of operations and shared values, taking
the absolute value, square root or sign only of values that are never zero, and dividing only by
values that are never zero, as `sgnOf` shows, with `Γ` for the values `share` names. -/
def Gradable (Γ : Signs) : {t : Shape} → Expr t → Bool
  | _, .arg _ => true
  | _, .op o args => GradableOp Γ o args
  | _, .index .. => false
  | _, .share (t := t) b v body => Gradable Γ v && Gradable ((t, b, sgnOf Γ v) :: Γ) body
  | _, .loop .. => false

/-- One operation of a `Gradable` program, applied to `args`. -/
def GradableOp (Γ : Signs) : {ins : List Shape} → {t : Shape} → FOp ins t → Exprs ins → Bool
  | _, _, .const .., .nil => true
  | _, _, .eye _, .nil => true
  | _, _, .unary f _, .cons a .nil =>
    ((f == .negate || f == .exponential) || (sgnOf Γ a).isNonzero) && Gradable Γ a
  | _, _, .binary f _, .cons a (.cons b .nil) =>
    Gradable Γ a && Gradable Γ b && (f != .divide || (sgnOf Γ b).isNonzero)
  | _, _, .broadcast .., .cons a .nil => Gradable Γ a
  | _, _, .contract .., .cons a (.cons b .nil) => Gradable Γ a && Gradable Γ b
  | _, _, .transpose .., .cons a .nil => Gradable Γ a
  | _, _, .sum .., .cons a .nil => Gradable Γ a
  | _, _, .reshape .., .cons a .nil => Gradable Γ a

end

mutual

theorem Gradable.supported_smooth (Γ : Signs) : (ρ : NEnv) → Γ.Holds ρ → {t : Shape} →
    (e : Expr t) → Gradable Γ e = true → Supported e = true ∧ Smooth ρ e
  | _, _, _, .arg _, _ => ⟨rfl, trivial⟩
  | ρ, hΓ, _, .op o args, h => by
    have := GradableOp.supported_smooth Γ ρ hΓ o args h
    exact ⟨by simpa [Supported] using this.1, this.2⟩
  | _, _, _, .index .., h => by simp [Gradable] at h
  | ρ, hΓ, _, .share (t := t) b v body, h => by
    simp only [Gradable, Bool.and_eq_true] at h
    have hv := Gradable.supported_smooth Γ ρ hΓ v h.1
    have hb := Gradable.supported_smooth _ (ρ.set t b (v.eval ρ))
      (hΓ.set b (sgnOf_holds Γ ρ hΓ v)) body h.2
    exact ⟨by simp [Supported, hv.1, hb.1], hv.2, hb.2⟩
  | _, _, _, .loop .., h => by simp [Gradable] at h

theorem GradableOp.supported_smooth (Γ : Signs) : (ρ : NEnv) → Γ.Holds ρ → {ins : List Shape} →
    {t : Shape} → (o : FOp ins t) → (args : Exprs ins) → GradableOp Γ o args = true →
      SupportedArgs args = true ∧ SmoothOp ρ o args
  | _, _, _, _, .const .., .nil, _ => ⟨rfl, trivial⟩
  | _, _, _, _, .eye _, .nil, _ => ⟨rfl, trivial⟩
  | ρ, hΓ, _, _, .unary f _, .cons a .nil, h => by
    change (((f == .negate || f == .exponential) || (sgnOf Γ a).isNonzero) && Gradable Γ a) = true at h
    simp only [Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at h
    have ha := Gradable.supported_smooth Γ ρ hΓ a h.2
    refine ⟨by simp [SupportedArgs, ha.1], ha.2, fun hf i => ?_⟩
    rcases h.1 with (rfl | rfl) | hz
    · simp at hf
    · simp at hf
    · exact Sgn.nonzero_of hz (sgnOf_holds Γ ρ hΓ a i)
  | ρ, hΓ, _, _, .binary f _, .cons a (.cons b .nil), h => by
    change (Gradable Γ a && Gradable Γ b && (f != .divide || (sgnOf Γ b).isNonzero)) = true at h
    simp only [Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, ne_eq] at h
    have ha := Gradable.supported_smooth Γ ρ hΓ a h.1.1
    have hb := Gradable.supported_smooth Γ ρ hΓ b h.1.2
    refine ⟨by simp [SupportedArgs, ha.1, hb.1], ha.2, hb.2, fun hf i => ?_⟩
    rcases h.2 with h' | h'
    · exact absurd hf h'
    · exact Sgn.nonzero_of h' (sgnOf_holds Γ ρ hΓ b i)
  | ρ, hΓ, _, _, .broadcast .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth Γ ρ hΓ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, hΓ, _, _, .contract .., .cons a (.cons b .nil), h => by
    change (Gradable Γ a && Gradable Γ b) = true at h
    simp only [Bool.and_eq_true] at h
    have ha := Gradable.supported_smooth Γ ρ hΓ a h.1
    have hb := Gradable.supported_smooth Γ ρ hΓ b h.2
    exact ⟨by simp [SupportedArgs, ha.1, hb.1], ha.2, hb.2⟩
  | ρ, hΓ, _, _, .transpose .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth Γ ρ hΓ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, hΓ, _, _, .sum .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth Γ ρ hΓ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩
  | ρ, hΓ, _, _, .reshape .., .cons a .nil, h => by
    have ha := Gradable.supported_smooth Γ ρ hΓ a h
    exact ⟨by simp [SupportedArgs, ha.1], ha.2⟩

end

end Axle
