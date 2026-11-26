import Axle.Term.Error
import Axle.Operation.Certificate

/-! # Certificates

A certificate bounds the exact value of a short check program (a residual such as `Q R - A`) on
computed floats by quantities computed in floating point: the check itself, and its majorant
program (the same program on absolute values). Nothing about how the checked floats were produced
enters, so the guarantee does not degrade with the depth or algorithm of that computation.

`Term.certify`: `|check| ≤ |computed check| + (A - 1) / (2 - A) · computed majorant`, with
`A - 1 ≈ u ·` (roundings along a path of the check), from its shapes only. -/

namespace Axle

/-- A check: loop-free, of checkable operations only. -/
def Term.checkable : {Γ : Scope} → {r : List Shape} → Term Γ r → Bool
  | _, _, .ret _ => true
  | _, _, .op o _ _ body => o.checkable && body.checkable
  | _, _, .loop .. => false

/-- The majorant program: every operation replaced by its majorant. -/
def Term.majorant : {Γ : Scope} → {r : List Shape} → Term Γ r → Term Γ r
  | _, _, .ret xs => .ret xs
  | _, _, .op o ι xs body => .op o.majorant (fun j => ι (Fin.cast o.indices_majorant j)) xs body.majorant
  | _, _, .loop n down init step body => .loop n down init step.majorant body.majorant

/-- An operation's shape side condition: `n·u < 1` for a sum of `n` terms. -/
def Op.dimOK (u : ℝ) {ins outs : List Shape} : Op ins outs → Prop
  | .contract _ _ k _ => (k.size : ℝ) * u < 1
  | .sum _ t => (t.size : ℝ) * u < 1
  | _ => True

theorem Op.dimSafe_of_dimOK {u : ℝ} {ins outs : List Shape} {o : Op ins outs}
    {R : Rounding o.indices ins outs o.meaning} (hR : o.rounding = some R) (h : o.dimOK u) :
    R.dimSafe u := by
  cases o <;> simp only [Op.rounding] at hR <;> cases hR <;> first | exact h | trivial

theorem Op.dimOK_majorant (u : ℝ) {ins outs : List Shape} (o : Op ins outs) :
    o.majorant.dimOK u ↔ o.dimOK u := by
  cases o <;> exact Iff.rfl

/-- The shape side conditions of a program's operations. -/
def Term.DimSafe (u : ℝ) : {Γ : Scope} → {r : List Shape} → Term Γ r → Prop
  | _, _, .ret _ => True
  | _, _, .op o _ _ body => o.dimOK u ∧ body.DimSafe u
  | _, _, .loop .. => True

/-- Amplification factors of the variables in scope. -/
def AEnv : Scope → Type
  | [] => Unit
  | .tensor _ :: Γ => ℝ × AEnv Γ
  | .counter :: Γ => Unit × AEnv Γ

def AEnv.one : (Γ : Scope) → AEnv Γ
  | [] => ()
  | .tensor _ :: Γ => (1, AEnv.one Γ)
  | .counter :: Γ => ((), AEnv.one Γ)

def Var.amp : {Γ : Scope} → {s : Shape} → Var Γ (.tensor s) → AEnv Γ → ℝ
  | .tensor _ :: _, _, .here, a => a.1
  | .tensor _ :: _, _, .there v, a => v.amp a.2
  | .counter :: _, _, .there v, a => v.amp a.2

def Args.amp {Γ : Scope} (a : AEnv Γ) : {ss : List Shape} → Args Γ ss → Ampl ss
  | [], .nil => ()
  | _ :: _, .cons v rest => (v.amp a, rest.amp a)

def AEnv.push {Γ : Scope} : {ss : List Shape} → Ampl ss → AEnv Γ → AEnv (Shape.kinds ss ++ Γ)
  | [], _, a => a
  | _ :: _, (α, αs), a => (α, AEnv.push αs a)

/-- How much a check amplifies relative error, from its variables' factors. -/
noncomputable def Term.amp (u : ℝ) : {Γ : Scope} → {r : List Shape} → Term Γ r → AEnv Γ → Ampl r
  | _, _, .ret xs, a => xs.amp a
  | _, _, .op o _ xs body, a => body.amp u (AEnv.push (o.amp u (xs.amp a)) a)
  | _, r, .loop .., _ => (Term.amp.dummy r)
where
  dummy : (r : List Shape) → Ampl r
    | [] => ()
    | _ :: r => (1, dummy r)

/-- Exact values `x` bounded by majorants `X` (counters equal). -/
def Env.Major : (Γ : Scope) → Env Γ → Env Γ → Prop
  | [], _, _ => True
  | .tensor _ :: Γ, (x, xs), (X, Xs) => (∀ i, |x i| ≤ X i) ∧ Env.Major Γ xs Xs
  | .counter :: Γ, (a, xs), (b, Xs) => a = b ∧ Env.Major Γ xs Xs

/-- Errors relative to majorants. -/
def Env.RelErr : (Γ : Scope) → Env Γ → Env Γ → AEnv Γ → Prop
  | [], _, _, _ => True
  | .tensor _ :: Γ, (E, Es), (X, Xs), (α, αs) =>
    1 ≤ α ∧ (∀ i, 0 ≤ E i ∧ E i ≤ (α - 1) * X i) ∧ Env.RelErr Γ Es Xs αs
  | .counter :: Γ, (_, Es), (_, Xs), (_, αs) => Env.RelErr Γ Es Xs αs

theorem Env.Major.counter {Γ : Scope} {x X : Env Γ} (h : Env.Major Γ x X) :
    ∀ v : Var Γ .counter, v.get x = v.get X := by
  induction Γ with
  | nil => intro v; cases v
  | cons k Γ ih =>
    intro v
    cases k with
    | tensor t => cases v with | there v => exact ih h.2 v
    | counter =>
      cases v with
      | here => exact h.1
      | there v => exact ih h.2 v

theorem Env.Major.index {Γ : Scope} {x X : Env Γ} (h : Env.Major Γ x X) (e : IndexExpr Γ) :
    e.eval x = e.eval X := by
  induction e with
  | lit n => rfl
  | var v => exact h.counter v
  | add a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | mul a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | sub a b iha ihb => simp [IndexExpr.eval, iha, ihb]

theorem Env.Major.var {Γ : Scope} {x X : Env Γ} (h : Env.Major Γ x X) :
    ∀ {s : Shape} (v : Var Γ (.tensor s)) i, |v.get x i| ≤ v.get X i := by
  induction Γ with
  | nil => intro s v; cases v
  | cons k Γ ih =>
    intro s v i
    cases k with
    | tensor t =>
      cases v with
      | here => exact h.1 i
      | there v => exact ih h.2 v i
    | counter => cases v with | there v => exact ih h.2 v i

theorem Env.Major.args {Γ : Scope} {x X : Env Γ} (h : Env.Major Γ x X) :
    ∀ {ss : List Shape} (xs : Args Γ ss), Values.Major ss (xs.get x) (xs.get X)
  | [], .nil => trivial
  | _ :: _, .cons v rest => ⟨h.var v, h.args rest⟩

theorem Env.RelErr.var {Γ : Scope} {E X : Env Γ} {a : AEnv Γ} (h : Env.RelErr Γ E X a) :
    ∀ {s : Shape} (v : Var Γ (.tensor s)),
      1 ≤ v.amp a ∧ ∀ i, 0 ≤ v.get E i ∧ v.get E i ≤ (v.amp a - 1) * v.get X i := by
  induction Γ with
  | nil => intro s v; cases v
  | cons k Γ ih =>
    intro s v
    cases k with
    | tensor t =>
      cases v with
      | here => exact ⟨h.1, h.2.1⟩
      | there v => exact ih h.2.2 v
    | counter => cases v with | there v => exact ih h v

theorem Env.RelErr.args {Γ : Scope} {E X : Env Γ} {a : AEnv Γ} (h : Env.RelErr Γ E X a) :
    ∀ {ss : List Shape} (xs : Args Γ ss), Values.RelErr ss (xs.get E) (xs.get X) (xs.amp a)
  | [], .nil => trivial
  | _ :: _, .cons v rest => ⟨(h.var v).1, (h.var v).2, h.args rest⟩

theorem Env.Major.push {Γ : Scope} {x X : Env Γ} (h : Env.Major Γ x X) :
    ∀ {ss : List Shape} {v V : Values ss}, Values.Major ss v V →
      Env.Major (Shape.kinds ss ++ Γ) (Env.push v x) (Env.push V X)
  | [], _, _, _ => h
  | _ :: _, _, _, hv => ⟨hv.1, h.push hv.2⟩

theorem Env.RelErr.push {Γ : Scope} {E X : Env Γ} {a : AEnv Γ} (h : Env.RelErr Γ E X a) :
    ∀ {ss : List Shape} {e W : Values ss} {α : Ampl ss}, Values.RelErr ss e W α →
      Env.RelErr (Shape.kinds ss ++ Γ) (Env.push e E) (Env.push W X) (AEnv.push α a)
  | [], _, _, _, _ => h
  | _ :: _, _, _, _, hv => ⟨hv.1, hv.2.1, h.push hv.2.2⟩

theorem Op.rounding_of_checkable {ins outs : List Shape} (o : Op ins outs) (h : o.checkable) :
    ∃ R, o.rounding = some R := by
  cases o <;> first | exact ⟨_, rfl⟩ | simp [Op.checkable] at h

/-- **Checks are bounded relative to their majorant.** On exact values bounded by majorants, and
errors relative to them, a check's exact result is bounded by its majorant program's, its error
bound exists and is relative to that majorant by its `amp`, and its side conditions hold. -/
theorem Term.cert_bound {u : ℝ} (hu : 0 ≤ u) {Γ : Scope} {r : List Shape} (t : Term Γ r)
    (hc : t.checkable) (hd : t.DimSafe u) :
    ∀ (x X E : Env Γ) (a : AEnv Γ), Env.Major Γ x X → Env.RelErr Γ E X a →
      Values.Major r (t.meaning x) (t.majorant.meaning X) ∧
      ∃ B, t.bound u x E = some B ∧ Values.RelErr r B (t.majorant.meaning X) (t.amp u a) ∧
        t.Safe u x E := by
  induction t with
  | ret xs =>
    intro x X E a hx hE
    exact ⟨hx.args xs, _, rfl, hE.args xs, trivial⟩
  | @op Γ ins outs r o ι xs body ih =>
    intro x X E a hx hE
    simp only [Term.checkable, Bool.and_eq_true] at hc
    obtain ⟨R, hR⟩ := o.rounding_of_checkable hc.1
    have hι : (fun j => (ι j).eval x) = fun j => (ι j).eval X := funext fun j => hx.index (ι j)
    obtain ⟨hm, hre, hdata⟩ := o.certLaw u hu hc.1 R hR (Op.dimSafe_of_dimOK hR hd.1)
      (fun j => (ι j).eval x)
      (xs.get x) (xs.get X) (xs.get E) (xs.amp a) (hx.args xs) (hE.args xs)
    have hm' : (fun j : Fin o.majorant.indices => (ι (Fin.cast o.indices_majorant j)).eval X) =
        fun j => (fun j => (ι j).eval x) (Fin.cast o.indices_majorant j) := by
      rw [hι]
    obtain ⟨h1, B, hB, h2, h3⟩ := ih hc.2 hd.2 _ _ _ _ (hx.push hm) (hE.push hre)
    refine ⟨?_, B, ?_, ?_, ?_⟩
    · simp only [Term.meaning, Term.majorant]; rw [hm']; exact h1
    · simp only [Term.bound, hR]; exact hB
    · simp only [Term.majorant, Term.meaning, Term.amp]; rw [hm']; exact h2
    · intro R' hR'
      rw [hR] at hR'; cases hR'
      exact ⟨Op.dimSafe_of_dimOK hR hd.1, hdata, h3⟩
  | loop => simp [Term.checkable] at hc

/-- The absolute values of the tensors in scope (counters unchanged). -/
def Env.abs : (Γ : Scope) → Env Γ → Env Γ
  | [], _ => ()
  | .tensor _ :: Γ, (x, xs) => (fun i => |x i|, Env.abs Γ xs)
  | .counter :: Γ, (a, xs) => (a, Env.abs Γ xs)

def Env.zero : (Γ : Scope) → Env Γ
  | [] => ()
  | .tensor _ :: Γ => (0, Env.zero Γ)
  | .counter :: Γ => (0, Env.zero Γ)

theorem Env.major_abs : (Γ : Scope) → (x : Env Γ) → Env.Major Γ x (Env.abs Γ x)
  | [], _ => trivial
  | .tensor _ :: Γ, (_, xs) => ⟨fun _ => le_rfl, Env.major_abs Γ xs⟩
  | .counter :: Γ, (_, xs) => ⟨rfl, Env.major_abs Γ xs⟩

theorem Env.major_abs_abs : (Γ : Scope) → (x : Env Γ) → Env.Major Γ (Env.abs Γ x) (Env.abs Γ x)
  | [], _ => trivial
  | .tensor _ :: Γ, (_, xs) => ⟨fun _ => by simp [abs_abs], Env.major_abs_abs Γ xs⟩
  | .counter :: Γ, (_, xs) => ⟨rfl, Env.major_abs_abs Γ xs⟩

theorem Env.relErr_zero : (Γ : Scope) → (X : Env Γ) → Env.RelErr Γ (Env.zero Γ) X (AEnv.one Γ)
  | [], _ => trivial
  | .tensor _ :: Γ, (_, Xs) => ⟨le_rfl, fun i => ⟨le_rfl, by simp⟩, Env.relErr_zero Γ Xs⟩
  | .counter :: Γ, (_, Xs) => Env.relErr_zero Γ Xs

theorem Env.Close.self_zero : (Γ : Scope) → (x : Env Γ) → Env.Close Γ x x (Env.zero Γ)
  | [], _ => trivial
  | .tensor _ :: Γ, (_, xs) => ⟨fun _ => by simp, Env.Close.self_zero Γ xs⟩
  | .counter :: Γ, (_, xs) => ⟨rfl, Env.Close.self_zero Γ xs⟩

theorem Op.majorant_majorant {ins outs : List Shape} (o : Op ins outs) :
    o.majorant.majorant = o.majorant := by
  cases o <;> simp [Op.majorant, abs_abs]

theorem Op.amp_majorant (u : ℝ) {ins outs : List Shape} (o : Op ins outs) (α : Ampl ins) :
    o.majorant.amp u α = o.amp u α := by
  cases o <;> rfl

theorem Op.checkable_majorant {ins outs : List Shape} (o : Op ins outs) :
    o.majorant.checkable = o.checkable := by
  cases o <;> rfl

theorem Op.meaning_majorant_majorant {ins outs : List Shape} (o : Op ins outs)
    (κ : Fin o.indices → ℕ) (v : Values ins) :
    o.majorant.majorant.meaning
        (fun j => κ (Fin.cast o.indices_majorant (Fin.cast o.majorant.indices_majorant j))) v =
      o.majorant.meaning (fun j => κ (Fin.cast o.indices_majorant j)) v := by
  cases o <;> simp [Op.majorant, Op.meaning, constantMeaning, abs_abs, offset0] <;> rfl

theorem Term.majorant_props {Γ : Scope} {r : List Shape} (u : ℝ) (t : Term Γ r) :
    t.majorant.checkable = t.checkable ∧ (t.DimSafe u → t.majorant.DimSafe u) ∧
      (∀ a, t.majorant.amp u a = t.amp u a) ∧
      (t.checkable → ∀ X, t.majorant.majorant.meaning X = t.majorant.meaning X) := by
  induction t with
  | ret xs => exact ⟨rfl, id, fun _ => rfl, fun _ _ => rfl⟩
  | @op Γ ins outs r o ι xs body ih =>
    obtain ⟨h1, h2, h3, h4⟩ := ih
    refine ⟨by simp [Term.checkable, Term.majorant, Op.checkable_majorant, h1],
      fun hd => ⟨(Op.dimOK_majorant u o).2 hd.1, h2 hd.2⟩,
      fun a => by simp [Term.amp, Term.majorant, Op.amp_majorant, h3], fun hc X => ?_⟩
    · simp only [Term.majorant, Term.meaning]
      simp only [Term.checkable, Bool.and_eq_true] at hc
      rw [Op.meaning_majorant_majorant o (fun j => (ι j).eval X), h4 hc.2]
  | loop => exact ⟨rfl, fun _ => trivial, fun _ => rfl, fun h => by simp [Term.checkable] at h⟩

/-- **The certificate theorem.** Let `t` be a check (`checkable`, with its shape conditions), `x`
the float inputs it is applied to (as reals), `C` any result the hardware may return for `t` on
them, and `M` any result it may return for the majorant program on their absolute values. Then the
exact value of the check is bounded by computed quantities only:
`|t x| ≤ |C| + (A - 1) / (2 - A) · M`, where `A = amp` depends only on `t`'s shapes. -/
theorem Term.certify {u : ℝ} (hu : 0 ≤ u) {Γ : Scope} {s : Shape} (t : Term Γ [s])
    (hc : t.checkable) (hd : t.DimSafe u) (x : Env Γ) (hA : (t.amp u (AEnv.one Γ)).1 < 2)
    {C M : Values [s]} (hC : t.Allowed u x C) (hM : t.majorant.Allowed u (Env.abs Γ x) M)
    (i : Index s) :
    |(t.meaning x).1 i| ≤ |C.1 i| + ((t.amp u (AEnv.one Γ)).1 - 1) /
      (2 - (t.amp u (AEnv.one Γ)).1) * M.1 i := by
  obtain ⟨hp1, hp2, hp3, hp4⟩ := t.majorant_props u
  obtain ⟨hmaj, B, hB, hrel, hsafe⟩ := t.cert_bound hu hc hd x (Env.abs Γ x) (Env.zero Γ)
    (AEnv.one Γ) (Env.major_abs Γ x) (Env.relErr_zero Γ _)
  have herr := (Term.error hu hC (Env.Close.self_zero Γ x) hsafe hB).1 i
  obtain ⟨-, B2, hB2, hrel2, hsafe2⟩ := t.majorant.cert_bound hu (by rw [hp1]; exact hc) (hp2 hd)
    (Env.abs Γ x) (Env.abs Γ x) (Env.zero Γ) (AEnv.one Γ) (Env.major_abs_abs Γ x)
    (Env.relErr_zero Γ _)
  have herr2 := (Term.error hu hM (Env.Close.self_zero Γ _) hsafe2 hB2).1 i
  rw [hp4 hc, hp3] at hrel2
  set A := (t.amp u (AEnv.one Γ)).1
  set X := (t.majorant.meaning (Env.abs Γ x)).1 i
  have hA1 : 1 ≤ A := hrel.1
  have hb1 := (hrel.2.1 i).2
  have hb2 := (hrel2.2.1 i).2
  have hm := hmaj.1 i
  -- `X ≤ M + (A - 1) X`, so `(2 - A) X ≤ M`.
  have hX : (2 - A) * X ≤ M.1 i := by have := (abs_le.mp (herr2.trans hb2)).1; linarith
  have hk : (A - 1) * X ≤ (A - 1) / (2 - A) * M.1 i := by
    rw [div_mul_eq_mul_div, le_div_iff₀ (by linarith)]
    calc (A - 1) * X * (2 - A) = (A - 1) * ((2 - A) * X) := by ring
      _ ≤ (A - 1) * M.1 i := mul_le_mul_of_nonneg_left hX (by linarith)
  have hC' : |(t.meaning x).1 i| ≤ |C.1 i| + |C.1 i - (t.meaning x).1 i| := by
    have := abs_sub_abs_le_abs_sub ((t.meaning x).1 i) (C.1 i)
    rw [abs_sub_comm] at this; linarith
  linarith

end Axle

/-! ## Computing the certificate constant exactly -/

namespace Axle

/-- Amplification factors as rationals. -/
def AmplQ : List Shape → Type
  | [] => Unit
  | _ :: ss => ℚ × AmplQ ss

def AmplQ.cast : {ss : List Shape} → AmplQ ss → Ampl ss
  | [], _ => ()
  | _ :: _, a => ((a.1 : ℝ), AmplQ.cast a.2)

/-- `Op.amp` with a rational unit roundoff. -/
def Op.ampQ (u : ℚ) {ins outs : List Shape} : Op ins outs → AmplQ ins → AmplQ outs
  | .constant _ _, _ => (1 + 2 * u, ())
  | .add _, (α, β, ()) => ((1 + u) * max α β, ())
  | .multiply _, (α, β, ()) => ((1 + u) * (α * β), ())
  | .negate _, (α, ()) => (α, ())
  | .abs _, (α, ()) => (α, ())
  | .contract _ _ k _, (α, β, ()) => ((1 + k.size * u / (1 - k.size * u)) * (α * β), ())
  | .sum _ t, (α, ()) => ((1 + t.size * u / (1 - t.size * u)) * α, ())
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

theorem Op.ampQ_cast (u : ℚ) {ins outs : List Shape} (o : Op ins outs) (α : AmplQ ins) :
    (o.ampQ u α).cast = o.amp (u : ℝ) α.cast := by
  cases o <;> (try obtain ⟨a, b, ⟨⟩⟩ := α) <;> (try obtain ⟨a, ⟨⟩⟩ := α) <;>
    simp [Op.ampQ, Op.amp, AmplQ.cast, gamma, Rat.cast_max] <;> rfl

def AEnvQ : Scope → Type
  | [] => Unit
  | .tensor _ :: Γ => ℚ × AEnvQ Γ
  | .counter :: Γ => Unit × AEnvQ Γ

def AEnvQ.one : (Γ : Scope) → AEnvQ Γ
  | [] => ()
  | .tensor _ :: Γ => (1, AEnvQ.one Γ)
  | .counter :: Γ => ((), AEnvQ.one Γ)

def AEnvQ.cast : {Γ : Scope} → AEnvQ Γ → AEnv Γ
  | [], _ => ()
  | .tensor _ :: _, (a, as) => ((a : ℝ), AEnvQ.cast as)
  | .counter :: _, (_, as) => ((), AEnvQ.cast as)

def Var.ampQ : {Γ : Scope} → {s : Shape} → Var Γ (.tensor s) → AEnvQ Γ → ℚ
  | .tensor _ :: _, _, .here, a => a.1
  | .tensor _ :: _, _, .there v, a => v.ampQ a.2
  | .counter :: _, _, .there v, a => v.ampQ a.2

def Args.ampQ {Γ : Scope} (a : AEnvQ Γ) : {ss : List Shape} → Args Γ ss → AmplQ ss
  | [], .nil => ()
  | _ :: _, .cons v rest => (v.ampQ a, rest.ampQ a)

def AEnvQ.push {Γ : Scope} : {ss : List Shape} → AmplQ ss → AEnvQ Γ → AEnvQ (Shape.kinds ss ++ Γ)
  | [], _, a => a
  | _ :: _, (α, αs), a => (α, AEnvQ.push αs a)

/-- `Term.amp` with a rational unit roundoff (computable). -/
def Term.ampQ (u : ℚ) : {Γ : Scope} → {r : List Shape} → Term Γ r → AEnvQ Γ → AmplQ r
  | _, _, .ret xs, a => xs.ampQ a
  | _, _, .op o _ xs body, a => body.ampQ u (AEnvQ.push (o.ampQ u (xs.ampQ a)) a)
  | _, r, .loop .., _ => Term.ampQ.dummy r
where
  dummy : (r : List Shape) → AmplQ r
    | [] => ()
    | _ :: r => (1, dummy r)

theorem Var.ampQ_cast {Γ : Scope} {s : Shape} (v : Var Γ (.tensor s)) (a : AEnvQ Γ) :
    ((v.ampQ a : ℚ) : ℝ) = v.amp a.cast := by
  induction Γ with
  | nil => cases v
  | cons k Γ ih =>
    cases k with
    | tensor t => cases v with
      | here => rfl
      | there v => exact ih v a.2
    | counter => cases v with | there v => exact ih v a.2

theorem Args.ampQ_cast {Γ : Scope} (a : AEnvQ Γ) : {ss : List Shape} → (xs : Args Γ ss) →
    (xs.ampQ a).cast = xs.amp a.cast
  | [], .nil => rfl
  | _ :: _, .cons v rest => by
    show (((v.ampQ a : ℚ) : ℝ), (rest.ampQ a).cast) = (v.amp a.cast, rest.amp a.cast)
    rw [Var.ampQ_cast, Args.ampQ_cast a rest]

theorem AEnvQ.push_cast {Γ : Scope} (a : AEnvQ Γ) : {ss : List Shape} → (α : AmplQ ss) →
    (AEnvQ.push α a).cast = AEnv.push α.cast a.cast
  | [], _ => rfl
  | _ :: _, (b, bs) => by
    show (((b : ℚ) : ℝ), (AEnvQ.push bs a).cast) = ((b : ℝ), AEnv.push bs.cast a.cast)
    rw [AEnvQ.push_cast a bs]

theorem Term.ampQ_cast (u : ℚ) {Γ : Scope} {r : List Shape} (t : Term Γ r) (a : AEnvQ Γ)
    (h : t.checkable) : (t.ampQ u a).cast = t.amp (u : ℝ) a.cast := by
  induction t with
  | ret xs => exact Args.ampQ_cast a xs
  | op o ι xs body ih =>
    simp only [Term.checkable, Bool.and_eq_true] at h
    simp only [Term.ampQ, Term.amp]
    rw [ih _ h.2, AEnvQ.push_cast, Op.ampQ_cast, Args.ampQ_cast]
  | loop => simp [Term.checkable] at h

theorem AEnvQ.one_cast : (Γ : Scope) → (AEnvQ.one Γ).cast = AEnv.one Γ
  | [] => rfl
  | .tensor _ :: Γ => by
    show (((1 : ℚ) : ℝ), (AEnvQ.one Γ).cast) = (1, AEnv.one Γ)
    rw [AEnvQ.one_cast Γ]; simp
  | .counter :: Γ => by
    show ((), (AEnvQ.one Γ).cast) = ((), AEnv.one Γ)
    rw [AEnvQ.one_cast Γ]

/-- The shape conditions with a rational unit roundoff (decidable). -/
def Op.dimOKQ (u : ℚ) {ins outs : List Shape} : Op ins outs → Bool
  | .contract _ _ k _ => decide ((k.size : ℚ) * u < 1)
  | .sum _ t => decide ((t.size : ℚ) * u < 1)
  | _ => true

def Term.dimSafeQ (u : ℚ) : {Γ : Scope} → {r : List Shape} → Term Γ r → Bool
  | _, _, .ret _ => true
  | _, _, .op o _ _ body => o.dimOKQ u && body.dimSafeQ u
  | _, _, .loop .. => true

theorem Term.dimSafe_of_dimSafeQ (u : ℚ) {Γ : Scope} {r : List Shape} (t : Term Γ r)
    (h : t.dimSafeQ u) : t.DimSafe (u : ℝ) := by
  induction t with
  | ret _ => trivial
  | op o ι xs body ih =>
    simp only [Term.dimSafeQ, Bool.and_eq_true] at h
    refine ⟨?_, ih h.2⟩
    have h1 := h.1
    cases o
    all_goals first | trivial | skip
    case contract b m k n =>
      have h2 : ((k.size : ℕ) : ℚ) * u < 1 := of_decide_eq_true h1
      have h3 : (((k.size : ℕ) : ℚ) : ℝ) * (u : ℝ) < 1 := by exact_mod_cast h2
      show ((k.size : ℕ) : ℝ) * (u : ℝ) < 1
      rwa [Rat.cast_natCast] at h3
    case sum s t =>
      have h2 : ((t.size : ℕ) : ℚ) * u < 1 := of_decide_eq_true h1
      have h3 : (((t.size : ℕ) : ℚ) : ℝ) * (u : ℝ) < 1 := by exact_mod_cast h2
      show ((t.size : ℕ) : ℝ) * (u : ℝ) < 1
      rwa [Rat.cast_natCast] at h3
  | loop => trivial

end Axle
