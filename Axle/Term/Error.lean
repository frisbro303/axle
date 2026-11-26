import Axle.Term.Meaning

/-! # What `Float32` hardware may return for a program, and how far that is from the meaning

`Allowed u t X C`: `C` is a result the hardware may return for `t` when its inputs have the float
values `X` (as reals): every operation returned one of its allowed results; XLA's factorizations
may return anything. For loop-free programs of rounding operations, `bound` is a proven bound on
the distance to the meaning (`Term.error`). Deeper computations are checked by certificates. -/

namespace Axle

/-- Float values `X` within `E` of exact values `x` (counters equal). -/
def Env.Close : (Γ : Scope) → Env Γ → Env Γ → Env Γ → Prop
  | [], _, _, _ => True
  | .tensor _ :: Γ, (X, Xs), (x, xs), (E, Es) => (∀ i, |X i - x i| ≤ E i) ∧ Env.Close Γ Xs xs Es
  | .counter :: Γ, (a, Xs), (b, xs), (_, Es) => a = b ∧ Env.Close Γ Xs xs Es

theorem Env.Close.var {Γ : Scope} {X x E : Env Γ} (h : Env.Close Γ X x E) :
    ∀ {s : Shape} (v : Var Γ (.tensor s)) i, |v.get X i - v.get x i| ≤ v.get E i := by
  induction Γ with
  | nil => intro s v; cases v
  | cons k Γ ih =>
    intro s v i
    cases k with
    | tensor t =>
      cases v with
      | here => exact h.1 i
      | there v => exact ih h.2 v i
    | counter =>
      cases v with
      | there v => exact ih h.2 v i

theorem Env.Close.counter {Γ : Scope} {X x E : Env Γ} (h : Env.Close Γ X x E) :
    ∀ (v : Var Γ .counter), v.get X = v.get x := by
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

theorem Env.Close.index {Γ : Scope} {X x E : Env Γ} (h : Env.Close Γ X x E) (e : IndexExpr Γ) :
    e.eval X = e.eval x := by
  induction e with
  | lit n => rfl
  | var v => exact h.counter v
  | add a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | mul a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | sub a b iha ihb => simp [IndexExpr.eval, iha, ihb]

theorem Env.Close.args {Γ : Scope} {X x E : Env Γ} (h : Env.Close Γ X x E) :
    ∀ {ss : List Shape} (xs : Args Γ ss), Values.Close ss (xs.get X) (xs.get x) (xs.get E)
  | [], .nil => trivial
  | _ :: _, .cons v rest => ⟨h.var v, h.args rest⟩

theorem Env.Close.push {Γ : Scope} {X x E : Env Γ} (h : Env.Close Γ X x E) :
    ∀ {ss : List Shape} {V v W : Values ss}, Values.Close ss V v W →
      Env.Close (Shape.kinds ss ++ Γ) (Env.push V X) (Env.push v x) (Env.push W E)
  | [], _, _, _, _ => h
  | _ :: _, _, _, _, hv => ⟨hv.1, h.push hv.2⟩

/-- **The results the hardware may return for a program** on float inputs `X` (as reals). -/
inductive Term.Allowed (u : ℝ) : {Γ : Scope} → {r : List Shape} → Term Γ r → Env Γ → Values r → Prop
  | ret {Γ : Scope} {r : List Shape} (xs : Args Γ r) (X : Env Γ) : Term.Allowed u (.ret xs) X (xs.get X)
  | op {Γ : Scope} {ins outs r : List Shape} (o : Op ins outs) (ι : Fin o.indices → IndexExpr Γ)
      (xs : Args Γ ins) (body : Term (Shape.kinds outs ++ Γ) r) (X : Env Γ) (C : Values outs)
      (D : Values r) :
      (∀ R, o.rounding = some R → R.allowed u (fun j => (ι j).eval X) (xs.get X) C) →
      Term.Allowed u body (Env.push C X) D → Term.Allowed u (.op o ι xs body) X D
  | loop {Γ : Scope} {ss r : List Shape} (n : ℕ) (down : Bool) (init : Args Γ ss)
      (step : Term (.counter :: Shape.kinds ss ++ Γ) ss) (body : Term (Shape.kinds ss ++ Γ) r)
      (X : Env Γ) (S : ℕ → Values ss) (D : Values r) : S 0 = init.get X →
      (∀ j < n, Term.Allowed u step ((counterAt down n j, Env.push (S j) X) :
        Env (.counter :: Shape.kinds ss ++ Γ)) (S (j + 1))) →
      Term.Allowed u body (Env.push (S n) X) D → Term.Allowed u (.loop n down init step body) X D

/-- An entrywise error bound for a loop-free program of rounding operations, from exact values `x`
of the variables and their errors `E` (`none` for loops and XLA's factorizations). -/
noncomputable def Term.bound (u : ℝ) : {Γ : Scope} → {r : List Shape} → Term Γ r → Env Γ →
    Env Γ → Option (Values r)
  | _, _, .ret xs, _, E => some (xs.get E)
  | _, _, .op o ι xs body, x, E =>
    match o.rounding with
    | some R => body.bound u (Env.push (o.meaning (fun j => (ι j).eval x) (xs.get x)) x)
        (Env.push (R.bound u (fun j => (ι j).eval x) (xs.get x) (xs.get E)) E)
    | none => none
  | _, _, .loop .., _, _ => none

/-- The side conditions of `bound`: every operation's shape and data conditions. -/
def Term.Safe (u : ℝ) : {Γ : Scope} → {r : List Shape} → Term Γ r → Env Γ → Env Γ → Prop
  | _, _, .ret _, _, _ => True
  | _, _, .op o ι xs body, x, E => ∀ R, o.rounding = some R →
    R.dimSafe u ∧ R.dataSafe (fun j => (ι j).eval x) (xs.get x) (xs.get E) ∧
      body.Safe u (Env.push (o.meaning (fun j => (ι j).eval x) (xs.get x)) x)
        (Env.push (R.bound u (fun j => (ι j).eval x) (xs.get x) (xs.get E)) E)
  | _, _, .loop .., _, _ => True

/-- **The error theorem.** Every result the hardware may return for a loop-free program, on inputs
within `E` of the exact ones, is within `bound` of the program's meaning, entrywise — whatever
order its sums were computed in. -/
theorem Term.error {u : ℝ} (hu : 0 ≤ u) {Γ : Scope} {r : List Shape} {t : Term Γ r} {X : Env Γ}
    {C : Values r} (hC : t.Allowed u X C) :
    ∀ {x E : Env Γ} {B : Values r}, Env.Close Γ X x E → t.Safe u x E → t.bound u x E = some B →
      Values.Close r C (t.meaning x) B := by
  induction hC with
  | ret xs X =>
    intro x E B h _ hB
    simp only [Term.bound, Option.some.injEq] at hB
    subst hB; exact h.args xs
  | op o ι xs body X C D hop _ ih =>
    intro x E B h hs hB
    simp only [Term.bound] at hB
    split at hB
    · next R hR =>
      obtain ⟨hdim, hdata, hbody⟩ := hs R hR
      have hι : (fun j => (ι j).eval X) = fun j => (ι j).eval x := funext fun j => h.index (ι j)
      have hCR := R.law u hu hdim _ _ _ _ C (hι ▸ hop R hR) (h.args xs) hdata
      exact ih (h.push hCR) hbody hB
    · exact absurd hB (by simp)
  | loop => intro _ _ _ _ _ hB; simp [Term.bound] at hB

end Axle
