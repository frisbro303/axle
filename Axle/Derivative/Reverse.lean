import Axle.Derivative.Accumulate
import Axle.Derivative.Table

/-! # Reverse mode

`Term.revK t` builds the gradient program of a (loop-free) program `t`: it repeats `t`'s steps,
and after the rest of the program's gradient is known, applies each operation's gradient rule
and adds the results to the running gradients of its inputs. `Term.revK_spec`: the gradients it
computes are the derivative (for any direction, the derivative of `⟨cotangent, t⟩` is the inner
product of the gradients with the direction). -/

namespace Axle

/-! ## Accumulator lemmas -/

/-- `A` with the tensor `v` replaced by `V`. -/
def Env.setVar : {Γ : Scope} → {s : Shape} → Env Γ → Var Γ (.tensor s) → Value s → Env Γ
  | .tensor _ :: _, _, (_, as), .here, V => (V, as)
  | .tensor _ :: _, _, (a, as), .there v, V => (a, Env.setVar as v V)
  | .counter :: _, _, (a, as), .there v, V => (a, Env.setVar as v V)

theorem Env.addVar_eq_setVar : {Γ : Scope} → {s : Shape} → (A : Env Γ) → (v : Var Γ (.tensor s)) →
    (V : Value s) → Env.addVar A v V = Env.setVar A v (v.get A + V)
  | .tensor _ :: _, _, (_, _), .here, _ => rfl
  | .tensor _ :: _, _, (a, as), .there v, V => by
    show (a, Env.addVar as v V) = (a, Env.setVar as v (v.get as + V))
    rw [Env.addVar_eq_setVar as v V]
  | .counter :: _, _, (a, as), .there v, V => by
    show (a, Env.addVar as v V) = (a, Env.setVar as v (v.get as + V))
    rw [Env.addVar_eq_setVar as v V]

theorem CotMap.val_rename {Δ Δ' : Scope} {g : Ren Δ Δ'} {σ : Env Δ} {σ' : Env Δ'}
    (hg : g.Agrees σ σ') : (Γ : Scope) → (c : CotMap Γ Δ) → (c.rename g Γ).val σ' = c.val σ
  | [], _ => rfl
  | .tensor _ :: Γ, (a, c) => by
    show ((match a.map g with | some v => v.get σ' | none => 0), (c.rename g Γ).val σ') =
      ((match a with | some v => v.get σ | none => 0), c.val σ)
    rw [CotMap.val_rename hg Γ c]
    cases a with
    | none => rfl
    | some v => exact congrArg (·, c.val σ) (hg v)
  | .counter :: Γ, c => by
    show ((0 : ℕ), CotMap.val σ' (Γ := Γ) (CotMap.rename g Γ c)) = (0, CotMap.val σ (Γ := Γ) c)
    rw [CotMap.val_rename hg Γ c]

theorem CotMap.val_set {Δ : Scope} (σ : Env Δ) : (Γ : Scope) → {s : Shape} → (c : CotMap Γ Δ) →
    (v : Var Γ (.tensor s)) → (x : Var Δ (.tensor s)) →
    (c.set Γ v x).val σ = Env.setVar (c.val σ) v (x.get σ)
  | .tensor _ :: _, _, (_, _), .here, _ => rfl
  | .tensor _ :: Γ, _, (a, c), .there v, x => by
    show (_, (c.set Γ v x).val σ) = (_, Env.setVar (c.val σ) v (x.get σ))
    rw [CotMap.val_set σ Γ c v x]
  | .counter :: Γ, _, c, .there v, x => by
    show ((0 : ℕ), CotMap.val σ (Γ := Γ) (CotMap.set Γ c v x)) =
      (0, Env.setVar (CotMap.val σ (Γ := Γ) c) v (x.get σ))
    rw [CotMap.val_set σ Γ c v x]

theorem CotMap.val_get {Δ : Scope} (σ : Env Δ) : (Γ : Scope) → {s : Shape} → (c : CotMap Γ Δ) →
    (v : Var Γ (.tensor s)) →
    v.get (c.val σ) = match c.get Γ v with | some a => a.get σ | none => 0
  | .tensor _ :: _, _, (_, _), .here => rfl
  | .tensor _ :: Γ, _, (_, c), .there v => CotMap.val_get σ Γ c v
  | .counter :: Γ, _, c, .there v => CotMap.val_get σ Γ (c : CotMap Γ Δ) v

/-- **Adding to an accumulator.** -/
theorem addInto_spec {Γ : Scope} {R : List Shape} {s : Shape} {Δ : Scope} (c : CotMap Γ Δ)
    (v : Var Γ (.tensor s)) (x : Var Δ (.tensor s))
    (K : (Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R)) (σ : Env Δ)
    (Ψ : Env Γ → Values R) {u : Term Δ R}
    (hK : ∀ Δ' (g : Ren Δ Δ') c' (σ' : Env Δ') u', g.Agrees σ σ' → K Δ' g c' = some u' →
      u'.meaning σ' = Ψ (c'.val σ')) :
    addInto c v x K = some u → u.meaning σ = Ψ (Env.addVar (c.val σ) v (x.get σ)) := by
  intro hu
  have hcur := CotMap.val_get σ Γ c v
  rw [Env.addVar_eq_setVar, hcur]
  simp only [addInto] at hu
  split at hu
  · next hnone =>
    rw [hK Δ _ _ σ u (Ren.Agrees.id σ) hu, CotMap.val_set, hnone]
    simp
  · next a hsome =>
    simp only [Option.map_eq_some_iff] at hu
    obtain ⟨u', hu', rfl⟩ := hu
    show u'.meaning (Env.push ((fun i => a.get σ i + x.get σ i, ()) : Values [s]) σ) = _
    have hval := CotMap.val_rename (Δ' := .tensor s :: Δ) (g := fun w => Var.there w) (σ := σ)
      (σ' := ((fun i => a.get σ i + x.get σ i, σ) : Env (.tensor s :: Δ))) (fun w => rfl) Γ c
    rw [hK _ _ _ _ u' (fun w => rfl) hu', CotMap.val_set]
    erw [hval, hsome]
    rfl

/-- **Adding several values to accumulators.** -/
theorem addArgs_spec {Γ : Scope} {R : List Shape} : {Δ : Scope} → {ss : List Shape} →
    (c : CotMap Γ Δ) → (xs : Args Γ ss) → (vals : Args Δ ss) →
    (K : (Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R)) → (σ : Env Δ) →
    (Ψ : Env Γ → Values R) → {u : Term Δ R} →
    (∀ Δ' (g : Ren Δ Δ') c' (σ' : Env Δ') u', g.Agrees σ σ' → K Δ' g c' = some u' →
      u'.meaning σ' = Ψ (c'.val σ')) →
    addArgs c xs vals K = some u → u.meaning σ = Ψ (Env.addAt (c.val σ) xs (vals.get σ))
  | _, [], c, .nil, .nil, K, σ, Ψ, u, hK, hu => by
    simp only [addArgs] at hu
    exact hK _ _ _ σ u (Ren.Agrees.id σ) hu
  | _, _ :: _, c, .cons v vs, .cons x xs, K, σ, Ψ, u, hK, hu => by
    simp only [addArgs] at hu
    refine addInto_spec c v x _ σ (fun A => Ψ (Env.addAt A vs (xs.get σ))) ?_ hu
    intro Δ' f c' σ' u' hf hu'
    rw [addArgs_spec c' vs (xs.rename f) _ σ' Ψ (fun Δ'' g c'' σ'' u'' hg hK'' =>
      hK Δ'' _ c'' σ'' u'' (Ren.Agrees.comp hf hg) hK'') hu', Args.get_rename hf xs]

/-- **Reading the accumulators of new tensors as variables.** -/
theorem materialize_spec {R : List Shape} : {Δ : Scope} → (ss : List Shape) →
    (c : CotMap (Shape.kinds ss) Δ) →
    (K : (Δ' : Scope) → Ren Δ Δ' → Args Δ' ss → Option (Term Δ' R)) → (σ : Env Δ) →
    (Ψ : Values ss → Values R) → {u : Term Δ R} →
    (∀ Δ' (g : Ren Δ Δ') xs (σ' : Env Δ') u', g.Agrees σ σ' → K Δ' g xs = some u' →
      u'.meaning σ' = Ψ (xs.get σ')) →
    materialize ss c K = some u → u.meaning σ = Ψ (Env.toValues ss (c.val σ))
  | _, [], _, K, σ, Ψ, u, hK, hu => hK _ _ .nil σ u (Ren.Agrees.id σ) hu
  | _, s :: ss, (a, c), K, σ, Ψ, u, hK, hu => by
    have hrest : ∀ (Δ' : Scope) (f : Ren _ Δ') (x : Var Δ' (.tensor s)) (σ' : Env Δ') u',
        f.Agrees σ σ' →
        materialize ss (c.rename f _) (fun Δ'' g xs => K Δ'' (fun w => g (f w)) (.cons (g x) xs)) = some u' →
        u'.meaning σ' = Ψ (x.get σ', Env.toValues ss (c.val σ)) := by
      intro Δ' f x σ' u' hf hu'
      rw [materialize_spec ss (c.rename f _) _ σ' (fun V => Ψ (x.get σ', V)) (fun Δ'' g xs σ'' u'' hg hK'' => by
        rw [hK Δ'' _ _ σ'' u'' (Ren.Agrees.comp hf hg) hK'']
        show Ψ ((g x).get σ'', xs.get σ'') = _
        rw [hg x]) hu', CotMap.val_rename hf]
    cases a with
    | some x =>
      simp only [materialize] at hu
      exact hrest _ _ x σ u (Ren.Agrees.id σ) hu
    | none =>
      simp only [materialize, Option.map_eq_some_iff] at hu
      obtain ⟨u', hu', rfl⟩ := hu
      show u'.meaning (Env.push ((fun _ => ((0 : ℚ) : ℝ), ()) : Values [s]) σ) = _
      rw [hrest _ _ _ _ u' (fun w => rfl) hu']
      show Ψ ((fun _ => ((0 : ℚ) : ℝ)), _) = Ψ (0, _)
      rw [show (fun _ : Index s => ((0 : ℚ) : ℝ)) = (0 : Value s) from funext fun _ => by simp]

/-! ## Curves and differentiability -/

/-- A curve of environments whose tensors have derivatives `d` at `0` (counters constant). -/
def Env.HasDeriv : (Γ : Scope) → (ℝ → Env Γ) → Env Γ → Prop
  | [], _, _ => True
  | .tensor _ :: Γ, ρ, d =>
    (∀ i, HasDerivAt (fun τ => (ρ τ).1 i) (d.1 i) 0) ∧ Env.HasDeriv Γ (fun τ => (ρ τ).2) d.2
  | .counter :: Γ, ρ, d => (∀ τ, (ρ τ).1 = (ρ 0).1) ∧ Env.HasDeriv Γ (fun τ => (ρ τ).2) d.2

theorem Env.HasDeriv.var : {Γ : Scope} → {ρ : ℝ → Env Γ} → {d : Env Γ} → Env.HasDeriv Γ ρ d →
    ∀ {s : Shape} (v : Var Γ (.tensor s)) i, HasDerivAt (fun τ => v.get (ρ τ) i) (v.get d i) 0
  | .tensor _ :: _, _, _, h, _, .here, i => h.1 i
  | .tensor _ :: _, _, _, h, _, .there v, i => Env.HasDeriv.var h.2 v i
  | .counter :: _, _, _, h, _, .there v, i => Env.HasDeriv.var h.2 v i

theorem Env.HasDeriv.counter : {Γ : Scope} → {ρ : ℝ → Env Γ} → {d : Env Γ} → Env.HasDeriv Γ ρ d →
    ∀ (v : Var Γ .counter) τ, v.get (ρ τ) = v.get (ρ 0)
  | .counter :: _, _, _, h, .here, τ => h.1 τ
  | .tensor _ :: _, _, _, h, .there v, τ => Env.HasDeriv.counter h.2 v τ
  | .counter :: _, _, _, h, .there v, τ => Env.HasDeriv.counter h.2 v τ

theorem Env.HasDeriv.index {Γ : Scope} {ρ : ℝ → Env Γ} {d : Env Γ} (h : Env.HasDeriv Γ ρ d)
    (e : IndexExpr Γ) (τ : ℝ) : e.eval (ρ τ) = e.eval (ρ 0) := by
  induction e with
  | lit n => rfl
  | var v => exact h.counter v τ
  | add a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | mul a b iha ihb => simp [IndexExpr.eval, iha, ihb]
  | sub a b iha ihb => simp [IndexExpr.eval, iha, ihb]

theorem Env.HasDeriv.args {Γ : Scope} {ρ : ℝ → Env Γ} {d : Env Γ} (h : Env.HasDeriv Γ ρ d) :
    ∀ {ss : List Shape} (xs : Args Γ ss), Values.HasDeriv ss (fun τ => xs.get (ρ τ)) (xs.get d)
  | [], .nil => trivial
  | _ :: _, .cons v rest => ⟨fun i => h.var v i, h.args rest⟩

theorem Env.HasDeriv.push {Γ : Scope} {ρ : ℝ → Env Γ} {d : Env Γ} (h : Env.HasDeriv Γ ρ d) :
    ∀ (ss : List Shape) {V : ℝ → Values ss} {W : Values ss}, Values.HasDeriv ss V W →
      Env.HasDeriv (Shape.kinds ss ++ Γ) (fun τ => Env.push (V τ) (ρ τ)) (Env.push W d)
  | [], _, _, _ => h
  | _ :: ss, _, _, hV => ⟨hV.1, h.push ss hV.2⟩

theorem Values.hasDerivAt_dot : (r : List Shape) → (Y : Values r) → {W : ℝ → Values r} →
    {dW : Values r} → Values.HasDeriv r W dW →
    HasDerivAt (fun τ => Values.dot r Y (W τ)) (Values.dot r Y dW) 0
  | [], _, _, _, _ => hasDerivAt_const _ _
  | _ :: r, Y, _, _, h =>
    (HasDerivAt.fun_sum fun i _ => (h.1 i).const_mul (Y.1 i)).add (Values.hasDerivAt_dot r Y.2 h.2)

theorem CotMap.val_push {Γ Δ : Scope} (σ : Env Δ) : (outs : List Shape) → (c : CotMap Γ Δ) →
    (c.push outs).val σ = Env.push (Values.zero' outs) (c.val σ)
  | [], _ => rfl
  | _ :: outs, c => by
    show (0, (c.push outs).val σ) = (0, Env.push (Values.zero' outs) (c.val σ))
    rw [CotMap.val_push σ outs c]

theorem CotMap.split_val {Γ Δ : Scope} (σ : Env Δ) : (outs : List Shape) →
    (c : CotMap (Shape.kinds outs ++ Γ) Δ) →
    Env.split outs (c.val σ) = (Env.toValues outs ((c.pop outs).1.val σ), (c.pop outs).2.val σ)
  | [], _ => rfl
  | s :: outs, (a, c) => by
    show ((_, (Env.split outs (c.val σ)).1), (Env.split outs (c.val σ)).2) =
      ((_, Env.toValues outs ((c.pop outs).1.val σ)), (c.pop outs).2.val σ)
    rw [CotMap.split_val σ outs c]

/-- Every operation of `t` is applied where it is differentiable (`t` loop-free). -/
def Term.Defined : {Γ : Scope} → {r : List Shape} → Term Γ r → Env Γ → Prop
  | _, _, .ret _, _ => True
  | _, _, .op o ι xs body, ρ => o.derivative.defined (fun j => (ι j).eval ρ) (xs.get ρ) ∧
      body.Defined (Env.push (o.meaning (fun j => (ι j).eval ρ) (xs.get ρ)) ρ)
  | _, _, .loop .., _ => False

/-! ## The gradient program -/

/-- **Reverse mode.** The program, in scope `Δ` (reached from `t`'s by `f`), adding the gradient
of `⟨ys, t⟩` to the accumulators `c`, then continuing with `K`. -/
def Term.revK {R : List Shape} : {Γ : Scope} → {r : List Shape} → Term Γ r → (Δ : Scope) →
    Ren Γ Δ → Args Δ r → CotMap Γ Δ →
    ((Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R)) → Option (Term Δ R)
  | _, _, .ret xs, _, _, ys, c, K => addArgs c xs ys K
  | Γ, _, @Term.op _ _ outs _ o ι xs body, Δ, f, ys, c, K =>
    (body.revK (Shape.kinds outs ++ Δ) (Ren.liftMany f outs) (ys.rename (Ren.weaken outs))
        ((c.rename (Ren.weaken outs) Γ).push outs) fun Δ₂ g c₂ =>
      materialize outs (c₂.pop outs).1 fun Δ₃ h ys' =>
        (o.rule (fun j => (ι j).rename fun v => h (g (Ren.weaken outs (f v))))
            (xs.rename fun v => h (g (Ren.weaken outs (f v)))) ys').bindK fun Δ₄ k xs' =>
          addArgs (((c₂.pop outs).2.rename h Γ).rename k Γ) xs xs' fun Δ₅ m c₅ =>
            K Δ₅ (fun v => m (k (h (g (Ren.weaken outs v))))) c₅).map
      (.op o (fun j => (ι j).rename f) (xs.rename f))
  | _, _, .loop .., _, _, _, _, _ => none

/-- **Reverse mode is correct.** Along any curve `ρ` of inputs with derivative `d` (where `t` is
differentiable), the program built by `revK` hands its continuation accumulators whose values `A`
satisfy: the derivative of `⟨ys, t(ρ τ)⟩` is `⟨A, d⟩ - ⟨c, d⟩`. That is, `revK` adds exactly the
gradient of `⟨ys, t⟩` to the accumulators. -/
theorem Term.revK_spec {R : List Shape} {Γ : Scope} {r : List Shape} (t : Term Γ r) :
    ∀ (Δ : Scope) (f : Ren Γ Δ) (ys : Args Δ r) (c : CotMap Γ Δ)
      (K : (Δ' : Scope) → Ren Δ Δ' → CotMap Γ Δ' → Option (Term Δ' R))
      (ρ : ℝ → Env Γ) (d : Env Γ) (σ : Env Δ) (Ψ : Env Γ → Values R) {u : Term Δ R},
      Env.HasDeriv Γ ρ d → f.Agrees (ρ 0) σ → t.Defined (ρ 0) →
      (∀ Δ' (g : Ren Δ Δ') c' (σ' : Env Δ') u', g.Agrees σ σ' → K Δ' g c' = some u' →
        u'.meaning σ' = Ψ (c'.val σ')) →
      t.revK Δ f ys c K = some u →
      ∃ A, u.meaning σ = Ψ A ∧ HasDerivAt (fun τ => Values.dot r (ys.get σ) (t.meaning (ρ τ)))
        (Env.dot Γ A d - Env.dot Γ (c.val σ) d) 0 := by
  induction t with
  | ret xs =>
    intro Δ f ys c K ρ d σ Ψ u hρ hf _ hK hu
    refine ⟨_, addArgs_spec c xs ys K σ Ψ hK hu, ?_⟩
    rw [Env.dot_addAt, add_sub_cancel_left]
    exact Values.hasDerivAt_dot _ _ (hρ.args xs)
  | @op Γ ins outs r o ι xs body ih =>
    intro Δ f ys c K ρ d σ Ψ u hρ hf hdef hK hu
    simp only [Term.revK, Option.map_eq_some_iff] at hu
    obtain ⟨u₂, hu₂, rfl⟩ := hu
    set ι0 : Fin o.indices → ℕ := fun j => (ι j).eval (ρ 0)
    set x0 := xs.get (ρ 0)
    set D := o.derivative
    have hι : (fun j => ((ι j).rename f).eval σ) = ι0 :=
      funext fun j => IndexExpr.eval_rename hf (ι j)
    have hxs : (xs.rename f).get σ = x0 := Args.get_rename hf xs
    -- the curve of the body's inputs
    have hρ₁ := hρ.push outs (D.jvpLaw ι0 (fun τ => xs.get (ρ τ)) (xs.get d) (hρ.args xs) hdef.1)
    have hf₁ : Ren.Agrees (Ren.liftMany f outs) (Env.push (o.meaning ι0 x0) (ρ 0))
        (Env.push (o.meaning ι0 x0) σ) := Ren.Agrees.push hf outs _
    obtain ⟨A₁, hA₁, hderiv⟩ := ih (Shape.kinds outs ++ Δ) (Ren.liftMany f outs)
      (ys.rename (Ren.weaken outs)) ((c.rename (Ren.weaken outs) Γ).push outs) _
      (fun τ => Env.push (o.meaning ι0 (xs.get (ρ τ))) (ρ τ))
      (Env.push (D.jvp ι0 x0 (xs.get d)) d) (Env.push (o.meaning ι0 x0) σ)
      (fun A => Ψ (Env.addAt (Env.split outs A).2 xs (D.vjp ι0 x0 (Env.split outs A).1)))
      hρ₁ hf₁ hdef.2 (by
          intro Δ₂ g c₂ σ₂ u₂' hg hK₂
          have hg' : Ren.Agrees (fun v => g (Ren.weaken outs v)) σ σ₂ :=
            Ren.Agrees.comp (Ren.weaken_agrees outs (o.meaning ι0 x0) σ) hg
          rw [CotMap.split_val]
          refine materialize_spec outs _ _ σ₂
            (fun Y => Ψ (Env.addAt ((c₂.pop outs).2.val σ₂) xs (D.vjp ι0 x0 Y))) ?_ hK₂
          intro Δ₃ h ys' σ₃ u₃ hh hK₃
          have hfh : Ren.Agrees (fun v => h (g (Ren.weaken outs (f v)))) (ρ 0) σ₃ :=
            Ren.Agrees.comp hf (Ren.Agrees.comp hg' hh)
          refine Term.bindK_spec _ _ (fun X => Ψ (Env.addAt ((c₂.pop outs).2.val σ₂) xs X)) σ₃ ?_ hK₃ |>.trans ?_
          · intro Δ₄ k xs' σ₄ u₄ hk hK₄
            rw [addArgs_spec _ xs xs' _ σ₄ Ψ (fun Δ₅ m c₅ σ₅ u₅ hm hK₅ =>
              hK Δ₅ _ c₅ σ₅ u₅ (Ren.Agrees.comp hg' (Ren.Agrees.comp hh (Ren.Agrees.comp hk hm))) hK₅) hK₄,
              CotMap.val_rename hk, CotMap.val_rename hh]
          · rw [Op.rule_meaning, Args.get_rename hfh xs]
            congr 3
            exact funext fun j => IndexExpr.eval_rename hfh (ι j)) hu₂
    refine ⟨Env.addAt (Env.split outs A₁).2 xs (D.vjp ι0 x0 (Env.split outs A₁).1), ?_, ?_⟩
    · show u₂.meaning (Env.push (o.meaning (fun j => ((ι j).rename f).eval σ) ((xs.rename f).get σ)) σ) = _
      rw [hι, hxs]; exact hA₁
    · have hys : (ys.rename (Ren.weaken outs)).get (Env.push (o.meaning ι0 x0) σ) = ys.get σ :=
        Args.get_rename (Ren.weaken_agrees outs _ σ) ys
      have hfun : (fun τ => Values.dot r (ys.get σ) ((Term.op o ι xs body).meaning (ρ τ))) =
          fun τ => Values.dot r ((ys.rename (Ren.weaken outs)).get (Env.push (o.meaning ι0 x0) σ))
            (body.meaning (Env.push (o.meaning ι0 (xs.get (ρ τ))) (ρ τ))) := by
        funext τ
        rw [hys]
        simp only [Term.meaning]
        rw [show (fun j => (ι j).eval (ρ τ)) = ι0 from funext fun j => hρ.index (ι j) τ]
      rw [hfun]
      convert hderiv using 1
      rw [CotMap.val_push, CotMap.val_rename (Ren.weaken_agrees outs _ σ),
        Env.dot_push, Values.dot_zero_left, zero_add]
      conv_rhs => rw [← Env.push_split outs A₁, Env.dot_push]
      rw [Env.dot_addAt, D.adjoint ι0 x0 _ _ hdef.1]
      ring
  | loop => intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ hu; simp [Term.revK] at hu

end Axle
