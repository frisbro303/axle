import Axle.Program.Expr
import Axle.Term.Build

/-! # From traced programs to programs that run

`Expr.compile` turns a traced program into a `Term`: every operation becomes one named step, names
become variables in scope. It fails (`none`) only if the traced program reads a name it never
bound. `Expr.meaning_compile`: the compiled program means what the traced one does. -/

namespace Axle

/-- Names in scope: each name with the variable it stands for (innermost first). -/
abbrev NameMap (Γ : Scope) := List (Name × (k : Kind) × Var Γ k)

/-- The variable a name of kind `k` stands for. -/
def NameMap.lookup {Γ : Scope} : NameMap Γ → Name → (k : Kind) → Option (Var Γ k)
  | [], _, _ => none
  | (n', ⟨k', v⟩) :: σ, n, k =>
    if h : n' = n ∧ k' = k then some (h.2 ▸ v) else NameMap.lookup σ n k

def NameMap.rename {Γ Δ : Scope} (f : Ren Γ Δ) (σ : NameMap Γ) : NameMap Δ :=
  σ.map fun e => (e.1, ⟨e.2.1, f e.2.2⟩)

/-- Forget a name (before binding it again). -/
def NameMap.erase {Γ : Scope} (σ : NameMap Γ) (n : Name) : NameMap Γ := σ.filter (·.1 ≠ n)

/-- Every name stands for a variable with its value. -/
def NameMap.Consistent {Γ : Scope} (σ : NameMap Γ) (ρN : NEnv) (ρ : Env Γ) : Prop :=
  ∀ e ∈ σ, match e with
    | (n, ⟨.tensor s, v⟩) => v.get ρ = ρN.val s n
    | (n, ⟨.counter, v⟩) => v.get ρ = ρN.ctr n

/-- Result `k` among new tensors `outs`. -/
def outVar {Γ : Scope} : (outs : List Shape) → (k : Fin outs.length) →
    Var (Shape.kinds outs ++ Γ) (.tensor (outs.get k))
  | _ :: _, ⟨0, _⟩ => .here
  | _ :: outs, ⟨k + 1, h⟩ => .there (outVar outs ⟨k, Nat.lt_of_succ_lt_succ h⟩)

/-- The variables of arguments as a map from a program's inputs. -/
def argRen {Δ : Scope} : {ss : List Shape} → Args Δ ss → Ren (Shape.kinds ss) Δ
  | _ :: _, .cons v _, _, .here => v
  | _ :: _, .cons _ rest, _, .there w => argRen rest w

/-- Index arithmetic over named counters, as index arithmetic over counters in scope. -/
def Idx.compile {Γ : Scope} (σ : NameMap Γ) : Idx → Option (IndexExpr Γ)
  | .lit n => some (.lit n)
  | .var n => (σ.lookup n .counter).map .var
  | .add a b => do some (.add (← a.compile σ) (← b.compile σ))
  | .mul a b => do some (.mul (← a.compile σ) (← b.compile σ))
  | .sub a b => do some (.sub (← a.compile σ) (← b.compile σ))

/-- Compile finitely many index expressions. -/
def Idx.compileAll {Γ : Scope} (σ : NameMap Γ) : (m : ℕ) → (Fin m → Idx) → Option (Fin m → IndexExpr Γ)
  | 0, _ => some Fin.elim0
  | m + 1, ι => do
    let a ← (ι 0).compile σ
    let rest ← Idx.compileAll σ m (fun j => ι j.succ)
    some (Fin.cases a rest)

mutual

/-- **Compile a traced program**, continuing with `K` on the variable holding its value. -/
def Expr.compile {r : List Shape} : {s : Shape} → Expr s → (Γ : Scope) → NameMap Γ →
    ((Δ : Scope) → Ren Γ Δ → Var Δ (.tensor s) → Option (Term Δ r)) → Option (Term Γ r)
  | s, .arg n, Γ, σ, K => (σ.lookup n (.tensor s)).bind (K Γ fun v => v)
  | _, @Expr.op ins outs o k ι args, Γ, σ, K =>
    Exprs.compile args Γ σ fun Δ f xs => do
      let ι' ← Idx.compileAll (σ.rename f) o.indices ι
      let body ← K (Shape.kinds outs ++ Δ) (fun v => Ren.weaken outs (f v)) (outVar outs k)
      some (.op o ι' xs body)
  | _, .share (t := t) b v body, Γ, σ, K =>
    v.compile Γ σ fun Δ f x =>
      body.compile Δ ((b, ⟨.tensor t, x⟩) :: (σ.rename f).erase b) fun Δ' g y => K Δ' (fun v => g (f v)) y
  | s, .loop n down x init step, Γ, σ, K =>
    init.compile Γ σ fun Δ f v => do
      let σs : NameMap (.counter :: Shape.kinds [s] ++ Δ) :=
        (x, ⟨.counter, .here⟩) :: (x, ⟨.tensor s, .there .here⟩) ::
          ((σ.rename f).erase x).rename (fun w => .there (.there w))
      let stepT ← step.compile _ σs fun _ _ y => some (.ret (.cons y .nil))
      let bodyT ← K (Shape.kinds [s] ++ Δ) (fun w => .there (f w)) .here
      some (.loop n down (.cons v .nil) stepT bodyT)
  | _, .call t args, Γ, σ, K =>
    Exprs.compile args Γ σ fun Δ f xs =>
      (t.rename (argRen xs)).bindK fun Δ' g ys =>
        match ys with
        | .cons y .nil => K Δ' (fun v => g (f v)) y

/-- Compile several traced programs, continuing with their variables. -/
def Exprs.compile {r : List Shape} : {ss : List Shape} → Exprs ss → (Γ : Scope) → NameMap Γ →
    ((Δ : Scope) → Ren Γ Δ → Args Δ ss → Option (Term Δ r)) → Option (Term Γ r)
  | _, .nil, Γ, _, K => K Γ (fun v => v) .nil
  | _, .cons e es, Γ, σ, K =>
    e.compile Γ σ fun Δ f x =>
      Exprs.compile es Δ (σ.rename f) fun Δ' g xs => K Δ' (fun v => g (f v)) (.cons (g x) xs)

end

end Axle

/-! ## Correctness -/

namespace Axle

section Lemmas

variable {Γ Δ : Scope}

theorem outVar_get (ρ : Env Γ) : (outs : List Shape) → (V : Values outs) → (k : Fin outs.length) →
    (outVar outs k).get (Env.push V ρ) = V.get k
  | _ :: _, (_, _), ⟨0, _⟩ => rfl
  | _ :: outs, (_, Vs), ⟨k + 1, h⟩ => outVar_get ρ outs Vs ⟨k, Nat.lt_of_succ_lt_succ h⟩

theorem argRen_agrees (ρ : Env Δ) : {ss : List Shape} → (xs : Args Δ ss) →
    Ren.Agrees (argRen xs) (Env.ofValues (xs.get ρ)) ρ
  | _ :: _, .cons v _, _, .here => rfl
  | _ :: _, .cons _ rest, _, .there w => argRen_agrees ρ rest w

theorem NameMap.Consistent.rename {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ} {f : Ren Γ Δ}
    {ρ' : Env Δ} (h : σ.Consistent ρN ρ) (hf : f.Agrees ρ ρ') : (σ.rename f).Consistent ρN ρ' := by
  intro e he
  simp only [NameMap.rename, List.mem_map] at he
  obtain ⟨⟨n, k, v⟩, hmem, rfl⟩ := he
  have := h _ hmem
  cases k with
  | tensor s => exact (hf v).trans this
  | counter => exact (hf v).trans this

theorem NameMap.lookup_sound {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ} (h : σ.Consistent ρN ρ) :
    ∀ {n : Name} {k : Kind} {v : Var Γ k}, σ.lookup n k = some v →
      match k, v with
      | .tensor s, v => v.get ρ = ρN.val s n
      | .counter, v => v.get ρ = ρN.ctr n := by
  induction σ with
  | nil => intro n k v hv; simp [NameMap.lookup] at hv
  | cons e σ ih =>
    intro n k v hv
    obtain ⟨n', k', v'⟩ := e
    simp only [NameMap.lookup] at hv
    split_ifs at hv with hk
    · obtain ⟨rfl, rfl⟩ := hk
      simp only [Option.some.injEq] at hv
      subst hv
      have := h _ List.mem_cons_self
      cases k' <;> exact this
    · exact ih (fun e he => h e (List.mem_cons_of_mem _ he)) hv

theorem Idx.compile_sound {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ} (h : σ.Consistent ρN ρ) :
    ∀ (e : Idx) {e' : IndexExpr Γ}, e.compile σ = some e' → e'.eval ρ = e.eval ρN.ctr
  | .lit n, _, he => by simp only [Idx.compile, Option.some.injEq] at he; subst he; rfl
  | .var n, _, he => by
    simp only [Idx.compile, Option.map_eq_some_iff] at he
    obtain ⟨v, hv, rfl⟩ := he
    exact NameMap.lookup_sound h hv
  | .add a b, _, he => by
    simp only [Idx.compile, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨a', ha, b', hb, rfl⟩ := he
    simp [IndexExpr.eval, Idx.eval, Idx.compile_sound h a ha, Idx.compile_sound h b hb]
  | .mul a b, _, he => by
    simp only [Idx.compile, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨a', ha, b', hb, rfl⟩ := he
    simp [IndexExpr.eval, Idx.eval, Idx.compile_sound h a ha, Idx.compile_sound h b hb]
  | .sub a b, _, he => by
    simp only [Idx.compile, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at he
    obtain ⟨a', ha, b', hb, rfl⟩ := he
    simp [IndexExpr.eval, Idx.eval, Idx.compile_sound h a ha, Idx.compile_sound h b hb]

theorem Idx.compileAll_sound {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ} (h : σ.Consistent ρN ρ) :
    ∀ (m : ℕ) (ι : Fin m → Idx) {ι' : Fin m → IndexExpr Γ}, Idx.compileAll σ m ι = some ι' →
      ∀ j, (ι' j).eval ρ = (ι j).eval ρN.ctr
  | 0, _, _, _, j => j.elim0
  | m + 1, ι, _, hι, j => by
    simp only [Idx.compileAll, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hι
    obtain ⟨a, ha, rest, hrest, rfl⟩ := hι
    refine Fin.cases ?_ (fun j => ?_) j
    · exact Idx.compile_sound h _ ha
    · exact Idx.compileAll_sound h m _ hrest j

theorem NameMap.Consistent.erase_set {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ}
    (h : σ.Consistent ρN ρ) (t : Shape) (b : Name) (X : Value t) :
    (σ.erase b).Consistent (ρN.set t b X) ρ := by
  intro e he
  simp only [NameMap.erase, List.mem_filter, decide_eq_true_eq] at he
  obtain ⟨n, k, v⟩ := e
  have := h _ he.1
  cases k with
  | tensor s =>
    show v.get ρ = (ρN.set t b X).val s n
    simp only [NEnv.set]; rw [dif_neg (fun h' => he.2 h'.2)]; exact this
  | counter => exact this

theorem NameMap.Consistent.erase_setCtr {σ : NameMap Γ} {ρN : NEnv} {ρ : Env Γ}
    (h : σ.Consistent ρN ρ) (b : Name) (c : ℕ) : (σ.erase b).Consistent (ρN.setCtr b c) ρ := by
  intro e he
  simp only [NameMap.erase, List.mem_filter, decide_eq_true_eq] at he
  obtain ⟨n, k, v⟩ := e
  have := h _ he.1
  cases k with
  | tensor s => exact this
  | counter =>
    show v.get ρ = (ρN.setCtr b c).ctr n
    simp only [NEnv.setCtr]; rw [if_neg he.2]; exact this

theorem NameMap.erase_erase {σ : NameMap Γ} (b : Name) : (σ.erase b).erase b = σ.erase b := by
  simp [NameMap.erase, List.filter_filter]

theorem NameMap.erase_rename {σ : NameMap Γ} (f : Ren Γ Δ) (b : Name) :
    (σ.rename f).erase b = (σ.erase b).rename f := by
  simp [NameMap.erase, NameMap.rename, List.filter_map, Function.comp_def]

/-- One value as a list of one. -/
def Values.single {s : Shape} (v : Value s) : Values [s] := (v, ())

theorem iterate_single {s : Shape} (f : ℕ → Value s → Value s) (F : ℕ → Values [s] → Values [s])
    (hF : ∀ j M, F j (Values.single M) = Values.single (f j M)) : ∀ (m : ℕ) (V : Value s),
      iterate F m (Values.single V) = Values.single (iterate f m V)
  | 0, _ => rfl
  | m + 1, V => by
    show F m (iterate F m (Values.single V)) = Values.single (f m (iterate f m V))
    rw [iterate_single f F hF m V]; exact hF m _

end Lemmas

mutual

theorem Expr.compile_spec {r : List Shape} : {s : Shape} → (e : Expr s) → (Γ : Scope) →
    (σ : NameMap Γ) → (K : (Δ : Scope) → Ren Γ Δ → Var Δ (.tensor s) → Option (Term Δ r)) →
    (ρN : NEnv) → (ρ : Env Γ) → (Φ : Value s → Values r) → {t : Term Γ r} →
    σ.Consistent ρN ρ →
    (∀ Δ (f : Ren Γ Δ) (v : Var Δ (.tensor s)) (ρ' : Env Δ) t', f.Agrees ρ ρ' → K Δ f v = some t' →
      t'.meaning ρ' = Φ (v.get ρ')) →
    e.compile Γ σ K = some t → t.meaning ρ = Φ (e.eval ρN)
  | s, .arg n, Γ, σ, K, ρN, ρ, Φ, t, hσ, hK, ht => by
    simp only [Expr.compile, Option.bind_eq_some_iff] at ht
    obtain ⟨v, hv, ht⟩ := ht
    rw [hK Γ _ v ρ t (Ren.Agrees.id ρ) ht]
    exact congrArg Φ (NameMap.lookup_sound hσ hv)
  | _, @Expr.op ins outs o k ι args, Γ, σ, K, ρN, ρ, Φ, t, hσ, hK, ht => by
    simp only [Expr.compile] at ht
    refine Exprs.compile_spec args Γ σ _ ρN ρ
      (fun V => Φ ((o.meaning (fun j => (ι j).eval ρN.ctr) V).get k)) hσ ?_ ht
    intro Δ f xs ρ' t' hf hK'
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hK'
    obtain ⟨ι', hι', body, hbody, rfl⟩ := hK'
    have hσ' := hσ.rename hf
    have hιe : (fun j => (ι' j).eval ρ') = fun j => (ι j).eval ρN.ctr :=
      funext (Idx.compileAll_sound hσ' _ ι hι')
    simp only [Term.meaning]
    rw [hK _ _ _ _ body (Ren.Agrees.comp hf (Ren.weaken_agrees outs _ ρ')) hbody, outVar_get, hιe]
  | _, .share (t := t) b v body, Γ, σ, K, ρN, ρ, Φ, u, hσ, hK, hu => by
    simp only [Expr.compile] at hu
    refine Expr.compile_spec v Γ σ _ ρN ρ (fun V => Φ (body.eval (ρN.set t b V))) hσ ?_ hu
    intro Δ f x ρ' t' hf hK'
    refine Expr.compile_spec body Δ _ _ (ρN.set t b (x.get ρ')) ρ' Φ ?_ ?_ hK'
    · intro e he
      rcases List.mem_cons.mp he with rfl | he
      · show x.get ρ' = (ρN.set t b (x.get ρ')).val t b
        simp [NEnv.set]
      · exact (hσ.rename hf).erase_set t b _ e he
    · intro Δ' g y ρ'' t'' hg hK''
      exact hK Δ' _ y ρ'' t'' (Ren.Agrees.comp hf hg) hK''
  | s, .loop n down x init step, Γ, σ, K, ρN, ρ, Φ, u, hσ, hK, hu => by
    simp only [Expr.compile] at hu
    refine Expr.compile_spec init Γ σ _ ρN ρ
      (fun V => Φ (iterate (fun j M => step.eval ((ρN.setCtr x (counterAt down n j)).set s x M)) n V))
      hσ ?_ hu
    intro Δ f v ρ' t' hf hK'
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hK'
    obtain ⟨stepT, hstep, bodyT, hbody, rfl⟩ := hK'
    have hσ' := hσ.rename hf
    have hS : ∀ j (M : Value s), stepT.meaning ((counterAt down n j, Env.push (Values.single M) ρ') :
        Env (.counter :: Shape.kinds [s] ++ Δ)) =
        Values.single (step.eval ((ρN.setCtr x (counterAt down n j)).set s x M)) := by
      intro j M
      refine Expr.compile_spec step _ _ _ ((ρN.setCtr x (counterAt down n j)).set s x M) _
        Values.single ?_ ?_ hstep
      · intro e he
        rcases List.mem_cons.mp he with rfl | he
        · show counterAt down n j = ((ρN.setCtr x (counterAt down n j)).set s x M).ctr x
          simp [NEnv.set, NEnv.setCtr]
        rcases List.mem_cons.mp he with rfl | he
        · show M = ((ρN.setCtr x (counterAt down n j)).set s x M).val s x
          simp [NEnv.set]
        · have h1 := (hσ'.erase_setCtr x (counterAt down n j)).erase_set s x M
          have h2 := NameMap.Consistent.rename (Δ := Kind.counter :: (Shape.kinds [s] ++ Δ)) h1
            (f := fun w => Var.there (Var.there w))
            (ρ' := ((counterAt down n j, Env.push (Values.single M) ρ') :
              Env (.counter :: Shape.kinds [s] ++ Δ))) (fun _ => rfl)
          rw [NameMap.erase_erase] at h2
          exact h2 e he
      · intro Δ' g y ρ'' t'' _ hK''
        simp only [Option.some.injEq] at hK''
        subst hK''
        rfl
    simp only [Term.meaning]
    rw [hK _ _ _ _ bodyT (fun w => hf w) hbody]
    show Φ ((Env.push (iterate _ n (Values.single (v.get ρ'))) ρ').1) = _
    rw [iterate_single _ _ hS n (v.get ρ')]
    rfl
  | _, .call t args, Γ, σ, K, ρN, ρ, Φ, u, hσ, hK, hu => by
    simp only [Expr.compile] at hu
    refine Exprs.compile_spec args Γ σ _ ρN ρ (fun V => Φ (t.meaning (Env.ofValues V)).1) hσ ?_ hu
    intro Δ f xs ρ' t' hf hK'
    have := Term.bindK_spec (t.rename (argRen xs)) _ (fun W => Φ W.1) ρ' (u := t') ?_ hK'
    · rw [this, Term.meaning_rename t (argRen xs) _ ρ' (argRen_agrees ρ' xs)]
    · intro Δ' g ys ρ'' u' hg hK''
      match ys, hK'' with
      | .cons y .nil, hK'' =>
        rw [hK Δ' _ y ρ'' u' (Ren.Agrees.comp hf hg) hK'']
        rfl

theorem Exprs.compile_spec {r : List Shape} : {ss : List Shape} → (es : Exprs ss) → (Γ : Scope) →
    (σ : NameMap Γ) → (K : (Δ : Scope) → Ren Γ Δ → Args Δ ss → Option (Term Δ r)) →
    (ρN : NEnv) → (ρ : Env Γ) → (Φ : Values ss → Values r) → {t : Term Γ r} →
    σ.Consistent ρN ρ →
    (∀ Δ (f : Ren Γ Δ) (xs : Args Δ ss) (ρ' : Env Δ) t', f.Agrees ρ ρ' → K Δ f xs = some t' →
      t'.meaning ρ' = Φ (xs.get ρ')) →
    Exprs.compile es Γ σ K = some t → t.meaning ρ = Φ (Exprs.eval ρN es)
  | _, .nil, Γ, _, K, _, ρ, Φ, t, _, hK, ht => by
    simp only [Exprs.compile] at ht
    exact hK Γ _ .nil ρ t (Ren.Agrees.id ρ) ht
  | _, .cons e es, Γ, σ, K, ρN, ρ, Φ, t, hσ, hK, ht => by
    simp only [Exprs.compile] at ht
    refine Expr.compile_spec e Γ σ _ ρN ρ (fun V => Φ (V, Exprs.eval ρN es)) hσ ?_ ht
    intro Δ f x ρ' t' hf hK'
    refine Exprs.compile_spec es Δ _ _ ρN ρ' (fun Vs => Φ (x.get ρ', Vs)) (hσ.rename hf) ?_ hK'
    intro Δ' g xs ρ'' t'' hg hK''
    rw [hK Δ' _ _ ρ'' t'' (Ren.Agrees.comp hf hg) hK'']
    show Φ ((g x).get ρ'', xs.get ρ'') = _
    rw [hg x]

end

end Axle
