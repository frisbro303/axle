import Axle.Program.Compile

/-! # The compiler is correct

`Expr.compile_spec`: if an expression compiles, the StableHLO program means what the expression
does. The proof goes operation by operation (`FOp.emit_spec`, `emitIndex_spec`), and through
names (`NameMap.Consistent`: every name in scope stands for a variable holding its value). -/

namespace Axle

open StableHLO

variable {ft : FloatType}

/-! ## Operations -/

theorem op1_spec {Δ : Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
    {o : Op ins t} {xs : Args Δ ins} {K : Cont Δ t r} {ρ : Vals Δ} {Φ : t.Val → Vals r}
    (hK : ContSpec K ρ Φ) {p : Prog Δ r} (h : op1 o xs K = some p) :
    p.meaning ρ = Φ (o.meaning (xs.get ρ)) := by
  unfold op1 at h
  obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
  exact hK _ _ _ _ body (Ren.Agrees.there ρ _) hb

theorem Index.equivFin_cons_zero_val (s : Shape) (j : Index s) :
    ((((Equiv.refl (Fin 1)).prodCongr (Index.equivFin s)).trans
      (finProdFinEquiv.trans (finCongr (List.prod_cons).symm))) ((0 : Fin 1), j)).val =
      (Index.equivFin s j).val := by
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Equiv.refl_apply, Prod.map, finCongr_apply,
    Fin.val_cast, finProdFinEquiv_apply_val]
  simp

theorem Index.equivFin_append_nil_val : (s : Shape) → (i : Index s) →
    (Index.equivFin (s ++ []) (Index.append [] i ())).val = (Index.equivFin s i).val
  | [], () => rfl
  | n :: s, (a, i) => by
    have ih := Index.equivFin_append_nil_val s i
    show ((((Equiv.refl (Fin n)).prodCongr (Index.equivFin (s ++ []))).trans
        (finProdFinEquiv.trans (finCongr (List.prod_cons).symm))) (a, Index.append [] i ())).val =
      ((((Equiv.refl (Fin n)).prodCongr (Index.equivFin s)).trans
        (finProdFinEquiv.trans (finCongr (List.prod_cons).symm))) (a, i)).val
    simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Equiv.refl_apply, Prod.map, finCongr_apply,
      Fin.val_cast, finProdFinEquiv_apply_val, ih]
    simp [Shape.size]

theorem Index.equivFin_append_nil_symm (s : Shape) (h : Shape.size (s ++ []) = s.size)
    (i : Index s) :
    (Index.equivFin (s ++ [])).symm (Fin.cast h.symm (Index.equivFin s i)) = Index.append [] i () := by
  apply (Index.equivFin (s ++ [])).injective
  rw [Equiv.apply_symm_apply]
  exact Fin.ext (Index.equivFin_append_nil_val s i).symm

theorem Index.equivFin_one_val (s : Shape) (q : Index (1 :: s)) :
    (Index.equivFin (1 :: s) q).val = (Index.equivFin s q.2).val := by
  rcases q with ⟨a, j⟩
  have ha : a = 0 := Subsingleton.elim _ _
  subst ha
  exact Index.equivFin_cons_zero_val s j

theorem Index.equivFin_one_symm_snd (s : Shape) (h : s.size = Shape.size (1 :: s)) (i : Index s) :
    ((Index.equivFin (1 :: s)).symm (Fin.cast h (Index.equivFin s i))).2 = i := by
  apply (Index.equivFin s).injective
  apply Fin.ext
  rw [← Index.equivFin_one_val, Equiv.apply_symm_apply]
  rfl

theorem FOp.emit_spec {Δ : Scope} {r : List TensorType} : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (xs : Args Δ (ins.map (ty ft))) → (K : Cont Δ (ty ft s) r) →
    (ρ : Vals Δ) → (Φ : Value s → Vals r) → {p : Prog Δ r} → ContSpec K ρ Φ →
    o.emit ft xs K = some p → p.meaning ρ = Φ (o.meaning (ofVals ft (xs.get ρ)))
  | _, _, .const s c, _, _, _, Φ, _, hK, h => by
    rw [op1_spec hK h]
    congr 1
    funext _
    simp [Op.meaning, FOp.meaning, ElemType.litVal, FloatLit.val, Rat.cast_def]
  | _, _, .eye n, _, _, _, Φ, _, hK, h => by
    obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    refine (hK _ _ _ _ body (fun _ => rfl) hb).trans (congrArg Φ ?_)
    show (fun i : Index [n, n] => if CompareDir.eval .eq .i32 (Index.coord i ⟨0, by simp⟩ : ℤ)
        (Index.coord i ⟨1, by simp⟩ : ℤ) = true then FloatLit.val ⟨1, 1⟩ else FloatLit.val ⟨0, 1⟩) =
      fun i => if i.1 = i.2.1 then 1 else 0
    funext i
    rcases i with ⟨a, b, u⟩
    simp [Index.coord, CompareDir.eval, CompareDir.evalIn, FloatLit.val, Fin.val_inj]
  | _, _, .unary _ _, _, _, _, _, _, hK, h => op1_spec hK h
  | _, _, .binary _ _, _, _, _, _, _, hK, h => op1_spec hK h
  | _, _, .broadcast _ _, _, _, _, _, _, hK, h => op1_spec hK h
  | _, _, .contract _ _ _ _, _, _, _, Φ, _, hK, h => by
    rw [op1_spec hK h]
    congr 1
    funext i
    simp only [Op.meaning, FOp.meaning, sumIdx_eq]
    rfl
  | _, _, .transpose _ _ _, _, _, _, _, _, hK, h => op1_spec hK h
  | _, _, .sum s t, .cons x .nil, _, ρ, Φ, _, hK, h => by
    obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
    refine (hK _ _ _ _ body (fun _ => rfl) hb).trans (congrArg Φ ?_)
    funext i
    change (∑ j : Index t, x.get ρ (Index.append t (Index.fst [] ((Index.equivFin (s ++ [])).symm
        (Fin.cast (by simp [Shape.size]) (Index.equivFin s i)))) j) * FloatLit.val ⟨1, 1⟩) =
      sumIdx fun j : Index t => x.get ρ (Index.append t i j)
    rw [Index.equivFin_append_nil_symm s (by simp [Shape.size]), sumIdx_eq]
    have hf : Index.fst (s := s) [] (Index.append [] i ()) = i := Index.fst_append [] i ()
    simp [hf, FloatLit.val]
  | _, _, .reshape _ _ _, _, _, _, _, _, hK, h => op1_spec hK h

theorem emitIndex_spec {Δ : Scope} {r : List TensorType} (n : ℕ) (s : Shape)
    (x : Var Δ (ty ft (n :: s))) (k : Var Δ (.scalar .i32)) (K : Cont Δ (ty ft s) r)
    (ρ : Vals Δ) (Φ : Value s → Vals r) {p : Prog Δ r} (hK : ContSpec K ρ Φ)
    (h : emitIndex ft n s x k K = some p) :
    p.meaning ρ = Φ (fun j => if hn : 0 < n then x.get ρ (clampIndex n hn (k.get ρ ()), j) else 0) := by
  obtain ⟨body, hb, rfl⟩ := Option.map_eq_some_iff.mp h
  refine (hK _ _ _ _ body (fun _ => rfl) hb).trans (congrArg Φ ?_)
  funext j
  show (if hn : 0 < n then x.get ρ (clampIndex n hn (k.get ρ ()),
      ((Index.equivFin (1 :: s)).symm (Fin.cast _ (Index.equivFin s j))).2) else (0 : ℝ)) = _
  rw [Index.equivFin_one_symm_snd]

/-! ## Names -/

section Names

variable {Γ Δ : Scope}

theorem NameMap.Consistent.rename {σ : NameMap ft Γ} {ρN : NEnv} {ρ : Vals Γ} {f : Ren Γ Δ}
    {ρ' : Vals Δ} (h : σ.Consistent ρN ρ) (hf : Ren.Agrees f ρ ρ') :
    (σ.rename f).Consistent ρN ρ' := by
  intro e he
  simp only [NameMap.rename, List.mem_map] at he
  obtain ⟨⟨n, k, v⟩, hmem, rfl⟩ := he
  have := h _ hmem
  cases k with
  | tensor s => exact (hf v).trans this
  | counter => exact (congrFun (hf v) ()).trans this

theorem NameMap.lookup_sound {σ : NameMap ft Γ} {ρN : NEnv} {ρ : Vals Γ}
    (h : σ.Consistent ρN ρ) : ∀ {n : Ident} {k : Kind} {v : Var Γ (k.ty ft)}, σ.lookup n k = some v →
      match k, v with
      | .tensor s, v => v.get ρ = ρN.val s n
      | .counter, v => v.get ρ () = (ρN.ctr n : ℤ) := by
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

theorem NameMap.Consistent.erase_set {σ : NameMap ft Γ} {ρN : NEnv} {ρ : Vals Γ}
    (h : σ.Consistent ρN ρ) (t : Shape) (b : Ident) (X : Value t) :
    (σ.erase b).Consistent (ρN.set t b X) ρ := by
  intro e he
  simp only [NameMap.erase, List.mem_filter, decide_eq_true_eq] at he
  obtain ⟨n, k, v⟩ := e
  have := h _ he.1
  cases k with
  | tensor s =>
    show v.get ρ = (ρN.set t b X).val s n
    simp only [NEnv.set]
    split_ifs with h'
    · exact absurd h'.2 he.2
    · exact this
  | counter => exact this

theorem NameMap.Consistent.erase_setCtr {σ : NameMap ft Γ} {ρN : NEnv} {ρ : Vals Γ}
    (h : σ.Consistent ρN ρ) (b : Ident) (c : ℕ) : (σ.erase b).Consistent (ρN.setCtr b c) ρ := by
  intro e he
  simp only [NameMap.erase, List.mem_filter, decide_eq_true_eq] at he
  obtain ⟨n, k, v⟩ := e
  have := h _ he.1
  cases k with
  | tensor s => exact this
  | counter =>
    show v.get ρ () = ((ρN.setCtr b c).ctr n : ℤ)
    simp only [NEnv.setCtr]
    split_ifs with h'
    · exact absurd h' he.2
    · exact this

theorem NameMap.erase_erase {σ : NameMap ft Γ} (b : Ident) : (σ.erase b).erase b = σ.erase b := by
  simp [NameMap.erase, List.filter_filter]

end Names

theorem foldl_single {t : TensorType} : (n : ℕ) → (f : t.Val → Fin n → t.Val) →
    (F : Vals [t] → Fin n → Vals [t]) → (∀ M k, F (Vals.single M) k = Vals.single (f M k)) →
    (M : t.Val) → Fin.foldl n F (Vals.single M) = Vals.single (Fin.foldl n f M)
  | 0, _, _, _, _ => by simp
  | n + 1, f, F, hF, M => by
    rw [Fin.foldl_succ, Fin.foldl_succ, hF]
    exact foldl_single n _ _ (fun M k => hF M k.succ) _

/-! ## Programs -/

mutual

theorem Expr.compile_spec {r : List TensorType} : {s : Shape} → (e : Expr s) → (Γ : Scope) →
    (σ : NameMap ft Γ) → (K : Cont Γ (ty ft s) r) → (ρN : NEnv) → (ρ : Vals Γ) →
    (Φ : Value s → Vals r) → {p : Prog Γ r} → σ.Consistent ρN ρ → ContSpec K ρ Φ →
    e.compile ft Γ σ K = some p → p.meaning ρ = Φ (e.eval ρN)
  | s, .arg n, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile, Option.bind_eq_some_iff] at hp
    obtain ⟨v, hv, hp⟩ := hp
    rw [hK Γ _ v ρ p (Ren.Agrees.id ρ) hp]
    exact congrArg Φ (NameMap.lookup_sound hσ hv)
  | _, .op o args, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Exprs.compile_spec args Γ σ _ ρN ρ (fun V => Φ (o.meaning V)) hσ ?_ hp
    intro Δ f xs ρ' p' hf hp'
    exact FOp.emit_spec o xs _ ρ' Φ (fun Δ' g v ρ'' p'' hg hp'' =>
      hK Δ' _ v ρ'' p'' (Ren.Agrees.comp hf hg) hp'') hp'
  | _, .index (n := n) (s := s) a i, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Expr.compile_spec a Γ σ _ ρN ρ
      (fun A => Φ (fun j => if hn : 0 < n then A (clampIndex n hn (ρN.ctr i), j) else 0)) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    simp only [Option.bind_eq_some_iff] at hp'
    obtain ⟨k, hk, hp'⟩ := hp'
    rw [emitIndex_spec n s x (f k) _ ρ' Φ (fun Δ' g v ρ'' p'' hg hp'' =>
      hK Δ' _ v ρ'' p'' (Ren.Agrees.comp hf hg) hp'') hp']
    have hkv : (f k).get ρ' () = (ρN.ctr i : ℤ) :=
      (congrFun (hf k) ()).trans (NameMap.lookup_sound hσ hk)
    rw [hkv]
  | _, .share (t := t) b v body, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Expr.compile_spec v Γ σ _ ρN ρ (fun V => Φ (body.eval (ρN.set t b V))) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    refine Expr.compile_spec body Δ _ _ (ρN.set t b (x.get ρ')) ρ' Φ ?_ ?_ hp'
    · intro e he
      rcases List.mem_cons.mp he with rfl | he
      · show x.get ρ' = (ρN.set t b (x.get ρ')).val t b
        simp [NEnv.set]
      · exact (hσ.rename hf).erase_set t b _ e he
    · intro Δ' g y ρ'' p'' hg hp''
      exact hK Δ' _ y ρ'' p'' (Ren.Agrees.comp hf hg) hp''
  | s, .loop n x init step, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    split_ifs at hp
    refine Expr.compile_spec init Γ σ _ ρN ρ
      (fun V => Φ (foldLoop n (fun M k => step.eval ((ρN.setCtr x k).set s x M)) V)) hσ ?_ hp
    intro Δ f v ρ' p' hf hp'
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hp'
    obtain ⟨stepP, hstep, bodyP, hbody, rfl⟩ := hp'
    have hσ' := hσ.rename hf
    have hS : ∀ (M : Value s) (k : Fin n),
        stepP.meaning (Vals.cons (counter k) (Vals.append (Vals.single (t := ty ft s) M) ρ')) =
        Vals.single (t := ty ft s) (step.eval ((ρN.setCtr x k).set s x M)) := by
      intro M k
      refine Expr.compile_spec step _ _ _ ((ρN.setCtr x k).set s x M) _
        (fun V => Vals.single (t := ty ft s) V) ?_ ?_ hstep
      · intro e he
        rcases List.mem_cons.mp he with rfl | he
        · show ((k : ℕ) : ℤ) = (((ρN.setCtr x k).set s x M).ctr x : ℤ)
          simp [NEnv.set, NEnv.setCtr]
        rcases List.mem_cons.mp he with rfl | he
        · show M = ((ρN.setCtr x k).set s x M).val s x
          simp [NEnv.set]
        · have h1 := (hσ'.erase_setCtr x k).erase_set s x M
          have h2 := NameMap.Consistent.rename (Δ := .scalar .i32 :: ([ty ft s] ++ Δ)) h1
            (f := fun w => Var.there (Var.there w))
            (ρ' := Vals.cons (counter k) (Vals.append (Vals.single (t := ty ft s) M) ρ'))
            (fun _ => rfl)
          rw [NameMap.erase_erase] at h2
          exact h2 e he
      · intro Δ' g y ρ'' p'' _ hp''
        simp only [Option.some.injEq] at hp''
        subst hp''
        rfl
    show bodyP.meaning (Vals.append (Fin.foldl n (fun S k =>
      stepP.meaning (Vals.cons (counter k) (Vals.append S ρ'))) (Vals.single (v.get ρ'))) ρ') = _
    rw [foldl_single n _ _ (fun M k => hS M k) (v.get ρ')]
    show _ = Φ (foldLoop n _ (v.get ρ'))
    rw [foldLoop_eq]
    exact hK _ _ _ _ bodyP (fun w => hf w) hbody

theorem Exprs.compile_spec {r : List TensorType} : {ss : List Shape} → (es : Exprs ss) →
    (Γ : Scope) → (σ : NameMap ft Γ) →
    (K : (Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)) →
    (ρN : NEnv) → (ρ : Vals Γ) → (Φ : Values ss → Vals r) → {p : Prog Γ r} →
    σ.Consistent ρN ρ →
    (∀ Δ (f : Ren Γ Δ) (xs : Args Δ (ss.map (ty ft))) (ρ' : Vals Δ) p', Ren.Agrees f ρ ρ' →
      K Δ f xs = some p' → p'.meaning ρ' = Φ (ofVals ft (xs.get ρ'))) →
    Exprs.compile ft es Γ σ K = some p → p.meaning ρ = Φ (Exprs.eval ρN es)
  | _, .nil, Γ, _, K, _, ρ, Φ, p, _, hK, hp => by
    simp only [Exprs.compile] at hp
    exact hK Γ _ .nil ρ p (Ren.Agrees.id ρ) hp
  | _, .cons e es, Γ, σ, K, ρN, ρ, Φ, p, hσ, hK, hp => by
    simp only [Exprs.compile] at hp
    refine Expr.compile_spec e Γ σ _ ρN ρ (fun V => Φ (V, Exprs.eval ρN es)) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    refine Exprs.compile_spec es Δ _ _ ρN ρ' (fun Vs => Φ (x.get ρ', Vs)) (hσ.rename hf) ?_ hp'
    intro Δ' g xs ρ'' p'' hg hp''
    rw [hK Δ' _ _ ρ'' p'' (Ren.Agrees.comp hf hg) hp'']
    show Φ ((g x).get ρ'', ofVals ft (xs.get ρ'')) = _
    rw [hg x]

end


/-! ## Compiling never fails on bound names -/

/-- A name, and whether it stands for a tensor or a loop counter. -/
abbrev Binding := Ident × Kind

mutual

/-- **`e` compiles**, given the names `N` in scope: every name it reads is bound, with its kind,
and every loop has fewer than `2³¹` steps, so that its `i32` counter does not overflow. -/
def Expr.Bound : {s : Shape} → List Binding → Expr s → Bool
  | s, N, .arg n => decide ((n, Kind.tensor s) ∈ N)
  | _, N, .op _ args => Exprs.Bound N args
  | _, N, .index a i => a.Bound N && decide ((i, Kind.counter) ∈ N)
  | _, N, .share (t := t) b v body =>
    v.Bound N && body.Bound ((b, .tensor t) :: N.filter (·.1 ≠ b))
  | s, N, .loop n x init step =>
    decide (n < 2 ^ 31) && init.Bound N && step.Bound ((x, .counter) :: (x, .tensor s) :: N.filter (·.1 ≠ x))

/-- Every name the expressions `es` read is bound. -/
def Exprs.Bound : {ss : List Shape} → List Binding → Exprs ss → Bool
  | _, _, .nil => true
  | _, N, .cons e es => e.Bound N && Exprs.Bound N es

end

/-- The names `σ` binds, with their kinds. -/
def NameMap.keys {Γ : Scope} (σ : NameMap ft Γ) : List Binding := σ.map fun e => (e.1, e.2.1)

/-- `σ` binds every name in `N`. -/
def NameMap.Covers {Γ : Scope} (σ : NameMap ft Γ) (N : List Binding) : Prop :=
  ∀ b ∈ N, (σ.lookup b.1 b.2).isSome

theorem NameMap.lookup_isSome_of_mem {Γ : Scope} (σ : NameMap ft Γ) (n : Ident) (k : Kind)
    (h : (n, k) ∈ σ.keys) : (σ.lookup n k).isSome := by
  induction σ with
  | nil => simp [NameMap.keys] at h
  | cons e σ ih =>
    obtain ⟨n', k', v'⟩ := e
    simp only [NameMap.keys, List.map_cons, List.mem_cons, Prod.mk.injEq] at h
    simp only [NameMap.lookup]
    split_ifs with hk
    · rfl
    · rcases h with ⟨rfl, rfl⟩ | h
      · exact absurd ⟨rfl, rfl⟩ hk
      · exact ih h

theorem NameMap.mem_keys_of_lookup_isSome {Γ : Scope} (σ : NameMap ft Γ) (n : Ident) (k : Kind)
    (h : (σ.lookup n k).isSome) : (n, k) ∈ σ.keys := by
  induction σ with
  | nil => simp [NameMap.lookup] at h
  | cons e σ ih =>
    obtain ⟨n', k', v'⟩ := e
    simp only [NameMap.lookup] at h
    simp only [NameMap.keys, List.map_cons, List.mem_cons, Prod.mk.injEq]
    split_ifs at h with hk
    · exact .inl ⟨hk.1.symm, hk.2.symm⟩
    · exact .inr (ih h)

theorem NameMap.covers_iff {Γ : Scope} (σ : NameMap ft Γ) (N : List Binding) :
    σ.Covers N ↔ ∀ b ∈ N, b ∈ σ.keys :=
  ⟨fun h b hb => σ.mem_keys_of_lookup_isSome _ _ (h b hb),
   fun h b hb => σ.lookup_isSome_of_mem _ _ (h b hb)⟩

theorem NameMap.keys_rename {Γ Δ : Scope} (σ : NameMap ft Γ) (f : Ren Γ Δ) :
    (σ.rename f).keys = σ.keys := by
  simp [NameMap.keys, NameMap.rename, Function.comp_def]

theorem NameMap.keys_erase {Γ : Scope} (σ : NameMap ft Γ) (b : Ident) :
    (σ.erase b).keys = σ.keys.filter (·.1 ≠ b) := by
  simp [NameMap.keys, NameMap.erase, List.filter_map, Function.comp_def]

theorem NameMap.keys_cons {Γ : Scope} (e : Ident × (k : Kind) × Var Γ (k.ty ft))
    (σ : NameMap ft Γ) : NameMap.keys (e :: σ) = (e.1, e.2.1) :: σ.keys := rfl

theorem NameMap.Covers.extend {Γ Δ : Scope} {σ : NameMap ft Γ} {N : List Binding} (h : σ.Covers N)
    (σ' : NameMap ft Δ) (b : Ident) (new : List Binding)
    (hkeys : σ'.keys = new ++ σ.keys.filter (·.1 ≠ b)) :
    σ'.Covers (new ++ N.filter (·.1 ≠ b)) := by
  rw [covers_iff] at h ⊢
  intro e he
  rw [hkeys]
  simp only [List.mem_append, List.mem_filter] at he ⊢
  rcases he with he | he
  · exact .inl he
  · exact .inr ⟨h e he.1, he.2⟩

/-- A continuation that never fails. -/
def Cont.Total {Δ : Scope} {t : TensorType} {r : List TensorType} (K : Cont Δ t r) : Prop :=
  ∀ Δ' f v, (K Δ' f v).isSome

theorem op1_isSome {Δ : Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
    (o : Op ins t) (xs : Args Δ ins) {K : Cont Δ t r} (hK : K.Total) : (op1 o xs K).isSome := by
  simp only [op1, Option.isSome_map]
  exact hK _ _ _

theorem FOp.emit_isSome {Δ : Scope} {r : List TensorType} : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (xs : Args Δ (ins.map (ty ft))) → {K : Cont Δ (ty ft s) r} → K.Total →
    (o.emit ft xs K).isSome
  | _, _, .const _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .eye _, _, _, hK => by simp only [FOp.emit, Option.isSome_map]; exact hK _ _ _
  | _, _, .unary _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .binary _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .broadcast _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .contract _ _ _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .transpose _ _ _, _, _, hK => op1_isSome _ _ hK
  | _, _, .sum _ _, .cons _ .nil, _, hK => by simp only [FOp.emit, Option.isSome_map]; exact hK _ _ _
  | _, _, .reshape _ _ _, _, _, hK => op1_isSome _ _ hK

theorem emitIndex_isSome {Δ : Scope} {r : List TensorType} (n : ℕ) (s : Shape)
    (x : Var Δ (ty ft (n :: s))) (k : Var Δ (.scalar .i32)) {K : Cont Δ (ty ft s) r}
    (hK : K.Total) : (emitIndex ft n s x k K).isSome := by
  simp only [emitIndex, Option.isSome_map]
  exact hK _ _ _

theorem Option.isSome_bind_of {α β : Type} {o : Option α} {g : α → Option β} (ho : o.isSome)
    (hg : ∀ a, (g a).isSome) : (o.bind g).isSome := by
  cases o with
  | none => simp at ho
  | some a => exact hg a

mutual

/-- **Bound expressions compile**: if every name `e` reads is bound in `σ`, and the rest of the
program compiles, so does `e`. -/
theorem Expr.compile_isSome {r : List TensorType} : {s : Shape} → (e : Expr s) → (Γ : Scope) →
    (σ : NameMap ft Γ) → (N : List Binding) → σ.Covers N → e.Bound N →
    {K : Cont Γ (ty ft s) r} → K.Total → (e.compile ft Γ σ K).isSome
  | s, .arg n, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Expr.Bound, decide_eq_true_eq] at hb
    exact Option.isSome_bind_of (hσ _ hb) fun _ => hK _ _ _
  | _, .op o args, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Expr.Bound] at hb
    exact Exprs.compile_isSome args Γ σ N hσ hb fun _ _ xs => o.emit_isSome xs fun _ _ _ => hK _ _ _
  | _, .index a i, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Expr.Bound, Bool.and_eq_true, decide_eq_true_eq] at hb
    exact Expr.compile_isSome a Γ σ N hσ hb.1 fun Δ f x =>
      Option.isSome_bind_of (hσ _ hb.2) fun _ => emitIndex_isSome _ _ _ _ fun _ _ _ => hK _ _ _
  | _, .share (t := t) b v body, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Expr.Bound, Bool.and_eq_true] at hb
    exact Expr.compile_isSome v Γ σ N hσ hb.1 fun Δ f x =>
      Expr.compile_isSome body Δ _ _
        (hσ.extend _ b [(b, .tensor t)] (by
          rw [NameMap.keys_cons, NameMap.keys_erase, NameMap.keys_rename]; rfl)) hb.2
        fun _ _ _ => hK _ _ _
  | s, .loop n x init step, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Expr.Bound, Bool.and_eq_true, decide_eq_true_eq] at hb
    obtain ⟨⟨hn, hinit⟩, hstepb⟩ := hb
    simp only [Expr.compile, ite_eq_left hn]
    refine Expr.compile_isSome init Γ σ N hσ hinit fun Δ f v => ?_
    have hstep := Expr.compile_isSome step _
      ((x, ⟨.counter, .here⟩) :: (x, ⟨.tensor s, .there .here⟩) ::
        ((σ.rename f).erase x).rename (fun w => .there (.there w)))
      ((x, .counter) :: (x, .tensor s) :: N.filter (·.1 ≠ x))
      (hσ.extend _ x [(x, .counter), (x, .tensor s)] (by
        rw [NameMap.keys_cons, NameMap.keys_cons, NameMap.keys_rename, NameMap.keys_erase,
          NameMap.keys_rename]; rfl))
      hstepb (K := fun _ _ y => some (.ret (.cons y .nil))) fun _ _ _ => rfl
    exact Option.isSome_bind_of hstep fun _ => Option.isSome_bind_of (hK _ _ _) fun _ => rfl

/-- Bound expressions compile, several at once. -/
theorem Exprs.compile_isSome {r : List TensorType} : {ss : List Shape} → (es : Exprs ss) →
    (Γ : Scope) → (σ : NameMap ft Γ) → (N : List Binding) → σ.Covers N → Exprs.Bound N es →
    {K : (Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)} →
    (∀ Δ f xs, (K Δ f xs).isSome) → (Exprs.compile ft es Γ σ K).isSome
  | _, .nil, _, _, _, _, _, _, hK => hK _ _ _
  | _, .cons e es, Γ, σ, N, hσ, hb, K, hK => by
    simp only [Exprs.Bound, Bool.and_eq_true] at hb
    exact Expr.compile_isSome e Γ σ N hσ hb.1 fun Δ f x =>
      Exprs.compile_isSome es Δ (σ.rename f) N
        ((NameMap.covers_iff _ _).2 fun b hb' => by
          rw [NameMap.keys_rename]; exact (NameMap.covers_iff _ _).1 hσ b hb') hb.2
        fun _ _ _ => hK _ _ _

end

end Axle
