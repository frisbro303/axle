import Axle.Program.Compile

/-! # The compiler is correct

`Expr.compile_spec`: if an expression compiles, the StableHLO program means what the expression
does. The proof goes operation by operation (`FOp.emit_spec`, `emitIndex_spec`), with each of the
expression's variables at a StableHLO variable holding its value (`VarMap.Agrees`). -/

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
  | _, _, .contract _ _ _ _ _ _, _, _, _, Φ, _, hK, h => by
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

/-! ## Variables -/

theorem VarMap.Agrees.rename {Γc : Ctx} {Γ Δ : Scope} {σ : VarMap ft Γc Γ} {ρE : Env Γc} {ρ : Vals Γ}
    {f : Ren Γ Δ} {ρ' : Vals Δ} (h : σ.Agrees ρE ρ) (hf : Ren.Agrees f ρ ρ') :
    VarMap.Agrees (fun y => f (σ y)) ρE ρ' := fun x => (hf (σ x)).trans (h x)

theorem VarMap.Agrees.cons {Γc : Ctx} {Δ : Scope} {k : Kind} {σ : VarMap ft Γc Δ} {ρE : Env Γc}
    {ρ : Vals Δ} (h : σ.Agrees ρE ρ) {x : Var Δ (k.ty ft)} {v : k.Val}
    (hx : x.get ρ = k.toVal ft v) : VarMap.Agrees (VarMap.cons x σ) ((v, ρE) : Env (k :: Γc)) ρ := by
  intro _ y
  cases y with
  | here => exact hx
  | there y => exact h y

theorem foldl_single {t : TensorType} : (n : ℕ) → (f : t.Val → Fin n → t.Val) →
    (F : Vals [t] → Fin n → Vals [t]) → (∀ M k, F (Vals.single M) k = Vals.single (f M k)) →
    (M : t.Val) → Fin.foldl n F (Vals.single M) = Vals.single (Fin.foldl n f M)
  | 0, _, _, _, _ => by simp
  | n + 1, f, F, hF, M => by
    rw [Fin.foldl_succ, Fin.foldl_succ, hF]
    exact foldl_single n _ _ (fun M k => hF M k.succ) _

/-! ## Programs -/

mutual

theorem Expr.compile_spec {r : List TensorType} : {Γc : Ctx} → {s : Shape} → (e : Expr Γc s) →
    (Γ : Scope) → (σ : VarMap ft Γc Γ) → (K : Cont Γ (ty ft s) r) → (ρE : Env Γc) → (ρ : Vals Γ) →
    (Φ : Value s → Vals r) → {p : Prog Γ r} → σ.Agrees ρE ρ → ContSpec K ρ Φ →
    e.compile ft Γ σ K = some p → p.meaning ρ = Φ (e.eval ρE)
  | _, _, .var x, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    rw [hK Γ _ (σ x) ρ p (Ren.Agrees.id ρ) hp]
    exact congrArg Φ (hσ x)
  | _, _, .op o args, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Exprs.compile_spec args Γ σ _ ρE ρ (fun V => Φ (o.meaning V)) hσ ?_ hp
    intro Δ f xs ρ' p' hf hp'
    exact FOp.emit_spec o xs _ ρ' Φ (fun Δ' g v ρ'' p'' hg hp'' =>
      hK Δ' _ v ρ'' p'' (Ren.Agrees.comp hf hg) hp'') hp'
  | _, _, .index (n := n) (s := s) a i, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Expr.compile_spec a Γ σ _ ρE ρ
      (fun A => Φ (fun j => if hn : 0 < n then A (clampIndex n hn (i.get ρE), j) else 0)) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    rw [emitIndex_spec n s x (f (σ i)) _ ρ' Φ (fun Δ' g v ρ'' p'' hg hp'' =>
      hK Δ' _ v ρ'' p'' (Ren.Agrees.comp hf hg) hp'') hp']
    have hkv : (f (σ i)).get ρ' () = (i.get ρE : ℤ) := congrFun (VarMap.Agrees.rename hσ hf i) ()
    rw [hkv]
  | _, _, .share v body, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    refine Expr.compile_spec v Γ σ _ ρE ρ (fun V => Φ (body.eval (V, ρE))) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    refine Expr.compile_spec body Δ _ _ (x.get ρ', ρE) ρ' Φ
      (VarMap.Agrees.cons (VarMap.Agrees.rename hσ hf) rfl) ?_ hp'
    intro Δ' g y ρ'' p'' hg hp''
    exact hK Δ' _ y ρ'' p'' (Ren.Agrees.comp hf hg) hp''
  | _, s, .loop n init step, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    simp only [Expr.compile] at hp
    split_ifs at hp
    refine Expr.compile_spec init Γ σ _ ρE ρ
      (fun V => Φ (foldLoop n (fun M k => step.eval (((k : ℕ), M, ρE) : Env (.counter :: .tensor s :: _)))
        V)) hσ ?_ hp
    intro Δ f v ρ' p' hf hp'
    simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at hp'
    obtain ⟨stepP, hstep, bodyP, hbody, rfl⟩ := hp'
    have hσ' : VarMap.Agrees (fun y => f (σ y)) ρE ρ' := VarMap.Agrees.rename hσ hf
    have hS : ∀ (M : Value s) (k : Fin n),
        stepP.meaning (Vals.cons (counter k) (Vals.append (Vals.single (t := ty ft s) M) ρ')) =
        Vals.single (t := ty ft s)
          (step.eval (((k : ℕ), M, ρE) : Env (.counter :: .tensor s :: _))) := by
      intro M k
      refine Expr.compile_spec step _ _ _ (((k : ℕ), M, ρE) : Env (.counter :: .tensor s :: _)) _
        (fun V => Vals.single (t := ty ft s) V) ?_ ?_ hstep
      · refine VarMap.Agrees.cons (VarMap.Agrees.cons ?_ rfl) rfl
        exact VarMap.Agrees.rename (Δ := .scalar .i32 :: ([ty ft s] ++ Δ)) hσ'
          (f := fun w => Var.there (Var.there w))
          (ρ' := Vals.cons (counter k) (Vals.append (Vals.single (t := ty ft s) M) ρ'))
          (fun _ => rfl)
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

theorem Exprs.compile_spec {r : List TensorType} : {Γc : Ctx} → {ss : List Shape} →
    (es : Exprs Γc ss) → (Γ : Scope) → (σ : VarMap ft Γc Γ) →
    (K : (Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)) →
    (ρE : Env Γc) → (ρ : Vals Γ) → (Φ : Values ss → Vals r) → {p : Prog Γ r} →
    σ.Agrees ρE ρ →
    (∀ Δ (f : Ren Γ Δ) (xs : Args Δ (ss.map (ty ft))) (ρ' : Vals Δ) p', Ren.Agrees f ρ ρ' →
      K Δ f xs = some p' → p'.meaning ρ' = Φ (ofVals ft (xs.get ρ'))) →
    Exprs.compile ft es Γ σ K = some p → p.meaning ρ = Φ (Exprs.eval ρE es)
  | _, _, .nil, Γ, _, K, _, ρ, Φ, p, _, hK, hp => by
    simp only [Exprs.compile] at hp
    exact hK Γ _ .nil ρ p (Ren.Agrees.id ρ) hp
  | _, _, .cons e es, Γ, σ, K, ρE, ρ, Φ, p, hσ, hK, hp => by
    simp only [Exprs.compile] at hp
    refine Expr.compile_spec e Γ σ _ ρE ρ (fun V => Φ (V, Exprs.eval ρE es)) hσ ?_ hp
    intro Δ f x ρ' p' hf hp'
    refine Exprs.compile_spec es Δ _ _ ρE ρ' (fun Vs => Φ (x.get ρ', Vs)) (VarMap.Agrees.rename hσ hf)
      ?_ hp'
    intro Δ' g xs ρ'' p'' hg hp''
    rw [hK Δ' _ _ ρ'' p'' (Ren.Agrees.comp hf hg) hp'']
    show Φ ((g x).get ρ'', ofVals ft (xs.get ρ'')) = _
    rw [hg x]

end

theorem toVals_ofVals (ft : FloatType) : {ss : List Shape} → (v : Vals (ss.map (ty ft))) →
    toVals ft (ofVals ft v) = v
  | [], () => rfl
  | _ :: ss, (_, v) => by
    show (_, toVals ft (ofVals ft v)) = _
    rw [toVals_ofVals ft v]
    rfl

theorem ofVals_toVals (ft : FloatType) : {ss : List Shape} → (v : Values ss) →
    ofVals ft (toVals ft v) = v
  | [], () => rfl
  | _ :: ss, (_, v) => by
    show (_, ofVals ft (toVals ft v)) = _
    rw [ofVals_toVals ft v]
    rfl

/-- **A compiled body means what the body does.** -/
theorem Body.compile_spec : {Γc : Ctx} → {outs : List Shape} → (b : Body Γc outs) → (Γ : Scope) →
    (σ : VarMap ft Γc Γ) → (ρE : Env Γc) → (ρ : Vals Γ) → {p : Prog Γ (outs.map (ty ft))} →
    σ.Agrees ρE ρ → b.compile ft Γ σ = some p → p.meaning ρ = toVals ft (b.eval ρE)
  | _, _, .ret es, Γ, σ, ρE, ρ, p, hσ, hp => by
    refine Exprs.compile_spec es Γ σ _ ρE ρ (toVals ft) hσ (fun _ _ xs ρ' p' _ hp' => ?_) hp
    simp only [Option.some.injEq] at hp'
    subst hp'
    exact (toVals_ofVals ft _).symm
  | _, _, .share v b, Γ, σ, ρE, ρ, p, hσ, hp => by
    refine Expr.compile_spec v Γ σ _ ρE ρ (fun V => toVals ft (b.eval (V, ρE))) hσ
      (fun Δ f x ρ' p' hf hp' => ?_) hp
    exact Body.compile_spec b Δ _ (x.get ρ', ρE) ρ'
      (VarMap.Agrees.cons (VarMap.Agrees.rename hσ hf) rfl) hp'

/-! ## Compiling fails only on long loops -/

mutual

/-- **`e` compiles**: every loop has fewer than `2³¹` steps, so that its `i32` counter does not
overflow. -/
def Expr.Bound : {Γ : Ctx} → {s : Shape} → Expr Γ s → Bool
  | _, _, .var _ => true
  | _, _, .op _ args => Exprs.Bound args
  | _, _, .index a _ => a.Bound
  | _, _, .share v body => v.Bound && body.Bound
  | _, _, .loop n init step => decide (n < 2 ^ 31) && init.Bound && step.Bound

/-- Every loop of the expressions `es` has fewer than `2³¹` steps. -/
def Exprs.Bound : {Γ : Ctx} → {ss : List Shape} → Exprs Γ ss → Bool
  | _, _, .nil => true
  | _, _, .cons e es => e.Bound && Exprs.Bound es

end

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
  | _, _, .contract _ _ _ _ _ _, _, _, hK => op1_isSome _ _ hK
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

/-- **Bound expressions compile**: if every loop of `e` is short enough, and the rest of the
program compiles, so does `e`. -/
theorem Expr.compile_isSome {r : List TensorType} : {Γc : Ctx} → {s : Shape} → (e : Expr Γc s) →
    (Γ : Scope) → (σ : VarMap ft Γc Γ) → e.Bound → {K : Cont Γ (ty ft s) r} → K.Total →
    (e.compile ft Γ σ K).isSome
  | _, _, .var _, _, _, _, _, hK => hK _ _ _
  | _, _, .op o args, Γ, σ, hb, K, hK => by
    simp only [Expr.Bound] at hb
    exact Exprs.compile_isSome args Γ σ hb fun _ _ xs => o.emit_isSome xs fun _ _ _ => hK _ _ _
  | _, _, .index a _, Γ, σ, hb, K, hK => by
    simp only [Expr.Bound] at hb
    exact Expr.compile_isSome a Γ σ hb fun _ _ _ =>
      emitIndex_isSome _ _ _ _ fun _ _ _ => hK _ _ _
  | _, _, .share v body, Γ, σ, hb, K, hK => by
    simp only [Expr.Bound, Bool.and_eq_true] at hb
    exact Expr.compile_isSome v Γ σ hb.1 fun Δ f x =>
      Expr.compile_isSome body Δ _ hb.2 fun _ _ _ => hK _ _ _
  | _, s, .loop n init step, Γ, σ, hb, K, hK => by
    simp only [Expr.Bound, Bool.and_eq_true, decide_eq_true_eq] at hb
    obtain ⟨⟨hn, hinit⟩, hstepb⟩ := hb
    simp only [Expr.compile, ite_eq_left hn]
    refine Expr.compile_isSome init Γ σ hinit fun Δ f v => ?_
    have hstep := Expr.compile_isSome step _
      (VarMap.cons .here (VarMap.cons (.there .here) fun y => .there (.there (f (σ y)))))
      hstepb (K := fun _ _ y => some (.ret (.cons y .nil))) fun _ _ _ => rfl
    exact Option.isSome_bind_of hstep fun _ => Option.isSome_bind_of (hK _ _ _) fun _ => rfl

/-- Bound expressions compile, several at once. -/
theorem Exprs.compile_isSome {r : List TensorType} : {Γc : Ctx} → {ss : List Shape} →
    (es : Exprs Γc ss) → (Γ : Scope) → (σ : VarMap ft Γc Γ) → Exprs.Bound es →
    {K : (Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)} →
    (∀ Δ f xs, (K Δ f xs).isSome) → (Exprs.compile ft es Γ σ K).isSome
  | _, _, .nil, _, _, _, _, hK => hK _ _ _
  | _, _, .cons e es, Γ, σ, hb, K, hK => by
    simp only [Exprs.Bound, Bool.and_eq_true] at hb
    exact Expr.compile_isSome e Γ σ hb.1 fun Δ f x =>
      Exprs.compile_isSome es Δ _ hb.2 fun _ _ _ => hK _ _ _

end

/-- Every loop of the body has fewer than `2³¹` steps. -/
def Body.Bound : {Γ : Ctx} → {outs : List Shape} → Body Γ outs → Bool
  | _, _, .ret es => Exprs.Bound es
  | _, _, .share v b => v.Bound && b.Bound

/-- **Bound bodies compile.** -/
theorem Body.compile_isSome : {Γc : Ctx} → {outs : List Shape} → (b : Body Γc outs) → (Γ : Scope) →
    (σ : VarMap ft Γc Γ) → b.Bound → (b.compile ft Γ σ).isSome
  | _, _, .ret es, Γ, σ, hb => Exprs.compile_isSome es Γ σ hb fun _ _ _ => rfl
  | _, _, .share v b, Γ, σ, hb => by
    simp only [Body.Bound, Bool.and_eq_true] at hb
    exact Expr.compile_isSome v Γ σ hb.1 fun Δ f x => Body.compile_isSome b Δ _ hb.2

end Axle
