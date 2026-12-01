import Axle.Program.Reads

/-! # Batching programs

`Expr.vmap n B e` batches the program `e` over a new leading dimension of size `n`: the variables
`B` hold a batch of values, one per position `b`, and the others one value for all. Each operation
becomes the same operation with the batch dimension in front, a shared value a batch of values, and
a loop a loop over a batch of states with one counter.

`Expr.vmap_eval`: entry `b` of the batched program is the program in the environment sliced at `b`
(`NEnv.slice`). It holds when no variable the program binds is also read with the batch dimension in
front of its shape (`VmapOK`), as for the programs the reifier builds. -/

namespace Axle

open StableHLO

/-- A tensor of shape `s` at every position of a batch. -/
def bcBatch (n : ℕ) {s : Shape} (a : Expr s) : Expr (n :: s) :=
  .op (.broadcast [n] s) (.cons a .nil)

/-- **An operation batched**, applied to batched arguments. -/
def FOp.vmapE (n : ℕ) : {ins : List Shape} → {s : Shape} → FOp ins s →
    Exprs (ins.map (n :: ·)) → Expr (n :: s)
  | _, _, .const s c, .nil => .op (.const (n :: s) c) .nil
  | _, _, .eye m, .nil => bcBatch n (.op (.eye m) .nil)
  | _, _, .unary f s, xs => .op (.unary f (n :: s)) xs
  | _, _, .binary f s, xs => .op (.binary f (n :: s)) xs
  | _, _, .broadcast p t, .cons x .nil =>
    .op (.contract [n] p [] t) (.cons (.op (.const (n :: (p ++ [])) 1) .nil) (.cons x .nil))
  | _, _, .contract q m k l, xs => .op (.contract (n :: q) m k l) xs
  | _, _, .transpose q s t, xs => .op (.transpose (n :: q) s t) xs
  | _, _, .sum s t, xs => .op (.sum (n :: s) t) xs
  | _, _, .reshape s t h, xs => .op (.reshape (n :: s) (n :: t) (by simp [Shape.size, h])) xs

mutual

/-- **A program batched** over a leading dimension of size `n`, with the variables `B` batched. -/
def Expr.vmap (n : ℕ) (B : List (Shape × Ident)) : {s : Shape} → Expr s → Expr (n :: s)
  | s, .arg x => if (s, x) ∈ B then .arg x else bcBatch n (.arg x)
  | _, .op o args => o.vmapE n (Exprs.vmap n B args)
  | _, .index (n := m) (s := s) a i =>
    .op (.transpose [] s [n])
      (.cons (.index (.op (.transpose [] [n] (m :: s)) (.cons (a.vmap n B) .nil)) i) .nil)
  | _, .share (t := t) b v body => .share b (v.vmap n B) (body.vmap n ((t, b) :: B))
  | s, .loop m x init step => .loop m x (init.vmap n B) (step.vmap n ((s, x) :: B))

/-- Several programs batched. -/
def Exprs.vmap (n : ℕ) (B : List (Shape × Ident)) : {ss : List Shape} → Exprs ss →
    Exprs (ss.map (n :: ·))
  | _, .nil => .nil
  | _, .cons e es => .cons (e.vmap n B) (Exprs.vmap n B es)

end

mutual

/-- No variable `e` binds is read, in its scope, with the batch dimension `n` in front of its shape,
so that binding its batch hides no other variable. -/
def VmapOK (n : ℕ) : {s : Shape} → Expr s → Bool
  | _, .arg _ => true
  | _, .op _ args => VmapOKs n args
  | _, .index a _ => VmapOK n a
  | _, .share (t := t) c v body => VmapOK n v && VmapOK n body && !body.reads (n :: t) c
  | s, .loop _ x init step => VmapOK n init && VmapOK n step && !step.reads (n :: s) x

/-- `VmapOK` for several programs. -/
def VmapOKs (n : ℕ) : {ss : List Shape} → Exprs ss → Bool
  | _, .nil => true
  | _, .cons e es => VmapOK n e && VmapOKs n es

end

/-- The environment of position `b` of a batch: the batched variables `B` sliced at `b`. -/
noncomputable def NEnv.slice (ρ : NEnv) (n : ℕ) (B : List (Shape × Ident)) (b : Fin n) : NEnv where
  val s x := if (s, x) ∈ B then fun i => ρ.val (n :: s) x (b, i) else ρ.val s x
  ctr := ρ.ctr

/-- Batched values sliced at `b`. -/
def Values.slice (n : ℕ) (b : Fin n) : {ss : List Shape} → Values (ss.map (n :: ·)) → Values ss
  | [], _ => ()
  | _ :: _, vs => (fun i => vs.1 (b, i), Values.slice n b vs.2)

/-! ## Batched operations compute the operation on each slice -/

theorem Index.equivFin_cons_val (n : ℕ) (s : Shape) (b : Fin n) (i : Index s) :
    (Index.equivFin (n :: s) (b, i)).val = b.val * s.size + (Index.equivFin s i).val := by
  show ((((Equiv.refl (Fin n)).prodCongr (Index.equivFin s)).trans
      (finProdFinEquiv.trans (finCongr (List.prod_cons).symm))) (b, i)).val = _
  simp only [Equiv.trans_apply, Equiv.prodCongr_apply, Equiv.refl_apply, Prod.map, finCongr_apply,
    Fin.val_cast, finProdFinEquiv_apply_val]
  ring

theorem Index.reshape_cons (n : ℕ) (s t : Shape) (h : s.size = t.size)
    (h' : Shape.size (n :: s) = Shape.size (n :: t)) (b : Fin n) (i : Index t) :
    (Index.equivFin (n :: s)).symm (Fin.cast h'.symm (Index.equivFin (n :: t) (b, i))) =
      (b, (Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i))) := by
  apply (Index.equivFin (n :: s)).injective
  rw [Equiv.apply_symm_apply]
  apply Fin.ext
  rw [Fin.val_cast, Index.equivFin_cons_val, Index.equivFin_cons_val, Equiv.apply_symm_apply,
    Fin.val_cast, h]

/-- **A batched operation, at position `b` of the batch, is the operation on the slices at `b`.** -/
theorem FOp.vmapE_eval (n : ℕ) (b : Fin n) (ρ : NEnv) : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (xs : Exprs (ins.map (n :: ·))) → (i : Index s) →
    (o.vmapE n xs).eval ρ (b, i) = o.meaning (Values.slice n b (Exprs.eval ρ xs)) i
  | _, _, .const .., .nil, _ => rfl
  | _, _, .eye _, .nil, _ => rfl
  | _, _, .unary .., .cons _ .nil, _ => rfl
  | _, _, .binary .., .cons _ (.cons _ .nil), _ => rfl
  | _, _, .broadcast p t, .cons x .nil, i => by
    show sumIdx (fun j : Index [] => _ * _) = _
    rw [sumIdx_eq]
    show (∑ j : Unit, _) = _
    simp only [Finset.univ_unique, Finset.sum_singleton]
    show ((1 : ℚ) : ℝ) * _ = _
    rw [Rat.cast_one, one_mul]
    rfl
  | _, _, .contract .., .cons _ (.cons _ .nil), _ => rfl
  | _, _, .transpose .., .cons _ .nil, _ => rfl
  | _, _, .sum .., .cons _ .nil, _ => rfl
  | _, _, .reshape s t h, .cons x .nil, i => by
    show x.eval ρ ((Index.equivFin (n :: s)).symm (Fin.cast (by simp [Shape.size, h])
        (Index.equivFin (n :: t) (b, i)))) =
      x.eval ρ (b, (Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i)))
    congr 1
    exact Index.reshape_cons n s t h (by simp [Shape.size, h]) b i

/-! ## Batched programs compute the program on each slice -/

theorem NEnv.slice_setCtr (ρ : NEnv) (n : ℕ) (B : List (Shape × Ident)) (b : Fin n) (x : Ident)
    (k : ℕ) : (ρ.setCtr x k).slice n B b = (ρ.slice n B b).setCtr x k := rfl

/-- Slicing an environment in which a batched variable `c` was just set is the sliced environment with
`c` set to its slice, except for the variable `c` of the batched shape, which nothing reads. -/
theorem NEnv.slice_set (ρ : NEnv) (n : ℕ) (B : List (Shape × Ident)) (b : Fin n) (t : Shape)
    (c : Ident) (V : Value (n :: t)) :
    (ρ.set (n :: t) c V).slice n ((t, c) :: B) b =
      ((ρ.slice n B b).set t c (fun i => V (b, i))).set (n :: t) c
        (((ρ.set (n :: t) c V).slice n ((t, c) :: B) b).val (n :: t) c) := by
  refine NEnv.ext' (fun s x => ?_) rfl
  by_cases h1 : s = n :: t ∧ x = c
  · obtain ⟨rfl, rfl⟩ := h1
    rw [NEnv.set_val_same]
  rw [NEnv.set_val_ne _ _ h1]
  by_cases h2 : s = t ∧ x = c
  · obtain ⟨rfl, rfl⟩ := h2
    rw [NEnv.set_val_same]
    show (if (s, x) ∈ (s, x) :: B then _ else _) = _
    rw [ite_eq_left List.mem_cons_self]
    funext i
    rw [NEnv.set_val_same]
  rw [NEnv.set_val_ne _ _ h2]
  have h3 : ¬(n :: s = n :: t ∧ x = c) := fun h => h2 ⟨List.cons_injective h.1, h.2⟩
  show (if (s, x) ∈ (t, c) :: B then _ else _) = (if (s, x) ∈ B then _ else _)
  have hm : (s, x) ∈ (t, c) :: B ↔ (s, x) ∈ B := by
    simp only [List.mem_cons, Prod.mk.injEq, h2, false_or]
  by_cases h4 : (s, x) ∈ B
  · rw [ite_eq_left (hm.2 h4), ite_eq_left h4]
    funext i
    rw [NEnv.set_val_ne _ _ h3]
  · rw [ite_eq_right (fun h => h4 (hm.1 h)), ite_eq_right h4, NEnv.set_val_ne _ _ h1]

mutual

/-- **Entry `b` of a batched program is the program on slice `b`.** -/
theorem Expr.vmap_eval (n : ℕ) (b : Fin n) : (B : List (Shape × Ident)) → (ρ : NEnv) →
    {s : Shape} → (e : Expr s) → VmapOK n e = true → ∀ i : Index s,
    (e.vmap n B).eval ρ (b, i) = e.eval (ρ.slice n B b) i
  | B, ρ, s, .arg x, _, i => by
    by_cases h : (s, x) ∈ B
    · simp only [Expr.vmap, h, ite_true]
      show ρ.val (n :: s) x (b, i) = (ρ.slice n B b).val s x i
      simp [NEnv.slice, h]
    · simp only [Expr.vmap, h, ite_false]
      show ρ.val s x i = (ρ.slice n B b).val s x i
      simp [NEnv.slice, h]
  | B, ρ, _, .op o args, hok, i => by
    show (o.vmapE n (Exprs.vmap n B args)).eval ρ (b, i) = o.meaning (Exprs.eval _ args) i
    rw [FOp.vmapE_eval, Exprs.vmap_eval n b B ρ args hok]
  | B, ρ, _, .index (n := m) (s := s) a k, hok, i => by
    have IH := Expr.vmap_eval n b B ρ a hok
    let X : Expr (m :: (s ++ [n])) := .op (.transpose [] [n] (m :: s)) (.cons (a.vmap n B) .nil)
    change (Expr.index X k).eval ρ (Index.append [n] i ((b, ()) : Index [n])) = _
    change (if h : 0 < m then X.eval ρ (clampIndex m h (ρ.ctr k),
        Index.append [n] i ((b, ()) : Index [n])) else 0) =
      (if h : 0 < m then a.eval (ρ.slice n B b) (clampIndex m h (ρ.ctr k), i) else 0)
    split
    · next h =>
      change (a.vmap n B).eval ρ ((Index.snd [n] (Index.append [n] i ((b, ()) : Index [n]))).1,
        (clampIndex m h (ρ.ctr k), Index.fst [n] (Index.append [n] i ((b, ()) : Index [n])))) = _
      have e1 : Index.snd [n] (Index.append [n] i ((b, ()) : Index [n])) = ((b, ()) : Index [n]) :=
        Index.snd_append [n] i _
      have e2 : Index.fst [n] (Index.append [n] i ((b, ()) : Index [n])) = i :=
        Index.fst_append [n] i _
      rw [e1, e2]
      exact IH _
    · rfl
  | B, ρ, _, .share (t := t) c v body, hok, i => by
    simp only [VmapOK, Bool.and_eq_true, Bool.not_eq_true'] at hok
    show (body.vmap n ((t, c) :: B)).eval (ρ.set (n :: t) c ((v.vmap n B).eval ρ)) (b, i) =
      body.eval ((ρ.slice n B b).set t c (v.eval (ρ.slice n B b))) i
    rw [Expr.vmap_eval n b ((t, c) :: B) _ body hok.1.2, NEnv.slice_set,
      Expr.eval_set _ _ _ _ body hok.2]
    congr 3
    funext j
    exact Expr.vmap_eval n b B ρ v hok.1.1 j
  | B, ρ, s, .loop m x init step, hok, i => by
    simp only [VmapOK, Bool.and_eq_true, Bool.not_eq_true'] at hok
    show (foldLoop m (fun M k => (step.vmap n ((s, x) :: B)).eval ((ρ.setCtr x k).set (n :: s) x M))
        ((init.vmap n B).eval ρ)) (b, i) =
      foldLoop m (fun M k => step.eval (((ρ.slice n B b).setCtr x k).set s x M))
        (init.eval (ρ.slice n B b)) i
    have hinit : (fun j => (init.vmap n B).eval ρ (b, j)) = init.eval (ρ.slice n B b) :=
      funext (Expr.vmap_eval n b B ρ init hok.1.1)
    rw [foldLoop_eq, foldLoop_eq, ← hinit]
    exact congrFun (foldl_hom (fun M : Value (n :: s) => fun j => M (b, j))
      (fun M k => (step.vmap n ((s, x) :: B)).eval ((ρ.setCtr x k).set (n :: s) x M))
      (fun M k => step.eval (((ρ.slice n B b).setCtr x k).set s x M))
      (fun M k => funext fun j => by
        rw [Expr.vmap_eval n b ((s, x) :: B) _ step hok.1.2, NEnv.slice_set,
          NEnv.slice_setCtr, Expr.eval_set _ _ _ _ step hok.2])
      ((init.vmap n B).eval ρ)) i

/-- Several batched programs, sliced at `b`, are the programs on slice `b`. -/
theorem Exprs.vmap_eval (n : ℕ) (b : Fin n) : (B : List (Shape × Ident)) → (ρ : NEnv) →
    {ss : List Shape} → (es : Exprs ss) → VmapOKs n es = true →
    Values.slice n b (Exprs.eval ρ (Exprs.vmap n B es)) = Exprs.eval (ρ.slice n B b) es
  | _, _, _, .nil, _ => rfl
  | B, ρ, _, .cons e es, hok => by
    simp only [VmapOKs, Bool.and_eq_true] at hok
    show (fun i => (e.vmap n B).eval ρ (b, i), Values.slice n b (Exprs.eval ρ (Exprs.vmap n B es))) =
      (e.eval (ρ.slice n B b), Exprs.eval (ρ.slice n B b) es)
    rw [Exprs.vmap_eval n b B ρ es hok.2]
    congr 1
    funext i
    exact Expr.vmap_eval n b B ρ e hok.1 i

end

end Axle
