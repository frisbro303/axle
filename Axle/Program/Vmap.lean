import Axle.Program.Expr

/-! # Batching programs

`Expr.vmap β e` batches the program `e` over a new leading dimension of size `n`: the variables
`β` batches hold a batch of values, one per position `b`, and the others one value for all. Each operation
becomes the same operation with the batch dimension in front, a shared value a batch of values, and
a loop a loop over a batch of states with one counter.

`Expr.vmap_eval`: entry `b` of the batched program is the program in the environment sliced at `b`
(`Batch.slice`). -/

namespace Axle

open StableHLO

/-- A tensor of shape `s` at every position of a batch. -/
def bcBatch (n : ℕ) {Γ : Ctx} {s : Shape} (a : Expr Γ s) : Expr Γ (n :: s) :=
  .op (.broadcast [n] s) (.cons a .nil)

/-- **An operation batched**, applied to batched arguments. -/
def FOp.vmapE (n : ℕ) {Γ : Ctx} : {ins : List Shape} → {s : Shape} → FOp ins s →
    Exprs Γ (ins.map (n :: ·)) → Expr Γ (n :: s)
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

/-- **Which variables are batched**, from the scope `Γ` of a program to the scope `Γ'` of its batch:
each variable is kept, one value for all positions, or batched, a tensor of shape `s` becoming one
of shape `n :: s`. -/
inductive Batch (n : ℕ) : Ctx → Ctx → Type
  /-- No variables. -/
  | nil : Batch n [] []
  /-- The innermost variable, one value for all positions. -/
  | keep {Γ Γ' : Ctx} {k : Kind} : Batch n Γ Γ' → Batch n (k :: Γ) (k :: Γ')
  /-- The innermost variable, one tensor per position. -/
  | batch {Γ Γ' : Ctx} {s : Shape} : Batch n Γ Γ' → Batch n (.tensor s :: Γ) (.tensor (n :: s) :: Γ')

/-- A variable of `k' :: Γ`: the innermost, of kind `k'`, or one of `Γ`. -/
def Idx.split : {Γ : Ctx} → {k k' : Kind} → Idx (k' :: Γ) k → PSum (k' = k) (Idx Γ k)
  | _, _, _, .here => .inl rfl
  | _, _, _, .there y => .inr y

/-- A variable holding a tensor, in the batch: a batch of tensors, or one tensor for all. -/
def Batch.var {n : ℕ} : {Γ Γ' : Ctx} → Batch n Γ Γ' → {s : Shape} → Idx Γ (.tensor s) →
    Expr Γ' (n :: s)
  | _, _, .nil, _, x => nomatch x
  | _, _, .keep (k := k) β, _, x => match x.split with
    | .inl h => bcBatch n (.var (h ▸ (Idx.here : Idx (k :: _) k)))
    | .inr y => (β.var y).weaken
  | _, _, .batch (s := s0) β, _, x => match x.split with
    | .inl h => (Kind.tensor.inj h) ▸ (Expr.var .here : Expr (.tensor (n :: s0) :: _) (n :: s0))
    | .inr y => (β.var y).weaken

/-- A loop counter, in the batch: the same counter. -/
def Batch.ctr {n : ℕ} : {Γ Γ' : Ctx} → Batch n Γ Γ' → Idx Γ .counter → Idx Γ' .counter
  | _, _, .nil, x => nomatch x
  | _, _, .keep (k := k) β, x => match x.split with
    | .inl h => h ▸ (Idx.here : Idx (k :: _) k)
    | .inr y => .there (β.ctr y)
  | _, _, .batch β, x => match x.split with
    | .inl h => nomatch h
    | .inr y => .there (β.ctr y)

mutual

/-- **A program batched** over a leading dimension of size `n`, with the variables `β` batches
batched. -/
def Expr.vmap {n : ℕ} : {Γ Γ' : Ctx} → Batch n Γ Γ' → {s : Shape} → Expr Γ s → Expr Γ' (n :: s)
  | _, _, β, _, .var x => β.var x
  | _, _, β, _, .op o args => o.vmapE n (Exprs.vmap β args)
  | _, _, β, _, .index (n := m) (s := s) a i =>
    .op (.transpose [] s [n])
      (.cons (.index (.op (.transpose [] [n] (m :: s)) (.cons (a.vmap β) .nil)) (β.ctr i)) .nil)
  | _, _, β, _, .share v body => .share (v.vmap β) (body.vmap β.batch)
  | _, _, β, _, .loop m init step => .loop m (init.vmap β) (step.vmap β.batch.keep)

/-- Several programs batched. -/
def Exprs.vmap {n : ℕ} : {Γ Γ' : Ctx} → Batch n Γ Γ' → {ss : List Shape} → Exprs Γ ss →
    Exprs Γ' (ss.map (n :: ·))
  | _, _, _, _, .nil => .nil
  | _, _, β, _, .cons e es => .cons (e.vmap β) (Exprs.vmap β es)

end

/-- The environment of position `b` of a batch: the batched variables sliced at `b`. -/
def Batch.slice {n : ℕ} (b : Fin n) : {Γ Γ' : Ctx} → Batch n Γ Γ' → Env Γ' → Env Γ
  | _, _, .nil, _ => ()
  | _, _, .keep β, ρ => (ρ.1, β.slice b ρ.2)
  | _, _, .batch β, ρ => (fun i => ρ.1 (b, i), β.slice b ρ.2)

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
theorem FOp.vmapE_eval (n : ℕ) (b : Fin n) {Γ : Ctx} (ρ : Env Γ) : {ins : List Shape} → {s : Shape} →
    (o : FOp ins s) → (xs : Exprs Γ (ins.map (n :: ·))) → (i : Index s) →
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

theorem Batch.var_eval {n : ℕ} (b : Fin n) : {Γ Γ' : Ctx} → (β : Batch n Γ Γ') → (ρ : Env Γ') →
    {s : Shape} → (x : Idx Γ (.tensor s)) → ∀ i, (β.var x).eval ρ (b, i) = x.get (β.slice b ρ) i
  | _, _, .keep _, _, _, .here, _ => rfl
  | _, _, .batch _, _, _, .here, _ => rfl
  | _, _, .keep β, ρ, _, .there x, i => by
    show (β.var x).weaken.eval ρ (b, i) = _
    rw [show ρ = (ρ.1, ρ.2) from rfl, Expr.eval_weaken]
    exact Batch.var_eval b β ρ.2 x i
  | _, _, .batch β, ρ, _, .there x, i => by
    show (β.var x).weaken.eval ρ (b, i) = _
    rw [show ρ = (ρ.1, ρ.2) from rfl, Expr.eval_weaken]
    exact Batch.var_eval b β ρ.2 x i

theorem Batch.ctr_get {n : ℕ} (b : Fin n) : {Γ Γ' : Ctx} → (β : Batch n Γ Γ') → (ρ : Env Γ') →
    (x : Idx Γ .counter) → (β.ctr x).get ρ = x.get (β.slice b ρ)
  | _, _, .keep _, _, .here => rfl
  | _, _, .keep β, ρ, .there x => Batch.ctr_get b β ρ.2 x
  | _, _, .batch β, ρ, .there x => Batch.ctr_get b β ρ.2 x

mutual

/-- **Entry `b` of a batched program is the program on slice `b`.** -/
theorem Expr.vmap_eval {n : ℕ} (b : Fin n) : {Γ Γ' : Ctx} → (β : Batch n Γ Γ') → (ρ : Env Γ') →
    {s : Shape} → (e : Expr Γ s) → ∀ i : Index s, (e.vmap β).eval ρ (b, i) = e.eval (β.slice b ρ) i
  | _, _, β, ρ, _, .var x, i => Batch.var_eval b β ρ x i
  | _, _, β, ρ, _, .op o args, i => by
    show (o.vmapE n (Exprs.vmap β args)).eval ρ (b, i) = o.meaning (Exprs.eval _ args) i
    rw [FOp.vmapE_eval, Exprs.vmap_eval b β ρ args]
  | _, _, β, ρ, _, .index (n := m) (s := s) a k, i => by
    have IH := Expr.vmap_eval b β ρ a
    let X : Expr _ (m :: (s ++ [n])) := .op (.transpose [] [n] (m :: s)) (.cons (a.vmap β) .nil)
    change (Expr.index X (β.ctr k)).eval ρ (Index.append [n] i ((b, ()) : Index [n])) = _
    change (if h : 0 < m then X.eval ρ (clampIndex m h ((β.ctr k).get ρ),
        Index.append [n] i ((b, ()) : Index [n])) else 0) =
      (if h : 0 < m then a.eval (β.slice b ρ) (clampIndex m h (k.get (β.slice b ρ)), i) else 0)
    rw [Batch.ctr_get b β ρ k]
    split
    · next h =>
      change (a.vmap β).eval ρ ((Index.snd [n] (Index.append [n] i ((b, ()) : Index [n]))).1,
        (clampIndex m h (k.get (β.slice b ρ)),
          Index.fst [n] (Index.append [n] i ((b, ()) : Index [n])))) = _
      have e1 : Index.snd [n] (Index.append [n] i ((b, ()) : Index [n])) = ((b, ()) : Index [n]) :=
        Index.snd_append [n] i _
      have e2 : Index.fst [n] (Index.append [n] i ((b, ()) : Index [n])) = i :=
        Index.fst_append [n] i _
      rw [e1, e2]
      exact IH _
    · rfl
  | _, _, β, ρ, _, .share (t := t) v body, i => by
    show (body.vmap β.batch).eval ((v.vmap β).eval ρ, ρ) (b, i) =
      body.eval (v.eval (β.slice b ρ), β.slice b ρ) i
    rw [Expr.vmap_eval b β.batch _ body i]
    show body.eval ((fun j => (v.vmap β).eval ρ (b, j)), β.slice b ρ) i = _
    congr 3
    funext j
    exact Expr.vmap_eval b β ρ v j
  | _, _, β, ρ, s, .loop m init step, i => by
    show (foldLoop m (fun M k => (step.vmap β.batch.keep).eval
        (((k : ℕ), M, ρ) : Env (.counter :: .tensor (n :: s) :: _))) ((init.vmap β).eval ρ)) (b, i) =
      foldLoop m (fun M k => step.eval (((k : ℕ), M, β.slice b ρ) : Env (.counter :: .tensor s :: _)))
        (init.eval (β.slice b ρ)) i
    have hinit : (fun j => (init.vmap β).eval ρ (b, j)) = init.eval (β.slice b ρ) :=
      funext (Expr.vmap_eval b β ρ init)
    rw [foldLoop_eq, foldLoop_eq, ← hinit]
    let G : Value (n :: s) → Fin m → Value (n :: s) := fun M k =>
      (step.vmap β.batch.keep).eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor (n :: s) :: _))
    let F : Value s → Fin m → Value s := fun M k =>
      step.eval (((k : ℕ), M, β.slice b ρ) : Env (.counter :: .tensor s :: _))
    have hGF : ∀ (M : Value (n :: s)) (k : Fin m), (fun j => G M k (b, j)) = F (fun j => M (b, j)) k :=
      fun M k => funext fun j =>
        Expr.vmap_eval b β.batch.keep (((k : ℕ), M, ρ) : Env (.counter :: .tensor (n :: s) :: _)) step j
    exact congrFun (foldl_hom (fun M : Value (n :: s) => fun j => M (b, j)) G F hGF
      ((init.vmap β).eval ρ)) i

/-- Several batched programs, sliced at `b`, are the programs on slice `b`. -/
theorem Exprs.vmap_eval {n : ℕ} (b : Fin n) : {Γ Γ' : Ctx} → (β : Batch n Γ Γ') → (ρ : Env Γ') →
    {ss : List Shape} → (es : Exprs Γ ss) →
    Values.slice n b (Exprs.eval ρ (Exprs.vmap β es)) = Exprs.eval (β.slice b ρ) es
  | _, _, _, _, _, .nil => rfl
  | _, _, β, ρ, _, .cons e es => by
    show (fun i => (e.vmap β).eval ρ (b, i), Values.slice n b (Exprs.eval ρ (Exprs.vmap β es))) =
      (e.eval (β.slice b ρ), Exprs.eval (β.slice b ρ) es)
    rw [Exprs.vmap_eval b β ρ es]
    congr 1
    funext i
    exact Expr.vmap_eval b β ρ e i

end

end Axle
