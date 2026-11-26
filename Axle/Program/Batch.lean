import Axle.Program.Compile

/-! # Batching: one program over a batch of inputs

`Term.batch B t` runs `t` on `B` inputs at once: every tensor gets a new leading dimension of size
`B`, and every operation becomes its batched form (`Op.batchRule`) — for most operations the same
operation on the larger shape, for the matrix operations the same operation with one more batch
dimension (one XLA call for the whole batch). Loop counters are shared by the batch.
`Term.batch_spec`: slice `i` of the batched result is `t`'s result on slice `i` of the inputs. -/

namespace Axle

variable (B : ℕ)

/-- Shapes with a leading batch dimension `B`. -/
abbrev Shape.batch (ss : List Shape) : List Shape := ss.map (B :: ·)

/-- A kind with a batch: tensors get a leading dimension `B`, counters stay. -/
def Kind.batch : Kind → Kind
  | .tensor s => .tensor (B :: s)
  | .counter => .counter

/-- Slice `i` of batched values. -/
def Values.slice : (ss : List Shape) → Values (Shape.batch B ss) → Fin B → Values ss
  | [], _, _ => ()
  | _ :: ss, (v, vs), i => (fun o => v (i, o), Values.slice ss vs i)

/-- Batched values from their slices. -/
def Values.unslice : (ss : List Shape) → (Fin B → Values ss) → Values (Shape.batch B ss)
  | [], _ => ()
  | _ :: ss, F => (fun o => (F o.1).1 o.2, Values.unslice ss fun i => (F i).2)

variable {B}

theorem Values.slice_unslice : (ss : List Shape) → (F : Fin B → Values ss) → (i : Fin B) →
    Values.slice B ss (Values.unslice B ss F) i = F i
  | [], _, _ => rfl
  | _ :: ss, F, i => by
    show ((fun o => (F i).1 o), Values.slice B ss (Values.unslice B ss fun i => (F i).2) i) = F i
    rw [Values.slice_unslice ss]
    rfl

/-- Batched values are determined by their slices. -/
theorem Values.ext_slice : (ss : List Shape) → (V W : Values (Shape.batch B ss)) →
    (∀ i, Values.slice B ss V i = Values.slice B ss W i) → V = W
  | [], _, _, _ => rfl
  | _ :: ss, (v, vs), (w, ws), h => by
    have h1 : v = w := funext fun ⟨i, o⟩ => congrFun (congrArg Prod.fst (h i)) o
    have h2 := Values.ext_slice ss vs ws fun i => congrArg Prod.snd (h i)
    rw [h1, h2]

/-! ## Batched operations -/

theorem size_cons (B : ℕ) {s t : Shape} (h : s.size = t.size) :
    Shape.size (B :: s) = Shape.size (B :: t) := by
  simp only [Shape.size, List.prod_cons] at h ⊢; rw [h]

/-- **Every operation's batched form**: a small program computing the operation on each slice of
batched inputs. Most operations are the same operation on the larger shape; the matrix
operations take the batch as one more batch dimension; `concat`, `slice` and `updateSlice` act on
the leading dimension, so the batch dimension is moved last around them. -/
def Op.batchRule (B : ℕ) : {ins outs : List Shape} → (o : Op ins outs) → {Γ : Scope} →
    (Fin o.indices → IndexExpr Γ) → Args Γ (Shape.batch B ins) → Term Γ (Shape.batch B outs)
  | _, _, .constant s c, _, _, _ => op1 (.constant (B :: s) c) .nil fun z => .ret vars[z]
  | _, _, .identity n, _, _, _ =>
    op1 (.identity n) .nil fun e =>
    op1 (.broadcast [B] [n, n]) vars[e] fun z => .ret vars[z]
  | _, _, .add s, _, _, xs => op1 (.add (B :: s)) xs fun z => .ret vars[z]
  | _, _, .multiply s, _, _, xs => op1 (.multiply (B :: s)) xs fun z => .ret vars[z]
  | _, _, .negate s, _, _, xs => op1 (.negate (B :: s)) xs fun z => .ret vars[z]
  | _, _, .divide s, _, _, xs => op1 (.divide (B :: s)) xs fun z => .ret vars[z]
  | _, _, .sqrt s, _, _, xs => op1 (.sqrt (B :: s)) xs fun z => .ret vars[z]
  | _, _, .abs s, _, _, xs => op1 (.abs (B :: s)) xs fun z => .ret vars[z]
  | _, _, .sign s, _, _, xs => op1 (.sign (B :: s)) xs fun z => .ret vars[z]
  | _, _, .contract b m k n, _, _, xs => op1 (.contract (B :: b) m k n) xs fun z => .ret vars[z]
  | _, _, .sum s t, _, _, xs => op1 (.sum (B :: s) t) xs fun z => .ret vars[z]
  | _, _, .swap a x y, _, _, xs => op1 (.swap (B :: a) x y) xs fun z => .ret vars[z]
  | _, _, .reshape s t h, _, _, xs =>
    op1 (.reshape (B :: s) (B :: t) (size_cons B h)) xs fun z => .ret vars[z]
  | _, _, .broadcast p s, _, _, .cons x .nil =>
    -- `z[i, q, j] = 1[i, q] · x[i, j]`: a contraction over no dimensions, batched over `i`.
    op1 (.constant ([B] ++ p ++ []) 1) .nil fun one =>
    op1 (.contract [B] p [] s) vars[one, x] fun z => .ret vars[z]
  | _, _, .triangle b n lower, _, _, xs => op1 (.triangle (B :: b) n lower) xs fun z => .ret vars[z]
  | _, _, .concat a c s, _, _, .cons x (.cons y .nil) =>
    op1 (.swap [] [B] (a :: s)) vars[x] fun xt =>
    op1 (.swap [] [B] (c :: s)) vars[y] fun yt =>
    op1 (.concat a c (s ++ [B])) vars[xt, yt] fun zt =>
    op1 (.swap [] ((a + c) :: s) [B]) vars[zt] fun z => .ret vars[z]
  | _, _, .slice n w s h, _, ι, .cons x .nil =>
    op1 (.swap [] [B] (n :: s)) vars[x] fun xt =>
    opI (.slice n w (s ++ [B]) h) (upIdx ι) vars[xt] fun zt =>
    op1 (.swap [] (w :: s) [B]) vars[zt] fun z => .ret vars[z]
  | _, _, .updateSlice n w s h, _, ι, .cons x (.cons y .nil) =>
    op1 (.swap [] [B] (n :: s)) vars[x] fun xt =>
    op1 (.swap [] [B] (w :: s)) vars[y] fun yt =>
    opI (.updateSlice n w (s ++ [B]) h) (upIdx ι) vars[xt, yt] fun zt =>
    op1 (.swap [] (n :: s) [B]) vars[zt] fun z => .ret vars[z]
  | _, _, .cholesky b n, _, _, xs => op1 (.cholesky (B :: b) n) xs fun z => .ret vars[z]
  | _, _, .solveLower b n k, _, _, xs => op1 (.solveLower (B :: b) n k) xs fun z => .ret vars[z]
  | _, _, .solveUpper b n k, _, _, xs => op1 (.solveUpper (B :: b) n k) xs fun z => .ret vars[z]
  | _, _, .qr b m n h, _, _, xs => op2 (.qr (B :: b) m n h) xs fun q r => .ret vars[q, r]
  | _, _, .eigh b n, _, _, xs => op2 (.eigh (B :: b) n) xs fun v w => .ret vars[v, w]

end Axle

namespace Axle

/-! ## Moving the batch dimension -/

theorem Index.equivFin_cons_val (B : ℕ) (s : Shape) (i : Fin B) (o : Index s) :
    ((Index.equivFin (B :: s)) (i, o)).val = (Index.equivFin s o).val + s.size * i.val := by
  show (finProdFinEquiv (m := B) (n := s.size) (i, Index.equivFin s o)).val = _
  rw [finProdFinEquiv_apply_val]

theorem reshapeSel_val (s t : Shape) (h : s.size = t.size) (o : Index t) :
    (Index.equivFin s (reshapeSel s t h o)).val = (Index.equivFin t o).val := by
  simp [reshapeSel]

theorem reshapeSel_cons (B : ℕ) (s t : Shape) (h : s.size = t.size)
    (h' : Shape.size (B :: s) = Shape.size (B :: t)) (i : Fin B) (o : Index t) :
    reshapeSel (B :: s) (B :: t) h' (i, o) = (i, reshapeSel s t h o) := by
  apply (Index.equivFin (B :: s)).injective
  apply Fin.ext
  refine (reshapeSel_val (B :: s) (B :: t) h' (i, o)).trans ?_
  have e1 := Index.equivFin_cons_val B t i o
  have e2 := Index.equivFin_cons_val B s i (reshapeSel s t h o)
  have e3 := reshapeSel_val s t h o
  rw [e1, e2, e3, h]

/-- The batch index moved last, then back. -/
theorem swapSel_last (B a : ℕ) (s : Shape) (i : Fin B) (r : Fin a) (q : Index s) :
    swapSel [] [B] (a :: s) (r, Index.append [B] q (i, ())) = (i, (r, q)) := by
  have h1 : Index.snd [B] (Index.append [B] q (i, ())) = (i, ()) := Index.snd_append _ _ _
  have h2 : Index.fst [B] (Index.append [B] q (i, ())) = q := Index.fst_append _ _ _
  show Index.append (a :: s) (Index.snd [B] (Index.append [B] q (i, ())))
    (r, Index.fst [B] (Index.append [B] q (i, ()))) = (i, (r, q))
  rw [h1, h2]; rfl

theorem swapSel_first (B a : ℕ) (s : Shape) (i : Fin B) (o : Index (a :: s)) :
    swapSel [] (a :: s) [B] (i, o) = (o.1, Index.append [B] o.2 (i, ())) := rfl

theorem Op.batchRule_meaning (B : ℕ) : ∀ {ins outs : List Shape} (o : Op ins outs) {Γ : Scope}
    (ι : Fin o.indices → IndexExpr Γ) (xs : Args Γ (Shape.batch B ins)) (σ : Env Γ) (i : Fin B),
    Values.slice B outs ((o.batchRule B ι xs).meaning σ) i =
      o.meaning (fun j => (ι j).eval σ) (Values.slice B ins (xs.get σ) i)
  | _, _, .constant .., _, _, .nil, _, _ => rfl
  | _, _, .identity _, _, _, .nil, _, _ => rfl
  | _, _, .add _, _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .multiply _, _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .negate _, _, _, .cons _ .nil, _, _ => rfl
  | _, _, .divide _, _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .sqrt _, _, _, .cons _ .nil, _, _ => rfl
  | _, _, .abs _, _, _, .cons _ .nil, _, _ => rfl
  | _, _, .sign _, _, _, .cons _ .nil, _, _ => rfl
  | _, _, .contract .., _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .sum .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .swap .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .reshape s t h, _, _, .cons x .nil, σ, i => by
    refine Prod.ext (funext fun o => ?_) rfl
    show x.get σ (reshapeSel (B :: s) (B :: t) _ (i, o)) = x.get σ (i, reshapeSel s t h o)
    rw [reshapeSel_cons B s t h]
  | _, _, .broadcast p s, _, _, .cons x .nil, σ, i => by
    refine Prod.ext (funext fun o => ?_) rfl
    show (∑ l : Unit, ((1 : ℚ) : ℝ) * x.get σ (i, Index.snd s o)) = x.get σ (i, Index.snd s o)
    simp
  | _, _, .triangle .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .concat a c s, _, _, .cons x (.cons y .nil), σ, i => by
    refine Prod.ext (funext fun o => ?_) rfl
    show pick₂ (fun q => x.get σ (swapSel [] [B] (a :: s) q))
        (fun q => y.get σ (swapSel [] [B] (c :: s) q))
        (concatSel a c (s ++ [B]) (o.1, Index.append [B] o.2 (i, ()))) =
      pick₂ (fun q => x.get σ (i, q)) (fun q => y.get σ (i, q)) (concatSel a c s o)
    unfold concatSel
    by_cases h : o.1.val < a
    · simp only [h, ↓reduceDIte, pick₂]; rw [swapSel_last]; rfl
    · simp only [h, ↓reduceDIte, pick₂]; rw [swapSel_last]; rfl
  | _, _, .slice n w s h, Γ, ι, .cons x .nil, σ, i => by
    refine Prod.ext (funext fun o => ?_) rfl
    have hι : ∀ j, IndexExpr.eval (Γ := .tensor (n :: (s ++ [B])) :: Γ)
        ((fun q => x.get σ (swapSel [] [B] (n :: s) q)), σ)
        ((ι j).rename fun v => Var.there v) = (ι j).eval σ := fun j =>
      IndexExpr.eval_rename (Δ := .tensor (n :: (s ++ [B])) :: Γ) (f := fun v => Var.there v)
        (ρ := σ) (σ := ((fun q => x.get σ (swapSel [] [B] (n :: s) q)), σ)) (fun _ => rfl) (ι j)
    show x.get σ (swapSel [] [B] (n :: s) (sliceSel n w (s ++ [B]) h
        (offset0 fun j => IndexExpr.eval (Γ := .tensor (n :: (s ++ [B])) :: Γ)
          ((fun q => x.get σ (swapSel [] [B] (n :: s) q)), σ) ((ι j).rename fun v => Var.there v))
        (o.1, Index.append [B] o.2 (i, ())))) =
      x.get σ (i, sliceSel n w s h (offset0 fun j => (ι j).eval σ) o)
    simp only [hι]
    exact congrArg (x.get σ) (swapSel_last B n s i _ o.2)
  | _, _, .updateSlice n w s h, Γ, ι, .cons x (.cons y .nil), σ, i => by
    refine Prod.ext (funext fun o => ?_) rfl
    set X : Value (n :: (s ++ [B])) := fun q => x.get σ (swapSel [] [B] (n :: s) q)
    set Y : Value (w :: (s ++ [B])) := fun q => y.get σ (swapSel [] [B] (w :: s) q)
    have hι : ∀ j, IndexExpr.eval (Γ := .tensor (w :: (s ++ [B])) :: .tensor (n :: (s ++ [B])) :: Γ)
        (Y, X, σ) ((ι j).rename fun v => Var.there (Var.there v)) = (ι j).eval σ := fun j =>
      IndexExpr.eval_rename (Δ := .tensor (w :: (s ++ [B])) :: .tensor (n :: (s ++ [B])) :: Γ)
        (f := fun v => Var.there (Var.there v)) (ρ := σ) (σ := (Y, X, σ)) (fun _ => rfl) (ι j)
    show pick₂ X Y (updateSliceSel n w (s ++ [B])
        (offset0 fun j => IndexExpr.eval (Γ := .tensor (w :: (s ++ [B])) :: .tensor (n :: (s ++ [B])) :: Γ)
          (Y, X, σ) ((ι j).rename fun v => Var.there (Var.there v)))
        (o.1, Index.append [B] o.2 (i, ()))) =
      pick₂ (fun q => x.get σ (i, q)) (fun q => y.get σ (i, q))
        (updateSliceSel n w s (offset0 fun j => (ι j).eval σ) o)
    simp only [hι]
    unfold updateSliceSel
    by_cases hr : clampOffset n w (offset0 fun j => (ι j).eval σ) ≤ o.1.val ∧
        o.1.val < clampOffset n w (offset0 fun j => (ι j).eval σ) + w
    · simp only [hr, and_self, ↓reduceDIte, pick₂, Y]; rw [swapSel_last]; rfl
    · simp only [hr, ↓reduceDIte, pick₂, X]; rw [swapSel_last]; rfl
  | _, _, .cholesky .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .solveLower .., _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .solveUpper .., _, _, .cons _ (.cons _ .nil), _, _ => rfl
  | _, _, .qr .., _, _, .cons _ .nil, _, _ => rfl
  | _, _, .eigh .., _, _, .cons _ .nil, _, _ => rfl

/-! ## Batching programs -/

/-- Where each variable of `Γ` lives in `Δ`, batched. -/
abbrev BRen (B : ℕ) (Γ Δ : Scope) := ∀ {k : Kind}, Var Γ k → Var Δ (k.batch B)

variable {B : ℕ}

def IndexExpr.brename {Γ Δ : Scope} (f : BRen B Γ Δ) : IndexExpr Γ → IndexExpr Δ
  | .lit n => .lit n
  | .var v => .var (f v)
  | .add a b => .add (a.brename f) (b.brename f)
  | .mul a b => .mul (a.brename f) (b.brename f)
  | .sub a b => .sub (a.brename f) (b.brename f)

def Args.brename {Γ Δ : Scope} (f : BRen B Γ Δ) : {ss : List Shape} → Args Γ ss →
    Args Δ (Shape.batch B ss)
  | [], .nil => .nil
  | _ :: _, .cons v rest => .cons (f v) (rest.brename f)

/-- New tensors `outs`, standing for the batched variables `ys`. -/
def BRen.push {Γ Δ : Scope} (f : BRen B Γ Δ) : {outs : List Shape} →
    Args Δ (Shape.batch B outs) → BRen B (Shape.kinds outs ++ Γ) Δ
  | [], .nil, _, v => f v
  | _ :: _, .cons y _, _, .here => y
  | _ :: _, .cons _ ys, _, .there v => BRen.push f ys v

/-- Under a loop counter (shared by the batch). -/
def BRen.liftCounter {Γ Δ : Scope} (f : BRen B Γ Δ) : BRen B (.counter :: Γ) (.counter :: Δ)
  | _, .here => .here
  | _, .there v => .there (f v)

/-- The variables of new tensors `ss`. -/
def freshArgs {Δ : Scope} : (ss : List Shape) → Args (Shape.kinds ss ++ Δ) ss
  | [] => .nil
  | _ :: ss => .cons .here ((freshArgs ss).rename fun v => .there v)

/-- **The batched program**: every operation replaced by its batched form, loops kept (one
`stablehlo.while` for the whole batch). -/
def Term.batch (B : ℕ) : {Γ : Scope} → {r : List Shape} → Term Γ r → {Δ : Scope} → BRen B Γ Δ →
    Term Δ (Shape.batch B r)
  | _, _, .ret xs, _, f => .ret (xs.brename f)
  | _, _, .op o ι xs body, _, f =>
    (o.batchRule B (fun j => (ι j).brename f) (xs.brename f)).seq fun _ g ys =>
      body.batch B (BRen.push (fun v => g (f v)) ys)
  | _, _, @Term.loop _ ss _ n down init step body, _, f =>
    .loop n down (init.brename f)
      (step.batch B (BRen.liftCounter (BRen.push (fun v => Ren.weaken (Shape.batch B ss) (f v))
        (freshArgs (Shape.batch B ss)))))
      (body.batch B (BRen.push (fun v => Ren.weaken (Shape.batch B ss) (f v))
        (freshArgs (Shape.batch B ss))))

/-! ## Correctness -/

/-- `f` relates batched variables to the variables of each slice: tensors slice, counters agree. -/
structure BRen.Agrees {Γ Δ : Scope} (f : BRen B Γ Δ) (ρ : Fin B → Env Γ) (σ : Env Δ) : Prop where
  tensor : ∀ {s : Shape} (v : Var Γ (.tensor s)) (i : Fin B) (o : Index s),
    (f v).get σ (i, o) = v.get (ρ i) o
  counter : ∀ (v : Var Γ .counter) (i : Fin B), (f v).get σ = v.get (ρ i)

theorem Args.slice_brename {Γ Δ : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) (i : Fin B) :
    ∀ {ss : List Shape} (xs : Args Γ ss), Values.slice B ss ((xs.brename f).get σ) i = xs.get (ρ i)
  | [], .nil => rfl
  | _ :: _, .cons v rest => by
    show ((fun o => (f v).get σ (i, o)), Values.slice B _ ((rest.brename f).get σ) i) =
      (v.get (ρ i), rest.get (ρ i))
    rw [Args.slice_brename h i rest]
    exact Prod.ext (funext fun o => h.tensor v i o) rfl

theorem IndexExpr.eval_brename {Γ Δ : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) (i : Fin B) (e : IndexExpr Γ) : (e.brename f).eval σ = e.eval (ρ i) := by
  induction e with
  | lit n => rfl
  | var v => exact h.counter v i
  | add a b iha ihb => simp [IndexExpr.brename, IndexExpr.eval, iha, ihb]
  | mul a b iha ihb => simp [IndexExpr.brename, IndexExpr.eval, iha, ihb]
  | sub a b iha ihb => simp [IndexExpr.brename, IndexExpr.eval, iha, ihb]

theorem BRen.Agrees.ren {Γ Δ Δ' : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) {g : Ren Δ Δ'} {σ' : Env Δ'} (hg : g.Agrees σ σ') :
    BRen.Agrees (fun v => g (f v)) ρ σ' :=
  ⟨fun v i o => by
    show (g (f v)).get σ' (i, o) = _
    rw [show (g (f v)).get σ' = (f v).get σ from hg (f v)]; exact h.tensor v i o,
   fun v i => (hg (f v)).trans (h.counter v i)⟩

theorem BRen.Agrees.push {Γ Δ : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) : ∀ {outs : List Shape} (ys : Args Δ (Shape.batch B outs)),
    BRen.Agrees (BRen.push f ys) (fun i => Env.push (Values.slice B outs (ys.get σ) i) (ρ i)) σ
  | [], .nil => h
  | _ :: outs, .cons y ys => by
    have ih := BRen.Agrees.push h (outs := outs) ys
    refine ⟨fun v i o => ?_, fun v i => ?_⟩
    · cases v with
      | here => rfl
      | there v => exact ih.tensor v i o
    · cases v with
      | there v => exact ih.counter v i

theorem BRen.Agrees.liftCounter {Γ Δ : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) (c : ℕ) :
    BRen.Agrees (BRen.liftCounter f) (fun i => ((c, ρ i) : Env (.counter :: Γ)))
      ((c, σ) : Env (.counter :: Δ)) :=
  ⟨fun v i o => by
    cases v with
    | there v => exact h.tensor v i o,
   fun v i => by
    cases v with
    | here => rfl
    | there v => exact h.counter v i⟩

theorem freshArgs_get {Δ : Scope} : (ss : List Shape) → (V : Values ss) → (σ : Env Δ) →
    (freshArgs ss).get (Env.push V σ) = V
  | [], (), _ => rfl
  | s :: ss, (v, vs), σ => by
    have := Args.get_rename (Γ := Shape.kinds ss ++ Δ) (Δ := Kind.tensor s :: (Shape.kinds ss ++ Δ))
      (f := fun w => Var.there w) (ρ := Env.push vs σ) (σ := (v, Env.push vs σ)) (fun _ => rfl)
      (freshArgs ss)
    exact Prod.ext rfl (this.trans (freshArgs_get ss vs σ))

/-- The variables of a loop's state and the scope around it, batched. -/
theorem BRen.Agrees.state {Γ Δ : Scope} {f : BRen B Γ Δ} {ρ : Fin B → Env Γ} {σ : Env Δ}
    (h : f.Agrees ρ σ) (ss : List Shape) (S : Values (Shape.batch B ss)) :
    BRen.Agrees (BRen.push (fun v => Ren.weaken (Shape.batch B ss) (f v)) (freshArgs (Shape.batch B ss)))
      (fun i => Env.push (Values.slice B ss S i) (ρ i)) (Env.push S σ) := by
  have := BRen.Agrees.push (h.ren (Ren.weaken_agrees (Shape.batch B ss) S σ)) (outs := ss)
    (freshArgs (Shape.batch B ss))
  rwa [freshArgs_get] at this

theorem Values.slice_iterate {ss : List Shape} (F : ℕ → Values (Shape.batch B ss) → Values (Shape.batch B ss))
    (G : Fin B → ℕ → Values ss → Values ss)
    (hFG : ∀ j S i, Values.slice B ss (F j S) i = G i j (Values.slice B ss S i)) :
    ∀ (m : ℕ) (S : Values (Shape.batch B ss)) (i : Fin B),
      Values.slice B ss (iterate F m S) i = iterate (G i) m (Values.slice B ss S i)
  | 0, _, _ => rfl
  | m + 1, S, i => by
    show Values.slice B ss (F m (iterate F m S)) i = G i m (iterate (G i) m (Values.slice B ss S i))
    rw [hFG, Values.slice_iterate F G hFG m S i]

/-- **Batching is correct**: slice `i` of the batched program's result is the program's result
on slice `i` of everything in scope. -/
theorem Term.batch_spec {Γ : Scope} {r : List Shape} (t : Term Γ r) :
    ∀ {Δ : Scope} (f : BRen B Γ Δ) (ρ : Fin B → Env Γ) (σ : Env Δ), f.Agrees ρ σ →
      ∀ i, Values.slice B r ((t.batch B f).meaning σ) i = t.meaning (ρ i) := by
  induction t with
  | ret xs => intro Δ f ρ σ h i; exact Args.slice_brename h i xs
  | @op Γ ins outs r o ι xs body ih =>
    intro Δ f ρ σ h i
    let Ψ : Values (Shape.batch B outs) → Values (Shape.batch B r) := fun W =>
      Values.unslice B r fun i' => body.meaning (Env.push (Values.slice B outs W i') (ρ i'))
    have hseq := Term.seq_spec (o.batchRule B (fun j => (ι j).brename f) (xs.brename f))
      (fun _ g ys => body.batch B (BRen.push (fun v => g (f v)) ys)) Ψ σ
      (fun Δ' g ys σ' hg => Values.ext_slice r _ _ fun i' => by
        rw [Values.slice_unslice]
        exact ih _ _ σ' ((h.ren hg).push ys) i')
    show Values.slice B r ((Term.seq _ _).meaning σ) i = _
    rw [hseq, Values.slice_unslice, Op.batchRule_meaning, Args.slice_brename h i xs]
    have hι : (fun j => ((ι j).brename f).eval σ) = fun j => (ι j).eval (ρ i) :=
      funext fun j => IndexExpr.eval_brename h i (ι j)
    rw [hι]
    rfl
  | @loop Γ ss r n down init step body ihs ihb =>
    intro Δ f ρ σ h i
    have hstep : ∀ j (S : Values (Shape.batch B ss)) i',
        Values.slice B ss ((step.batch B (BRen.liftCounter (BRen.push
          (fun v => Ren.weaken (Shape.batch B ss) (f v)) (freshArgs (Shape.batch B ss))))).meaning
            ((counterAt down n j, Env.push S σ) : Env (.counter :: Shape.kinds (Shape.batch B ss) ++ Δ))) i' =
        step.meaning ((counterAt down n j, Env.push (Values.slice B ss S i') (ρ i')) :
          Env (.counter :: Shape.kinds ss ++ Γ)) :=
      fun j S i' => ihs _ _ _ ((h.state ss S).liftCounter (counterAt down n j)) i'
    show Values.slice B r ((body.batch B _).meaning (Env.push (iterate _ n ((init.brename f).get σ)) σ)) i =
      body.meaning (Env.push (iterate _ n (init.get (ρ i))) (ρ i))
    beta_reduce
    rw [ihb _ _ _ (h.state ss _) i, Values.slice_iterate _ (fun i' j S => step.meaning
      ((counterAt down n j, Env.push S (ρ i')) : Env (.counter :: Shape.kinds ss ++ Γ))) hstep, Args.slice_brename h i init]

end Axle
