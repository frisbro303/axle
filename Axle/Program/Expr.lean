import Axle.Program.Meaning

/-! # Expressions

The expression of a program (`Expr s`, for a result of shape `s`) over tensors of real numbers,
made of operations (`FOp`), entries of arrays at loop counters, shared values and loops. `@[jit]`
builds it from a Mathlib function. Its meaning (`Expr.eval`) is stated with Mathlib's own
operations. `Expr.compile` (`Axle/Program/Compile.lean`) turns it into a StableHLO program with the
same meaning, and that is proven once for all expressions. -/

namespace Axle

open StableHLO

theorem exists_sumIdx : ∃ g : (t : Shape) → (Index t → ℝ) → ℝ, g = fun _ f => ∑ j, f j :=
  ⟨_, rfl⟩

/-- A sum over all positions, as a function that neither Lean's elaborator nor its kernel unfolds. -/
noncomputable def sumIdxFn : (t : Shape) → (Index t → ℝ) → ℝ := Classical.choose exists_sumIdx

/-- `∑ j, f j` over the positions of a tensor of shape `t`. It is never unfolded by definition, so
that checking that two programs compute the same sum compares the summands rather than adding up
every position (`sumIdx_eq` unfolds it). -/
noncomputable def sumIdx {t : Shape} (f : Index t → ℝ) : ℝ := sumIdxFn t f

@[simp] theorem sumIdx_eq {t : Shape} (f : Index t → ℝ) : sumIdx f = ∑ j, f j := by
  unfold sumIdx sumIdxFn
  rw [Classical.choose_spec exists_sumIdx]

/-- **The operations of programs**, on tensors of real numbers, with the shapes of their
inputs and of their result. Each compiles to one StableHLO operation, or a few. -/
inductive FOp : List Shape → Shape → Type
  /-- Every entry the rational `c`. -/
  | const (s : Shape) (c : ℚ) : FOp [] s
  /-- The `n × n` identity matrix. -/
  | eye (n : ℕ) : FOp [] [n, n]
  /-- An entrywise function of one tensor. -/
  | unary (f : UnaryFn) (s : Shape) : FOp [s] s
  /-- An entrywise function of two tensors of the same shape. -/
  | binary (f : BinaryFn) (s : Shape) : FOp [s, s] s
  /-- A tensor of shape `t` repeated over new leading dimensions `s`. -/
  | broadcast (s t : Shape) : FOp [t] (s ++ t)
  /-- For each position of the batch dimensions `b`, the contraction of the dimensions `k` of the
  first tensor with the dimensions `k` of the second: matrix products, matrix–vector products and
  dot products, batched. After the batch, the first tensor has its free dimensions `m` then `k`, or
  with `lt`, `k` then `m`, and the second has `k` then its free dimensions `n`, or with `rt`, `n`
  then `k` (`Shape.blocks`), so that `Aᵀ * B` and `A * Bᵀ` need no transpose. -/
  | contract (b m k n : Shape) (lt rt : Bool) :
      FOp [b ++ Shape.blocks lt m k, b ++ Shape.blocks rt k n] (b ++ (m ++ n))
  /-- For each position of the batch dimensions `b`, the dimensions `s` after them swapped with
  the trailing ones `t`. -/
  | transpose (b s t : Shape) : FOp [b ++ (s ++ t)] (b ++ (t ++ s))
  /-- The sum over the trailing dimensions `t`. -/
  | sum (s t : Shape) : FOp [s ++ t] s
  /-- The same entries, in row-major order, in another shape. -/
  | reshape (s t : Shape) (h : s.size = t.size) : FOp [s] t

/-- **What an operation means**, its exact result on exact inputs. -/
noncomputable def FOp.meaning : {ins : List Shape} → {s : Shape} → FOp ins s → Values ins → Value s
  | _, _, .const _ c, _ => fun _ => (c : ℝ)
  | _, _, .eye _, _ => fun i => if i.1 = i.2.1 then 1 else 0
  | _, _, .unary f _, v => fun i => f.eval (v.1 i)
  | _, _, .binary f _, v => fun i => f.eval (v.1 i) (v.2.1 i)
  | _, _, .broadcast _ t, v => fun i => v.1 (Index.snd t i)
  | _, _, .contract _ m k n lt rt, v => fun i =>
    let r := Index.snd (m ++ n) i
    sumIdx fun j : Index k =>
      v.1 (Index.append (Shape.blocks lt m k) (Index.fst (m ++ n) i) (Index.blocks lt (Index.fst n r) j)) *
        v.2.1 (Index.append (Shape.blocks rt k n) (Index.fst (m ++ n) i)
          (Index.blocks rt j (Index.snd n r)))
  | _, _, .transpose _ s t, v => fun i =>
    let r := Index.snd (t ++ s) i
    v.1 (Index.append (s ++ t) (Index.fst (t ++ s) i) (Index.append t (Index.snd s r) (Index.fst s r)))
  | _, _, .sum _ t, v => fun i => sumIdx fun j : Index t => v.1 (Index.append t i j)
  | _, _, .reshape s t h, v => fun i =>
    v.1 ((Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i)))

/-- What a variable of a program holds: a tensor of shape `s`, or a loop counter. -/
inductive Kind where
  /-- A tensor of shape `s`. -/
  | tensor (s : Shape)
  /-- A loop counter. -/
  | counter
  deriving DecidableEq

/-- The variables in scope, innermost first, by what each holds. -/
abbrev Ctx := List Kind

/-- **A variable** of kind `k` in the scope `Γ`: its position, counting from the innermost. -/
inductive Idx : Ctx → Kind → Type
  /-- The innermost variable. -/
  | here {Γ : Ctx} {k : Kind} : Idx (k :: Γ) k
  /-- A variable of the rest of the scope. -/
  | there {Γ : Ctx} {k k' : Kind} : Idx Γ k → Idx (k' :: Γ) k

/-- The exact value of a variable of kind `k`: a tensor, or a counter. -/
@[reducible] def Kind.Val : Kind → Type
  | .tensor s => Value s
  | .counter => ℕ

/-- Values for the variables in scope. -/
@[reducible] def Env : Ctx → Type
  | [] => Unit
  | k :: Γ => k.Val × Env Γ

/-- A variable of `k' :: Γ`: the innermost, of kind `k'`, or one of `Γ`. -/
def Idx.split : {Γ : Ctx} → {k k' : Kind} → Idx (k' :: Γ) k → PSum (k' = k) (Idx Γ k)
  | _, _, _, .here => .inl rfl
  | _, _, _, .there y => .inr y

/-- `ρ`, with the value `v` of one more variable in front. -/
abbrev Env.push {Γ : Ctx} {k : Kind} (v : k.Val) (ρ : Env Γ) : Env (k :: Γ) := (v, ρ)

/-- The value of a variable. -/
def Idx.get : {Γ : Ctx} → {k : Kind} → Idx Γ k → Env Γ → k.Val
  | _ :: _, _, .here, ρ => ρ.1
  | _ :: _, _, .there x, ρ => x.get ρ.2

mutual

/-- **Expressions**, the expression of a program for a tensor of shape `s`, with the variables `Γ` in
scope. A variable is a position in `Γ`, so every expression reads only variables in scope, at the
kind they hold. -/
inductive Expr : Ctx → Shape → Type
  /-- A variable holding a tensor. -/
  | var {Γ : Ctx} {s : Shape} (x : Idx Γ (.tensor s)) : Expr Γ s
  /-- An operation applied to tensors. -/
  | op {Γ : Ctx} {ins : List Shape} {s : Shape} (o : FOp ins s) (args : Exprs Γ ins) : Expr Γ s
  /-- Entry `i` of the array `a`, where `i` is a loop counter (clamped to the array). -/
  | index {Γ : Ctx} {n : ℕ} {s : Shape} (a : Expr Γ (n :: s)) (i : Idx Γ .counter) : Expr Γ s
  /-- `v`, computed once, as the innermost variable of `body`. -/
  | share {Γ : Ctx} {s t : Shape} (v : Expr Γ t) (body : Expr (.tensor t :: Γ) s) : Expr Γ s
  /-- From `init`, `n` steps of `step`, which sees the counter, then the state, in front of `Γ`. -/
  | loop {Γ : Ctx} {s : Shape} (n : ℕ) (init : Expr Γ s) (step : Expr (.counter :: .tensor s :: Γ) s) :
      Expr Γ s

/-- Several expressions. -/
inductive Exprs : Ctx → List Shape → Type
  /-- None. -/
  | nil {Γ : Ctx} : Exprs Γ []
  /-- One more, `e`, in front of `es`. -/
  | cons {Γ : Ctx} {s : Shape} {ss : List Shape} (e : Expr Γ s) (es : Exprs Γ ss) : Exprs Γ (s :: ss)

end

theorem exists_foldLoop :
    ∃ g : (α : Type) → (n : ℕ) → (α → Fin n → α) → α → α, g = fun _ n => Fin.foldl n :=
  ⟨_, rfl⟩

/-- `Fin.foldl`, as a function that neither Lean's elaborator nor its kernel unfolds. -/
noncomputable def foldLoopFn : (α : Type) → (n : ℕ) → (α → Fin n → α) → α → α :=
  Classical.choose exists_foldLoop

/-- `n` steps of `f` from `x`: the meaning of a loop. It is `Fin.foldl` (`foldLoop_eq`), but is
never unfolded by definition, so that checking that two loops are equal compares their steps once
rather than unrolling `n` of them. -/
noncomputable def foldLoop {α : Type} (n : ℕ) (f : α → Fin n → α) (x : α) : α :=
  foldLoopFn α n f x

theorem foldLoop_eq {α : Type} (n : ℕ) (f : α → Fin n → α) (x : α) :
    foldLoop n f x = Fin.foldl n f x := by
  unfold foldLoop foldLoopFn
  rw [Classical.choose_spec exists_foldLoop]

/-- A map that commutes with each step commutes with the fold. -/
theorem foldl_hom {α β : Type} (v : α → β) : {n : ℕ} → (G : α → Fin n → α) → (F : β → Fin n → β) →
    (∀ a i, v (G a i) = F (v a) i) → ∀ a, v (Fin.foldl n G a) = Fin.foldl n F (v a)
  | 0, _, _, _, _ => by simp [Fin.foldl_zero]
  | _ + 1, G, F, h, a => by
    rw [Fin.foldl_succ, Fin.foldl_succ, ← h]
    exact foldl_hom v (fun x i => G x i.succ) (fun x i => F x i.succ) (fun a i => h a i.succ) _

/-- A loop counter that is a position of the array is not clamped. -/
@[simp] theorem clampIndex_fin {n : ℕ} (h : 0 < n) (i : Fin n) : clampIndex n h (i : ℕ) = i := by
  ext
  simp [clampIndex]
  omega

mutual

/-- **What an expression means**, with its variables given values by `ρ`. -/
noncomputable def Expr.eval : {Γ : Ctx} → Env Γ → {s : Shape} → Expr Γ s → Value s
  | _, ρ, _, .var x => x.get ρ
  | _, ρ, _, .op o args => o.meaning (Exprs.eval ρ args)
  | _, ρ, _, .index (n := n) a i => fun j =>
    if h : 0 < n then a.eval ρ (clampIndex n h (i.get ρ), j) else 0
  | _, ρ, _, .share v body => body.eval (v.eval ρ, ρ)
  | _, ρ, _, .loop n init step =>
    foldLoop n (fun M k => step.eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor _ :: _)))
      (init.eval ρ)

/-- What several expressions mean. -/
noncomputable def Exprs.eval : {Γ : Ctx} → Env Γ → {ss : List Shape} → Exprs Γ ss → Values ss
  | _, _, _, .nil => ()
  | _, ρ, _, .cons e es => (e.eval ρ, Exprs.eval ρ es)

end

/-- **The body of a program**: its results, after values computed once, which every result may
read. -/
inductive Body : Ctx → List Shape → Type
  /-- The results. -/
  | ret {Γ : Ctx} {outs : List Shape} (es : Exprs Γ outs) : Body Γ outs
  /-- `v`, computed once, as the innermost variable of the rest. -/
  | share {Γ : Ctx} {outs : List Shape} {t : Shape} (v : Expr Γ t) (b : Body (.tensor t :: Γ) outs) :
      Body Γ outs

/-- What a body means, its results. -/
noncomputable def Body.eval : {Γ : Ctx} → Env Γ → {outs : List Shape} → Body Γ outs → Values outs
  | _, ρ, _, .ret es => Exprs.eval ρ es
  | _, ρ, _, .share v b => b.eval (v.eval ρ, ρ)

/-- One expression, as a body with one result. -/
instance {Γ : Ctx} {s : Shape} : Coe (Expr Γ s) (Body Γ [s]) := ⟨fun e => .ret (.cons e .nil)⟩

/-! ## Renaming -/

/-- A renaming from the scope `Γ` to `Δ`: each variable of `Γ` as one of `Δ`, of the same kind. -/
abbrev Rename (Γ Δ : Ctx) : Type := ∀ {k : Kind}, Idx Γ k → Idx Δ k

/-- A renaming under one more variable, which it keeps. -/
def Rename.lift {Γ Δ : Ctx} {k : Kind} (f : Rename Γ Δ) : Rename (k :: Γ) (k :: Δ)
  | _, .here => .here
  | _, .there x => .there (f x)

mutual

/-- An expression with its variables renamed. -/
def Expr.rename {Γ Δ : Ctx} (f : Rename Γ Δ) : {s : Shape} → Expr Γ s → Expr Δ s
  | _, .var x => .var (f x)
  | _, .op o args => .op o (args.rename f)
  | _, .index a i => .index (a.rename f) (f i)
  | _, .share v body => .share (v.rename f) (body.rename (Rename.lift f))
  | _, .loop n init step => .loop n (init.rename f) (step.rename (Rename.lift (Rename.lift f)))

/-- Several expressions, renamed. -/
def Exprs.rename {Γ Δ : Ctx} (f : Rename Γ Δ) : {ss : List Shape} → Exprs Γ ss → Exprs Δ ss
  | _, .nil => .nil
  | _, .cons e es => .cons (e.rename f) (es.rename f)

end

/-- An expression in a scope with one more variable, which it does not read. -/
def Expr.weaken {Γ : Ctx} {k : Kind} {s : Shape} (e : Expr Γ s) : Expr (k :: Γ) s :=
  e.rename .there

/-- `f` sends each variable to one with the same value. -/
def Rename.Agrees {Γ Δ : Ctx} (f : Rename Γ Δ) (ρ : Env Γ) (ρ' : Env Δ) : Prop :=
  ∀ {k : Kind} (x : Idx Γ k), (f x).get ρ' = x.get ρ

theorem Rename.Agrees.lift {Γ Δ : Ctx} {k : Kind} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Rename.Agrees f ρ ρ') (v : k.Val) :
    Rename.Agrees (Rename.lift (k := k) f) ((v, ρ) : Env (k :: Γ)) (v, ρ') := by
  intro _ x
  cases x with
  | here => rfl
  | there x => exact h x

theorem Rename.Agrees.there {Γ : Ctx} {k : Kind} (ρ : Env Γ) (v : k.Val) :
    Rename.Agrees (Γ := Γ) (Δ := k :: Γ) .there ρ (v, ρ) := fun _ => rfl

mutual

/-- **A renamed expression means the same**, in an environment that agrees. -/
theorem Expr.eval_rename {Γ Δ : Ctx} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Rename.Agrees f ρ ρ') : {s : Shape} → (e : Expr Γ s) → (e.rename f).eval ρ' = e.eval ρ
  | _, .var x => h x
  | _, .op o args => by
    show o.meaning (Exprs.eval ρ' (args.rename f)) = o.meaning (Exprs.eval ρ args)
    rw [Exprs.eval_rename h args]
  | _, .index a i => by
    funext j
    show (if hn : 0 < _ then (a.rename f).eval ρ' (clampIndex _ hn ((f i).get ρ'), j) else 0) =
      (if hn : 0 < _ then a.eval ρ (clampIndex _ hn (i.get ρ), j) else 0)
    rw [Expr.eval_rename h a, h i]
  | _, .share v body => by
    show (body.rename (Rename.lift f)).eval ((v.rename f).eval ρ', ρ') = body.eval (v.eval ρ, ρ)
    rw [Expr.eval_rename h v, Expr.eval_rename (Rename.Agrees.lift h _) body]
  | _, .loop n init step => by
    show foldLoop n (fun M k => (step.rename (Rename.lift (Rename.lift f))).eval
        (((k : ℕ), M, ρ') : Env (.counter :: .tensor _ :: Δ))) ((init.rename f).eval ρ') =
      foldLoop n (fun M k => step.eval (((k : ℕ), M, ρ) : Env (.counter :: .tensor _ :: Γ)))
        (init.eval ρ)
    rw [Expr.eval_rename h init]
    congr 1
    funext M j
    exact Expr.eval_rename
      (Rename.Agrees.lift (k := Kind.counter) (Rename.Agrees.lift h M) (j : ℕ)) step

/-- Renamed expressions mean the same, in an environment that agrees. -/
theorem Exprs.eval_rename {Γ Δ : Ctx} {f : Rename Γ Δ} {ρ : Env Γ} {ρ' : Env Δ}
    (h : Rename.Agrees f ρ ρ') : {ss : List Shape} → (es : Exprs Γ ss) →
    Exprs.eval ρ' (es.rename f) = Exprs.eval ρ es
  | _, .nil => rfl
  | _, .cons e es => by
    show (_, _) = (_, _)
    rw [Expr.eval_rename h e, Exprs.eval_rename h es]

end

@[simp] theorem Expr.eval_weaken {Γ : Ctx} {k : Kind} {s : Shape} (e : Expr Γ s) (ρ : Env Γ)
    (v : k.Val) : (e.weaken (k := k)).eval ((v, ρ) : Env (k :: Γ)) = e.eval ρ :=
  Expr.eval_rename (Rename.Agrees.there ρ v) e

/-! ## Building expressions -/

namespace Expr

/-- An entrywise function of one tensor. -/
def un {Γ : Ctx} {s : Shape} (f : UnaryFn) (a : Expr Γ s) : Expr Γ s := .op (.unary f s) (.cons a .nil)

/-- An entrywise function of two tensors. -/
def bin {Γ : Ctx} {s : Shape} (f : BinaryFn) (a b : Expr Γ s) : Expr Γ s :=
  .op (.binary f s) (.cons a (.cons b .nil))

/-- Every entry the rational `q`. -/
def cst {Γ : Ctx} (s : Shape) (q : ℚ) : Expr Γ s := .op (.const s q) .nil

end Expr

end Axle
