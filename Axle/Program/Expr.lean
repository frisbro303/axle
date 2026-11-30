import Axle.Program.Meaning

/-! # Expressions

The expression of a program (`Expr s`, for a result of shape `s`) over tensors of real numbers,
made of operations (`FOp`), entries of arrays at loop counters, shared values and loops. `@[jit]`
builds it from a Mathlib function. Its meaning (`Expr.eval`) is stated with Mathlib's own
operations. `Expr.compile` (`Axle/Program/Compile.lean`) turns it into a StableHLO program with the
same meaning, and that is proven once for all expressions. -/

namespace Axle

open StableHLO

/-- Names of inputs and of the variables `loop` and `share` introduce. -/
inductive Ident where
  /-- Input `i` of a program. -/
  | input (i : ℕ)
  /-- A variable bound by `loop` or `share`. -/
  | local (k : ℕ)
  deriving DecidableEq, Repr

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
  /-- For each position of the batch dimensions `b`, the contraction of the trailing dimensions `k`
  of the first tensor with the dimensions `k` after the batch of the second: matrix products,
  matrix–vector products and dot products, batched. -/
  | contract (b m k n : Shape) : FOp [b ++ (m ++ k), b ++ (k ++ n)] (b ++ (m ++ n))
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
  | _, _, .contract _ m k n, v => fun i =>
    let r := Index.snd (m ++ n) i
    sumIdx fun j : Index k =>
      v.1 (Index.append (m ++ k) (Index.fst (m ++ n) i) (Index.append k (Index.fst n r) j)) *
        v.2.1 (Index.append (k ++ n) (Index.fst (m ++ n) i) (Index.append n j (Index.snd n r)))
  | _, _, .transpose _ s t, v => fun i =>
    let r := Index.snd (t ++ s) i
    v.1 (Index.append (s ++ t) (Index.fst (t ++ s) i) (Index.append t (Index.snd s r) (Index.fst s r)))
  | _, _, .sum _ t, v => fun i => sumIdx fun j : Index t => v.1 (Index.append t i j)
  | _, _, .reshape s t h, v => fun i =>
    v.1 ((Index.equivFin s).symm (Fin.cast h.symm (Index.equivFin t i)))

mutual

/-- **Expressions**, the expression of a program for a tensor of shape `s`. -/
inductive Expr : Shape → Type
  /-- A named value: an input, or a variable of `loop` or `share`. -/
  | arg {s : Shape} (n : Ident) : Expr s
  /-- An operation applied to tensors. -/
  | op {ins : List Shape} {s : Shape} (o : FOp ins s) (args : Exprs ins) : Expr s
  /-- Entry `i` of the array `a`, where `i` names a loop counter (clamped to the array). -/
  | index {n : ℕ} {s : Shape} (a : Expr (n :: s)) (i : Ident) : Expr s
  /-- `v`, computed once and named `b` in `body`. -/
  | share {s t : Shape} (b : Ident) (v : Expr t) (body : Expr s) : Expr s
  /-- From `init`, `n` steps of `step`, in which `x` names both the counter and the state. -/
  | loop {s : Shape} (n : ℕ) (x : Ident) (init step : Expr s) : Expr s

/-- Several expressions. -/
inductive Exprs : List Shape → Type
  /-- None. -/
  | nil : Exprs []
  /-- One more, `e`, in front of `es`. -/
  | cons {s : Shape} {ss : List Shape} (e : Expr s) (es : Exprs ss) : Exprs (s :: ss)

end

/-- Values for names: tensors (at every shape) and loop counters. -/
structure NEnv where
  /-- The value of each name, at each shape. -/
  val : (s : Shape) → Ident → Value s
  /-- The value of each name as a loop counter. -/
  ctr : Ident → ℕ

instance : Inhabited NEnv := ⟨⟨fun _ _ _ => 0, fun _ => 0⟩⟩

/-- `ρ` with `x : s` set to `v`. -/
noncomputable def NEnv.set (ρ : NEnv) (s : Shape) (x : Ident) (v : Value s) : NEnv where
  val t n := if h : t = s ∧ n = x then h.1 ▸ v else ρ.val t n
  ctr := ρ.ctr

/-- `ρ` with counter `x` set to `k`. -/
def NEnv.setCtr (ρ : NEnv) (x : Ident) (k : ℕ) : NEnv where
  val := ρ.val
  ctr n := if n = x then k else ρ.ctr n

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

/-- **What an expression means**, with its names given values by `ρ`. -/
noncomputable def Expr.eval (ρ : NEnv) : {s : Shape} → Expr s → Value s
  | s, .arg n => ρ.val s n
  | _, .op o args => o.meaning (Exprs.eval ρ args)
  | _, .index (n := n) a i => fun j =>
    if h : 0 < n then a.eval ρ (clampIndex n h (ρ.ctr i), j) else 0
  | _, .share (t := t) b v body => body.eval (ρ.set t b (v.eval ρ))
  | s, .loop n x init step =>
    foldLoop n (fun M k => step.eval ((ρ.setCtr x k).set s x M)) (init.eval ρ)

/-- What several expressions mean. -/
noncomputable def Exprs.eval (ρ : NEnv) : {ss : List Shape} → Exprs ss → Values ss
  | _, .nil => ()
  | _, .cons e es => (e.eval ρ, Exprs.eval ρ es)

end

/-! ## Building expressions -/

namespace Expr

/-- An entrywise function of one tensor. -/
def un {s : Shape} (f : UnaryFn) (a : Expr s) : Expr s := .op (.unary f s) (.cons a .nil)

/-- An entrywise function of two tensors. -/
def bin {s : Shape} (f : BinaryFn) (a b : Expr s) : Expr s :=
  .op (.binary f s) (.cons a (.cons b .nil))

/-- Every entry the rational `q`. -/
def cst (s : Shape) (q : ℚ) : Expr s := .op (.const s q) .nil

end Expr

end Axle
