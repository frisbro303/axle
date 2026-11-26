import Axle.Program.Api
import Axle.Program.Batch

/-! # `vmap`: a program applied to each slice of a batch

`vmap f X` applies `f` to every slice `X[i]` along a new leading dimension, as one program (every
operation batched, so the whole batch is one XLA computation). `vmap_correct`: entry `(i, o)` of
its meaning is entry `o` of `meaning f` at `X[i]`. -/

namespace Axle

/-- The inputs of a program, batched. -/
def BRen.inputs (B : ℕ) : {ins : List Shape} →
    BRen B (Shape.kinds ins) (Shape.kinds (Shape.batch B ins))
  | _ :: _, _, .here => .here
  | _ :: _, _, .there v => .there (BRen.inputs B v)

theorem BRen.inputs_agrees (B : ℕ) : (ins : List Shape) → (X : Values (Shape.batch B ins)) →
    BRen.Agrees (BRen.inputs B (ins := ins)) (fun i => Env.ofValues (Values.slice B ins X i))
      (Env.ofValues X)
  | [], _ => ⟨(fun v => nomatch v), (fun v => nomatch v)⟩
  | s :: ins, (x, xs) => by
    have ih := BRen.inputs_agrees B ins xs
    refine ⟨fun v i o => ?_, fun v i => ?_⟩
    · cases v with
      | here => rfl
      | there v => exact ih.tensor v i o
    · cases v with
      | there v => exact ih.counter v i

/-- The batched program of a compiled program. -/
def batchFn {ins : List Shape} {out : Shape} (B : ℕ) (t : Term (Shape.kinds ins) [out]) :
    Term (Shape.kinds (Shape.batch B ins)) [B :: out] :=
  t.batch B (BRen.inputs B)

theorem batchFn_meaning {ins : List Shape} {out : Shape} (B : ℕ) (t : Term (Shape.kinds ins) [out])
    (X : Values (Shape.batch B ins)) (i : Fin B) (o : Index out) :
    ((batchFn B t).meaning (Env.ofValues X)).1 (i, o) =
      (t.meaning (Env.ofValues (Values.slice B ins X i))).1 o := by
  have := Term.batch_spec t (BRen.inputs B) (fun i => Env.ofValues (Values.slice B ins X i))
    (Env.ofValues X) (BRen.inputs_agrees B ins X) i
  exact congrFun (congrArg Prod.fst this) o

/-- **`f` on each slice of `X`** (along the leading dimension), as one batched program. -/
def vmap {B : ℕ} {s t : Shape} (f : Expr s → Expr t) (X : Expr (B :: s)) : Expr (B :: t) :=
  match compileFn f with
  | some u => .call (ins := [B :: s]) (batchFn B u) (.cons X .nil)
  | none => Expr.const (B :: t) 0

/-- **`f` on each pair of slices of `X` and `Y`.** -/
def vmap₂ {B : ℕ} {s₁ s₂ t : Shape} (f : Expr s₁ → Expr s₂ → Expr t) (X : Expr (B :: s₁))
    (Y : Expr (B :: s₂)) : Expr (B :: t) :=
  match compileFn f with
  | some u => .call (ins := [B :: s₁, B :: s₂]) (batchFn B u) (.cons X (.cons Y .nil))
  | none => Expr.const (B :: t) 0

/-- Slice `i` of a batched value. -/
def Value.slice {B : ℕ} {s : Shape} (X : Value (B :: s)) (i : Fin B) : Value s := fun o => X (i, o)

/-- **`vmap` is `f` on each slice.** For a program `f` (one that compiles, which `decide`
checks), entry `o` of slice `i` of `vmap f X` is entry `o` of `f (X[i])`. -/
theorem vmap_correct {B : ℕ} {s t : Shape} (f : Expr s → Expr t) (X : Value (B :: s)) (i : Fin B)
    (o : Index t) (h : (compileFn f).isSome = true := by decide) :
    meaning (ins := [B :: s]) (out := B :: t) (vmap f) (Values.single X) (i, o) =
      meaning (ins := [s]) (out := t) f (Values.single (X.slice i)) o := by
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp h
  have hf := compileFn_meaning f hu (Values.single (X.slice i))
  rw [show meaning (ins := [s]) (out := t) f (Values.single (X.slice i)) =
    (u.meaning (Env.ofValues (Values.single (X.slice i)))).1 from by rw [hf]; rfl]
  refine Eq.trans ?_ (batchFn_meaning B u (Values.single X) i o)
  show (vmap f (.arg (.input 0))).eval _ (i, o) = _
  simp only [vmap, hu]
  simp [Expr.eval, Exprs.eval, inputEnv, NEnv.set, Env.ofValues, Values.single]
  rfl

/-- **`vmap₂` is `f` on each pair of slices.** -/
theorem vmap₂_correct {B : ℕ} {s₁ s₂ t : Shape} (f : Expr s₁ → Expr s₂ → Expr t)
    (X : Value (B :: s₁)) (Y : Value (B :: s₂)) (i : Fin B) (o : Index t)
    (h : (compileFn f).isSome = true := by decide) :
    meaning (ins := [B :: s₁, B :: s₂]) (out := B :: t) (vmap₂ f) (X, Y, ()) (i, o) =
      meaning (ins := [s₁, s₂]) (out := t) f (X.slice i, Y.slice i, ()) o := by
  obtain ⟨u, hu⟩ := Option.isSome_iff_exists.mp h
  have hf := compileFn_meaning f hu (X.slice i, Y.slice i, ())
  rw [show meaning (ins := [s₁, s₂]) (out := t) f (X.slice i, Y.slice i, ()) =
    (u.meaning (Env.ofValues ((X.slice i, Y.slice i, ()) : Values [s₁, s₂]))).1 from by
      rw [hf]; rfl]
  refine Eq.trans ?_ (batchFn_meaning B u ((X, Y, ()) : Values [B :: s₁, B :: s₂]) i o)
  show (vmap₂ f (.arg (.input 0)) (.arg (.input 1))).eval _ (i, o) = _
  simp only [vmap₂, hu]
  simp [Expr.eval, Exprs.eval, inputEnv, NEnv.set, Env.ofValues]
  rfl

end Axle
