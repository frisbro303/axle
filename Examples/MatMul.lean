import Axle

/-! Matrix algebra with `jit`: write a Lean function, run it on XLA, and state what it means with
Mathlib. -/

open Axle

def affine (a x b : Matrix 2 2) : Matrix 2 2 := a * x + b

/-- What `affine` means, as Mathlib matrices. -/
example (A X B : Value [2, 2]) :
    (meaning (ins := [[2, 2], [2, 2], [2, 2]]) (out := [2, 2]) affine (A, X, B, ())).toMatrix =
      A.toMatrix * X.toMatrix + B.toMatrix := by
  unfold meaning
  simp only [trace_fun, traceable_fun, traceable_expr, affine, eval_add, Value.toMatrix_add,
    toMatrix_eval_mul, eval_arg]
  rfl

def run : IO String := do
  let r ← jit affine (.fill 1) (.fill 2) (.fill 3)
  return s!"{repr r}  (expected all 7)"

#eval run
