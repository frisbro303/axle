import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "What a program means" =>

%%%
tag := "meaning"
%%%

{docstring Axle.meaning}

`meaning f` is an ordinary Mathlib function of real tensors. For matrices, `Value.toMatrix`
turns it into a Mathlib `Matrix`, and the lemmas in `Axle.Program.Lemmas` turn the program
into matrix algebra:

```lean
def affine' (a x b : Matrix 2 2) : Matrix 2 2 := a * x + b

example (A X B : Value [2, 2]) :
    (meaning (ins := [[2, 2], [2, 2], [2, 2]]) (out := [2, 2]) affine' (A, X, B, ())).toMatrix =
      A.toMatrix * X.toMatrix + B.toMatrix := by
  unfold meaning
  simp only [trace_fun, traceable_fun, traceable_expr, affine', eval_add, Value.toMatrix_add,
    toMatrix_eval_mul, eval_arg]
  rfl
```

A loop means iteration, so facts about loops are proven by induction on the number of steps.

# What runs is what you wrote

{docstring Axle.compileFn_meaning}

A program is compiled to a `Term`: every intermediate value is one operation applied to
earlier values, and variables are typed positions, so a program cannot refer to a value out of
scope. Each step prints as one StableHLO line, and a loop as one `stablehlo.while`.

A `Term Γ r` is one of: `ret xs`, returning variables `xs`; `op o ι xs body`, applying operation
`o` to variables `xs` and continuing with `body`, which sees the results; or
`loop n down init step body`, running `step` `n` times from `init` (its counter running up, or
down when `down`) and continuing with `body` on the final state.
