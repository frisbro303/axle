import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open scoped Matrix

#doc (Manual) "Loops" =>

%%%
tag := "loops"
%%%

Mathlib writes repetition in two ways, and Axle compiles both to one XLA loop, however many steps
it takes.

`f^[n] x` applies `f` to `x` `n` times. A thousand steps of Euler's method for $`x' = Mx`:

```lean
@[jit] def euler (M : ℝ^[2, 2]) (x₀ : ℝ^[2]) :
    ℝ^[2] :=
  (fun (x : ℝ^[2]) =>
    x + (0.01 : ℝ) • (M * x))^[1000] x₀
```

`Fin.foldl n step x₀` also passes the step its number `i`, which can read entry `i` of an array:
here, row `i` of a matrix.

```lean
@[jit] def rowSum (X : ℝ^[3, 2]) : ℝ^[2] :=
  Fin.foldl 3 (fun x i => x + X i) 0
```

Mathlib's lemmas about `Fin.foldl` and `Function.iterate` apply to these functions:

```lean
theorem rowSum_eq (X : ℝ^[3, 2]) :
    rowSum X = X 0 + X 1 + X 2 := by
  simp [rowSum, Fin.foldl_succ_last]
```

The number of steps must be a number, and an array read at the step number must have one entry
per step, so that the read never goes past its end.
