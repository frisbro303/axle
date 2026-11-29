import VersoManual
import Axle
import AxleBook.Arrays

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open scoped Matrix

#doc (Manual) "Gradients" =>

%%%
tag := "gradients"
%%%

`∇ f x` is the gradient of `f : ℝ^[n] → ℝ` at `x`: the vector of its derivatives along each
coordinate, defined from Mathlib's derivative. In a function declared with `@[jit]`, Axle computes
it by reverse-mode differentiation, as JAX's `grad` does, and proves that the result is Mathlib's
gradient.

The gradient of the loss in the weights, with the data held fixed:

```lean
@[jit] def dloss (X : ℝ^[3, 2]) (w : ℝ^[2])
    (y : ℝ^[3]) : ℝ^[2] :=
  ∇ (fun w => loss X w y) w
```

and a step of gradient descent:

```lean
@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2])
    (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w
```

# Where a gradient may not exist

Reverse-mode differentiation is correct where every operation of the function has a derivative.
`|x|` has none at `0`, `Real.sqrt x` none at `0`, and `x / y` none where `y` is `0`, so Axle does
not differentiate functions that use them, except division by a nonzero constant. It also does not
differentiate through loops yet. Instead of computing something it cannot prove, it says why:

```
@[jit] def dabs (x : ℝ^[3]) : ℝ^[3] :=
  ∇ (fun x => ∑ i, |x i|) x
```

```
Axle can differentiate only functions without `|·|`, `Real.sqrt`,
division by a non-constant, or loops:
  ∇ (fun x => ∑ i, |x i|) x
```
