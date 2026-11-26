import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Gradients" =>

%%%
tag := "gradients"
%%%

{docstring Axle.grad}

`grad f` is itself a program: it runs on XLA and can be used inside other programs. Each
operation carries its derivative and a gradient program proven adjoint to it; reverse mode
combines them.

{docstring Axle.grad_correct}

Both side conditions are decidable:

```lean
def loss (x : Matrix 2 2) : Scalar := ((x.hadamard x).hadamard x).sum

example (A D : Value [2, 2]) :
    HasDerivAt (fun τ => meaning (ins := [[2, 2]]) (out := []) loss
        (Values.single fun i => A i + τ * D i) ())
      (∑ i, meaning (ins := [[2, 2]]) (out := [2, 2]) (grad loss) (Values.single A) i * D i) 0 :=
  grad_correct loss A D (.of_smoothEverywhere (by decide) A)
```

`jit (grad loss) A` returns `3 A ⊙ A`; for `A = [[1, 2], [3, 4]]`, `[[3, 12], [27, 48]]`.

Not yet differentiable: loops, `reshape`, `concat`, slices and XLA's factorizations.
`HasGradient f` is `false` for programs using them, and no gradient is claimed.
