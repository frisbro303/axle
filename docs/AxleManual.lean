import VersoManual
import Axle
import AxleManual.GettingStarted
import AxleManual.Guides
import AxleManual.Concepts
import AxleManual.Performance
import AxleManual.Contributing
import AxleManual.Reference

open Verso.Genre Manual

#doc (Manual) "Axle: Fast Verified Numerics" =>

%%%
shortTitle := "Axle"
%%%

Axle is a Lean 4 library for numerical programs. You write a program once, as an ordinary Lean
definition:

```
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G =>
    sum (G * G)
```

`jit defect` runs it on OpenXLA, the compiler behind JAX. The same definition is also the
mathematics it computes, so you can prove things about it with Mathlib:

```
theorem defect_formula (X : Value [4, 3]) :
    (defect X).toReal = ∑ i, ∑ j,
      ((X.toMatrixᵀ * X.toMatrix - 1 :
        Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2 := by
  simp [defect, Index.sum_matrix, sq]
```

Such a theorem is about what XLA runs: the compiler is proven correct, so nothing connects your
proof to the running program but Lean's checking and a small, reviewed trusted base. Proofs are
optional; programs run without them.

* *New to Axle?* Install it and follow the quickstart.
* *Writing programs?* The guides cover the operations, loops, running and proving.
* *Wondering why to believe it?* The concepts explain how compilation keeps what a program
  computes, and exactly what is trusted.
* *Looking something up?* The reference lists every definition you use.

Axle is under development: there is no automatic differentiation or batching yet. Its source is at
[github.com/frisbro303/axle](https://github.com/frisbro303/axle). The examples in the quickstart and
the guides are checked against it when this manual is built.

*Acknowledgements.* Axle stands on the shoulders of
[SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for scientific computing in
Lean 4, which showed that numerical code can be written as ordinary Lean definitions and that
Lean's own machinery, `simp` above all, can work with it. Axle runs on OpenXLA and, like JAX,
reaches hardware through PJRT.

{include 0 AxleManual.GettingStarted}

{include 0 AxleManual.Guides}

{include 0 AxleManual.Concepts}

{include 0 AxleManual.Performance}

{include 0 AxleManual.Contributing}

{include 0 AxleManual.Reference}
