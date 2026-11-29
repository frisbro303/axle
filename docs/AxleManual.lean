import VersoManual
import Axle
import AxleManual.GettingStarted
import AxleManual.HowItWorks
import AxleManual.Guides
import AxleManual.Reference
import AxleManual.Contributing
import AxleManual.Performance

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Axle: Fast Verified Numerics" =>

%%%
shortTitle := "Axle"
%%%

In Axle, numerical programs are ordinary Lean definitions that are also the mathematics they
compute, and they run fast on OpenXLA, the compiler behind JAX. A program is written once, as in
JAX, generic in how its arrays are represented:

```
def defect {A} [ArrayOps A] (X : A [4, 3]) : A [] :=
  share (matmul (transpose X) X - eye 3) fun G =>
    sum (G * G)

#eval jit defect X

theorem defect_formula (X : Value [4, 3]) :
    (defect X).toReal = ∑ i, ∑ j,
      ((X.toMatrixᵀ * X.toMatrix - 1 :
        Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2 := by
  simp [defect, Index.sum_matrix, sq]
```

On exact values (`Value`), `defect` is the mathematics: a function of real matrices, about which you
prove things with Mathlib, as usual. `jit defect` runs the same definition on XLA. You need no theorem
to run a program, and none to connect it to what runs: the compiler from programs to StableHLO is
proven correct, once, for all programs, and Lean checks that proof. What remains trusted is small:
printing StableHLO as text, and XLA itself.

Axle's source is at [github.com/frisbro303/axle](https://github.com/frisbro303/axle).

*Status: under development.* The core works: a typed model of StableHLO with an exact meaning,
programs with loops and sharing, the proven compiler, simp lemmas that turn programs into Mathlib's
terms, and `jit` running on XLA in `f32` and `f64`. Automatic differentiation and batching
(`grad`, `vmap`) come next. All Lean examples in this manual are checked against Axle when the
manual is built, so they cannot drift out of date.

*How this manual is organised.* *Getting started* installs Axle and follows one program from Lean to
a theorem and to XLA. *How Axle works* explains the layers, the operations, how a program is
compiled and why that is correct, and what is trusted. *Guides* cover writing programs and proving
things about them, adding an operation, and the library's sharp edges. *Performance* compares Axle
with NumPy and JAX. *Contributing* says what a change must satisfy. *Reference* lists the API with each definition's documentation.

*Acknowledgements.* Axle stands on the shoulders of
[SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for scientific computing in
Lean 4. SciLean showed that Lean can be a language for numerical computing, not only for proofs:
that numerical code can be written as ordinary Lean definitions, and that Lean's own machinery,
`simp` above all, can turn mathematical specifications into programs that run. Axle's approach
owes a great deal to that work and to the community around it. Axle runs on OpenXLA and, like JAX,
reaches hardware through PJRT; its default CPU plugin is prebuilt by
[zml/pjrt-artifacts](https://github.com/zml/pjrt-artifacts).

*Conventions.* Examples that run programs on XLA are shown but not run, because building the manual
does not require a PJRT plugin. A *shape* is a list of dimensions, such as `[4, 3]` for a matrix
with four rows and three columns.

{include 0 AxleManual.GettingStarted}

{include 0 AxleManual.HowItWorks}

{include 0 AxleManual.Guides}

{include 0 AxleManual.Performance}

{include 0 AxleManual.Contributing}

{include 0 AxleManual.Reference}
