import VersoManual
import Axle
import AxleManual.Diagrams
import AxleManual.GettingStarted
import AxleManual.HowItWorks
import AxleManual.Guides
import AxleManual.Reference

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open AxleManual.Dia

#doc (Manual) "Axle: Mathlib definitions, compiled to StableHLO" =>

%%%
shortTitle := "Axle"
%%%

Axle is a Lean 4 library for writing numerical algorithms as ordinary Mathlib definitions and
running them fast on OpenXLA, the compiler behind JAX. The definition is both the mathematics and
the program:

```
def defect (X : Matrix (Fin 4) (Fin 3) ℝ) : ℝ :=
  ∑ i, ∑ j, ((Xᵀ * X - 1 : Matrix (Fin 3) (Fin 3) ℝ) i j) ^ 2

def defectXLA := axle% defect
#eval defectXLA.run X
```

You need no theorem to run a program. If you want to prove something about it, you prove it about
`defect`, with Mathlib, as usual, and the theorem applies to what runs. When Axle compiles a
definition, it also proves that the StableHLO program it produces computes that definition, and
Lean checks the proof. You never see or write that proof.

*Status: under development.* `axle%` does not exist yet; the repository's `README.md` lists the
order of work. What exists today is the core that `axle%` will build on: a
typed model of StableHLO, the operations programs are made of, programs and their meaning, and
lowering programs to StableHLO and running them on XLA. This manual describes Axle as designed. Examples that use `axle%` are
shown but not checked until it exists. All other Lean examples are checked against Axle when the
manual is built, so they cannot drift out of date.

*How this manual is organised.* *Getting started* installs Axle and follows one definition from
Mathlib to XLA. *How Axle works* explains how a definition becomes a program, why it computes the
definition, and what is trusted. *Guides* cover writing definitions Axle can compile, adding an
operation, and the library's sharp edges. *Reference* lists the API with each definition's
documentation.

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

{include 0 AxleManual.Reference}
