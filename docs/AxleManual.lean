import VersoManual
import Axle
import AxleManual.Diagrams
import AxleManual.Architecture
import AxleManual.Programs
import AxleManual.Meaning
import AxleManual.Floats
import AxleManual.LinearAlgebra
import AxleManual.Gradients
import AxleManual.Trust

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open AxleManual.Dia

#doc (Manual) "Axle: verified tensor programs for OpenXLA" =>

%%%
shortTitle := "Axle"
%%%

Axle is a Lean 4 library for writing tensor programs with ordinary matrix algebra, proving what
they compute with Mathlib, and running them fast on OpenXLA (any PJRT plugin: XLA's CPU plugin, a
GPU plugin, Apple's Metal plugin).

```lean
def sumSq (x : Matrix 3 4) : Scalar := (x.hadamard x).sum   -- Σ xᵢⱼ²
```

`jit (grad sumSq) A` runs on XLA and returns `2A`; `grad_correct` proves that what it computes is
the gradient of `meaning sumSq`, an ordinary Mathlib function of real matrices.

# The pipeline

A program goes through four stages before it runs. Each is a plain Lean definition; only the
printing of each operation as StableHLO, the C bridge and XLA itself are trusted.

```diagram (cssScale := "0.075")
row [box `f "f : Matrix 3 4 → Scalar" user (mono := true),
     box `e "Expr" proven (mono := true),
     box `t "Term" proven (mono := true),
     box `h "StableHLO text" trusted,
     box `x "XLA via PJRT" external,
     box `r "Float32 results" external]
|> arrows [(`f, `e, "trace"), (`e, `t, "compile"), (`t, `h, "emit"), (`h, `x, "run"), (`x, `r, "")]
```

```diagram (cssScale := "0.075")
legend
```

* *Tracing* applies `f` to symbolic inputs: every `+`, `*`, `transpose`, … builds a node of an
  expression tree (`Expr`).
* *Compiling* turns the tree into a `Term`: one operation per step, every intermediate value a
  typed variable in scope.
* *Emitting* prints each step as one StableHLO line (a loop as one `stablehlo.while`).
* *Running* hands the text to the PJRT plugin (compiled once, cached), uploads the inputs and
  downloads the results.

# Three worlds, and the theorems between them

There is one notion of what a program means — a Mathlib function of real tensors — and every
guarantee is stated relative to it.

```diagram (cssScale := "0.075")
col [
  row [group "Lean" (col [box `f "f" user (mono := true), box `gf "grad f" user (mono := true)]),
       group "exact mathematics (ℝ)" (col [box `mf "meaning f" math (mono := true),
         box `mt "Term.meaning t" math (mono := true), box `d "derivative of meaning f" math])],
  row [group "what the hardware returns (Float32)"
        (row [box `c "results allowed by\nthe rounding rules" external,
              box `xla "XLA's factorizations\n(anything at all)" external])]]
|> arrows [(`f, `mf, "meaning"), (`mt, `mf, "compileFn_meaning: equal"),
           (`gf, `d, "grad_correct"), (`c, `mt, "Term.error: within bound"),
           (`xla, `mt, "certify: residual bounded")]
```

: What runs is what you wrote

  `compileFn_meaning`: the program printed as StableHLO means `meaning f`.

: Floating point, a priori

  `Term.error`: every `Float32` result of a loop-free program is within a computable bound of
  its meaning, whatever order XLA sums in.

: Floating point, checked afterwards

  `Term.certify`: a short check such as `QR - A`, run on the floats XLA returned, bounds the exact
  value of the check by quantities computed alongside it. This is how XLA's own fast
  factorizations are guaranteed, without trusting how they were computed.

: Gradients

  `grad_correct`: the program built by `grad` computes the derivative.

: Batching

  `vmap_correct`: slice `i` of `vmap f X` is `f` applied to slice `i` of `X`.

The main theorems use only Lean's standard axioms (`propext`, `Classical.choice`, `Quot.sound`).

# How to read this manual

Every Lean example and every diagram below is checked or rendered from Lean when this manual is
built, and every API entry is the docstring in the source.

* To *use* Axle: Writing and running programs, Gradients, Linear algebra.
* To understand *the proofs*: Tensors and operations, What a program means, Floating point,
  Certificates, Gradients.
* To *extend* Axle: Architecture, Tensors and operations, Trust and extending, Backend.

Notation: a shape is a list of dimensions `[d₀, d₁, …]`; $`u = 2^{-24}` is the unit roundoff of
`Float32`; $`\gamma_n = nu/(1-nu)`; $`\langle a, b\rangle = \sum_i a_i b_i` is the entrywise inner
product; a dot ($`\dot x`) is a tangent (a change of `x`) and a bar ($`\bar x`) a cotangent (a
gradient with respect to `x`).

{include 0 AxleManual.Architecture}


{include 0 AxleManual.Programs}

{include 0 AxleManual.Meaning}

{include 0 AxleManual.Floats}


{include 0 AxleManual.LinearAlgebra}

{include 0 AxleManual.Gradients}



{include 0 AxleManual.Trust}
