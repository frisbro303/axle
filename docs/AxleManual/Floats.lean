import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Floating point" =>

%%%
tag := "floats"
%%%

Each operation comes with a rounding rule: the set of `Float32` results XLA may return for it,
assuming the standard model (each `+`, `×`, `/`, `√` exact up to a relative error
`u = 2⁻²⁴`) and nothing about summation order. A program's possible results follow from its
operations'.

`Term.Allowed u ρ t R` says `R` is a result the hardware may return for `t`: each step's results
are allowed by its operation's rounding rule, applied to allowed results of earlier steps, and a
loop's are those of its steps in turn.

# A priori bounds

{docstring Axle.Term.bound}

{docstring Axle.Term.error}

These bounds compound through every step, so they suit short programs. For long computations —
and for factorizations, whose floats depend on XLA's algorithm — Axle checks the result instead.

# Certificates

A check is a short program of additions, products, contractions and data movement, such as
`Q R - A`. Run on the floats XLA returned, together with its *majorant* (the same program on
absolute values, with subtractions turned into additions), it bounds its own exact value:

{docstring Axle.Term.certify}

The constant depends only on the check's shapes, never on the algorithm that produced its
inputs, so the guarantee does not degrade through loops or compositions.

{docstring Axle.check_certify}
