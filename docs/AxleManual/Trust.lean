import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Trust" =>

%%%
tag := "trust"
%%%

A theorem about your definition says something about XLA's results through the proof `axle%`
generates, which Lean checks, and through assumptions about the world outside Lean: what StableHLO means, and that XLA implements it. This chapter lists
them, says what is deliberately left out, and explains how the build makes sure nothing else is
assumed.

# What is assumed

Axle's {deftech}_trusted base_ is exactly the directory `Axle/Trusted/`, the C bridge `c/`, and
XLA itself. Everything else is checked by Lean. Each trusted file begins by stating what it
assumes.

:::table +header
*
  * What is assumed
  * Where
*
  * Each operation prints as StableHLO that computes its meaning, in `Float32` arithmetic: one StableHLO operation, or for `identity`, `scale` and `sum` a short sequence. Rational literals are rounded to the nearest `Float32`.
  * `Axle/Trusted/EmitOp.lean`
*
  * A program prints as its steps in order, a loop as one `stablehlo.while`, and step `k` of a loop reads entry `k` of its arrays. Loop counters are `i32`, exact below $`2^{31}`.
  * `Axle/Trusted/EmitProgram.lean`
*
  * Host tensors are row-major little-endian `Float32` bytes, and two foreign functions read an entry and run a module.
  * `Axle/Trusted/PJRT.lean`
*
  * The C bridge passes buffers to and from the plugin unchanged.
  * `c/axle_pjrt.c`
*
  * The PJRT plugin and XLA implement StableHLO's semantics in `f32`, and the plugin implements the PJRT C API of the XLA commit pinned in `lakefile.lean`. By default the plugin is XLA's CPU plugin as prebuilt by zml/pjrt-artifacts; the build fetches it and the header and checks both by SHA-256.
  * external
:::

The central assumption is the first. Each operation's StableHLO is short, and `Tests.Ops` shows the
exact text printed for every operation, for a program and for a loop, so it can be reviewed against
the StableHLO specification. The build fails if that text changes.

# What is not covered

Axle does not analyse floating point. Theorems are about your definition, over the real numbers, and XLA computes it in `Float32`, rounding the result of each operation. For most
programs the results are close to the meaning. For some, such as solving a nearly singular system
of equations, they are not, and nothing in Axle will tell you. Judging the effect of rounding is
left to you, as it is in JAX.

The first assumption also fails where `Float32` has no counterpart of the exact meaning: division
by zero, square roots of negative numbers, and overflow. The chapter on sharp bits explains these.

# The build checks the boundary

`lake build Tests.Trust` fails if any file outside `Axle/Trusted/` contains `axiom`, `sorry`,
`opaque`, `unsafe`, `@[extern]`, `implemented_by` or `native_decide`, which are the ways a Lean file
can step outside what Lean checks. It needs no PJRT plugin.

Once `axle%` exists, a second check will return: that the proofs it generates depend only on
Lean's standard axioms, `propext`, `Classical.choice` and `Quot.sound`.
