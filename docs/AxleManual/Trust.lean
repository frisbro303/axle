import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Trust" =>

%%%
tag := "trust"
number := false
%%%

A theorem about a program `f` on exact values says something about XLA's results through the
compiler's correctness proof, which Lean checks, and through assumptions about the world outside
Lean: that Axle's model of StableHLO means what StableHLO means, that the printed text is the
program, and that XLA computes it. This page lists them, says what is deliberately left out, and
explains how the build makes sure nothing else is assumed.

# What is assumed

Axle's {deftech}_trusted base_ is exactly the directory `Axle/Trusted/` and XLA itself. Everything
else is checked by Lean, relative to the trusted base. Each trusted file begins by stating what it
assumes.

:::table +header
*
  * What is assumed
  * Where
*
  * Each operation of the typed model is the StableHLO operation its docstring names, with the operands, attributes and types it describes.
  * `Axle/Trusted/StableHLO/`
*
  * Each operation's meaning (`Op.meaning`) is what the StableHLO specification says it computes, over the real numbers, and a loop of `n` steps is `n` steps of its body.
  * `Axle/Trusted/Semantics/`
*
  * A program prints as text that XLA reads as that program: each operation as the operation the model names, in order, reading the values its variables point to. A loop prints as one `stablehlo.while` whose `i32` counter runs `0, …, n - 1`, exact below $`2^{31}`. A float literal prints as the nearest float of its type.
  * `Axle/Trusted/Print.lean`
*
  * Tensors are row-major little-endian `f32` or `f64` values, as `Index.equivFin` lays them out. The C bridge hands them to the plugin and reads results back without changing them, and frees each buffer exactly once, when Lean no longer needs the tensor.
  * `Axle/Trusted/Runtime/`
*
  * The PJRT plugin and XLA compute each StableHLO operation as the specification says, in floating point, and the plugin implements the PJRT C API of the XLA commit pinned in `lakefile.lean`. By default the plugin is XLA's CPU plugin, built from that commit by Axle's Plugins workflow and published as a release with a build-provenance attestation; the build fetches it and the header and checks both by SHA-256.
  * external
:::

The model, its meaning and the printer are ordinary Lean definitions, checked by Lean like the rest
of Axle: what is assumed is only that they match StableHLO. Only the runtime may step outside
Lean's logic, to call into C.

What is not assumed: that a program compiles to the right StableHLO, and that the StableHLO is well
typed. `jit_computes` proves the first, and the typed model makes the second hold by
construction. `Tests.Ops` shows the exact text printed for every operation, for programs, loops and
shared values, so the printer can be reviewed against the StableHLO specification. The build fails
if that text changes.

# What is not covered

Axle does not analyse floating point. Theorems are about `f` on exact values, over the real numbers, and XLA
computes `f` in `f32` or `f64`, rounding the result of each operation. For most
programs the results are close to the meaning. For some, such as solving a nearly singular system
of equations, they are not, and nothing in Axle will tell you. Judging the effect of rounding is
left to you, as it is in JAX.

The last assumption also fails where floats have no counterpart of the exact meaning: division by
zero, square roots of negative numbers, and overflow. The guide on floats and other sharp bits explains these.

# The build checks the boundary

`lake build Tests.Trust` reads Lean's environment and fails if any declaration outside
`Axle/Trusted/Runtime/` depends on an axiom other than Lean's standard ones (`propext`, `Classical.choice`
and `Quot.sound`), or is itself an `axiom`, `opaque`, `unsafe`, `@[extern]` or
`@[implemented_by]`. A `sorry` or a `native_decide` anywhere shows up as an axiom. These are the
ways a Lean file can step outside what Lean checks. The test also checks that it catches each of
them. It needs no PJRT plugin.

`lake build Tests.Meaning` checks in the same way that the compiler's correctness theorem,
`jit_computes`, depends only on the standard axioms.

Finally, `lake env leanchecker Axle` replays every declaration of Axle through Lean's kernel, which
catches anything added to the environment without the kernel's check. The checks run on every
push.
