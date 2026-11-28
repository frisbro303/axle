import VersoManual
import Axle
import AxleManual.Diagrams

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open AxleManual.Dia

#doc (Manual) "Architecture" =>

%%%
tag := "architecture"
%%%

Axle is one small Lean library, organised in layers. Each layer builds only on the ones below it,
and everything that is assumed rather than proven sits in one directory, `Axle/Trusted/`.

```diagram (cssScale := "0.075")
col (gap := 12) [
  box `fr "Front · axle% reads Mathlib definitions (planned)" user (minW := 520) (dashed := true),
  row (gap := 16) [
    col (gap := 12) [
      box `te "Term · programs and their meaning" proven (minW := 320),
      box `op "Op · operations and their meanings" proven (minW := 320),
      box `tn "Tensor · positions and exact values" math (minW := 320)],
    box `tr "Trusted\nlower to StableHLO,\nprint, run on XLA" trusted (minW := 184) (minH := 101)],
  box `sh "StableHLO · typed model of StableHLO programs" proven (minW := 520),
  legend (withExternal := false)]
```

Green layers are checked by Lean, amber ones are trusted, blue is what users write, and violet is
plain mathematics. Reading from the bottom up:

`StableHLO` is a typed model of StableHLO, the language XLA runs: its tensor types, its operations
and programs built from them. The types of an operation's operands and results are part of its
type, so every program that can be written in the model is a well-typed StableHLO program. It is
the foundation: it needs only Lean's core library, not even Mathlib.

`Tensor` defines positions and exact values for StableHLO's shapes. A tensor's value is a real
number at each position, and values of rank zero, one and two are Mathlib's real numbers, vectors
and matrices.

`Op` defines Axle's operations, each with its exact meaning in Mathlib's terms.

`Term` defines programs: one operation per step, each result a new variable, variables typed by
their position in scope, and loops over arrays. It also gives their meaning.

Beside these, `Trusted/Lower` lowers a `Term` to a typed StableHLO program, `Trusted/Print` prints
that as text, and `Trusted/PJRT` runs it on XLA. That each operation's lowering computes its meaning
is the central assumption of Axle.

At the top, `axle%` (planned) reads your Mathlib definitions and builds `Term`s from them, with a
proof, checked by Lean, that each program computes the definition it was read from. It does not
need to be trusted, since a wrong program would make the proof fail.

The build checks the layers: `lake build Tests.Architecture` fails if a module imports a layer it
may not, or if `StableHLO` imports anything beyond Lean's core library.

# One operation, two aspects

Each operation has two aspects, each given by one total `match` over the type `Op` of operations.
Adding a constructor to `Op` makes the build fail until the new operation has both.

:::table +header
*
  * Aspect
  * Definition
  * File
  * Status
*
  * Exact meaning
  * `Op.meaning`
  * `Op/Meaning`
  * definition
*
  * StableHLO
  * `Lower.op`
  * `Trusted/Lower`
  * trusted
:::

Most new functionality should not be a new operation at all, but a program built from existing
ones. A program needs no new trust. The guide on adding an operation walks through the rare case
where a new operation is needed.
