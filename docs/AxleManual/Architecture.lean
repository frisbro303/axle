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

Axle is one small Lean library, organised in layers. Each directory builds only on the ones below
it, and everything that is assumed rather than proven sits in one directory, `Axle/Trusted/`.

```diagram (cssScale := "0.075")
col (gap := 22) [
  row (gap := 30) [box `fr "Front · axle% (planned)" user (minW := 185),
                   box `ep "Trusted · print modules, run" trusted (minW := 185)],
  box `te "Term · programs and their meaning" proven (minW := 400),
  row (gap := 30) [box `op "StableHLO · operations and meanings" proven (minW := 185),
                   box `eo "Trusted · each op's StableHLO" trusted (minW := 185)],
  box `sh "Tensor · shapes and exact values" math (minW := 400)]
```

Green layers are proven, amber ones are trusted, blue is what users write, and violet is plain
mathematics. Reading from the bottom up:

`Tensor` defines shapes, positions and exact values. A tensor's value is a real number at each
position, and values of rank zero, one and two are Mathlib's real numbers, vectors and matrices.

`StableHLO` is Axle's model of the operations XLA runs, each with its exact meaning in Mathlib's
terms. Beside it, `Trusted/EmitOp` gives the StableHLO each operation prints as. That the two agree
is the central assumption of Axle.

`Term` defines programs: one operation per step, each result a new variable, variables typed by
their position in scope, and loops over arrays. It also gives their meaning.

Beside it, `Trusted/EmitProgram` prints a `Term` as one StableHLO module, and `Trusted/PJRT`
runs it on XLA.

At the top, `axle%` (planned) reads your Mathlib definitions and builds `Term`s from them, with a
proof, checked by Lean, that each program computes the definition it was read from. It does not
need to be trusted, since a wrong program would make the proof fail.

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
  * `StableHLO/Meaning`
  * definition
*
  * StableHLO
  * `Backend.emitOp`
  * `Trusted/EmitOp`
  * trusted
:::

Most new functionality should not be a new operation at all, but a program built from existing
ones. A program needs no new trust. The guide on adding an operation walks through the rare case
where a new operation is needed.
