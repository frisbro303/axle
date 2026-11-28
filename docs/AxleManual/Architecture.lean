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
col (gap := 30) [
  box `tr "Trace · programs, on exact values and traced, the proven compiler, jit" user (minW := 520),
  row (gap := 40) [
    col (gap := 30) [
      box `se "Semantics · the exact meaning of StableHLO" proven (minW := 310),
      box `tn "Tensor · positions and exact values" math (minW := 310)],
    box `ru "Trusted\nprint StableHLO,\nrun on XLA" trusted (minW := 170) (minH := 82)],
  box `sh "StableHLO · typed model of StableHLO programs" proven (minW := 520),
  legend (withExternal := false)]
|> arrows [(`tr, `se, ""), (`tr, `ru, ""), (`se, `tn, ""), (`tn, `sh, ""),
           (`ru, `tn, ""), (`ru, `sh, "")]
```

Each arrow points to a layer that another builds on. Green layers are checked by Lean, amber is
trusted, blue is what users write, and violet is plain mathematics. Reading from the bottom up:

`StableHLO` is a typed model of StableHLO, the language XLA runs: tensor types, operations and
programs. The types of an operation's operands and result are part of its type, so every program
that can be written in the model is well-typed StableHLO. It is the foundation: it needs only Lean's
core library, not even Mathlib.

`Tensor` defines positions and exact values for StableHLO's shapes. A tensor's value is a real
number at each position, and values of rank zero, one and two are Mathlib's real numbers, vectors
and matrices.

`Semantics` gives every StableHLO program its exact meaning: floats are real numbers, each
operation computes its result exactly, and a loop is a `Fin.foldl`. This is a definition, not an
assumption.

Beside these, `Trusted` prints StableHLO programs as text and runs them on XLA through PJRT. It
imports neither the meaning nor the compiler, so what is trusted cannot depend on them.

At the top, `Trace` is what you write programs with: `ArrayOps`, the operations programs are
generic in, with two instances. `Value` gives a program its exact meaning, and `simp` lemmas turn
that into Mathlib's terms. `Tracer` records the operations a program performs, which the compiler
turns into StableHLO, with its correctness proof. `jit` runs the result.

The build checks the layers: `lake build Tests.Architecture` fails if a module imports a layer it
may not, or if `StableHLO` imports anything beyond Lean's core library.

# One operation, three aspects

Each operation of traced programs (`FOp`) has three aspects, each given by one total `match`, so
adding a constructor makes the build fail until the new operation has all three.

:::table +header
*
  * Aspect
  * Definition
  * File
  * Status
*
  * Exact meaning
  * `FOp.meaning`
  * `Trace/Expr`
  * definition
*
  * StableHLO
  * `FOp.emit`
  * `Trace/Compile`
  * definition
*
  * Correctness
  * `FOp.emit_spec`
  * `Trace/Correct`
  * theorem
:::

The StableHLO an operation compiles to is not trusted: `FOp.emit_spec` proves that it computes the
operation's meaning. What is trusted is that each StableHLO operation prints as text XLA reads as
that operation. Most new functionality should not be a new operation at all, but a program built
from existing ones, which needs no new proof. The guide on adding an operation walks through the
rare case where one is needed.
