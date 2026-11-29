import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Architecture" =>

%%%
tag := "architecture"
%%%

Axle is one small Lean library, organised in layers. Each layer builds only on the ones below it.
Everything that must match the world outside Lean, and so is reviewed rather than proven, sits in
one directory, `Axle/Trusted/`.

![Axle's layers: Trace builds on Semantics and Runtime; Semantics on Tensor; Runtime on Tensor and Print; Tensor and Print on the StableHLO model](../../diagrams/architecture.svg)

Each arrow points from a layer to one it builds on. The amber layers are the trusted base: they
must match StableHLO and XLA, and are reviewed against the StableHLO specification. Blue is what
you write, together with the compiler and its proof, and violet is plain mathematics. Reading from
the bottom up:

`StableHLO` is a typed model of StableHLO, the language XLA runs: tensor types, operations and
programs. The types of an operation's operands and result are part of its type, so every program
that can be written in the model is well-typed StableHLO. It is the foundation: it needs only Lean's
core library, not even Mathlib.

`Tensor` defines positions and exact values for StableHLO's shapes. A tensor's value is a real
number at each position, and values of rank zero, one and two are Mathlib's real numbers, vectors
and matrices.

`Semantics` gives every StableHLO program its exact meaning: floats are real numbers, each
operation computes its result exactly, and a loop is a `Fin.foldl`. `Print` writes a program as
StableHLO text, and `Runtime` runs that text on XLA through PJRT.

These four are trusted, but not in the same way. The model, its meaning and the printer are
ordinary Lean definitions: Lean checks them, and they may not use `sorry`, axioms or any other
escape. What cannot be checked in Lean is that they match StableHLO, so they are reviewed against
its specification. Only the runtime, which calls into C, may step outside Lean's logic. No trusted
layer depends on `Trace`, so nothing trusted depends on the compiler or on user programs.

At the top, `Trace` is what you write programs with: `ArrayOps`, the operations programs are
generic in, with two instances. `Value` gives a program its exact meaning, and `simp` lemmas turn
that into Mathlib's terms. `Tracer` records the operations a program performs, which the compiler
turns into StableHLO, with its correctness proof. `jit` runs the result.

The build checks the layers: `lake build Tests.Architecture` fails if a module imports a layer it
may not, or if the model or the printer imports anything beyond Lean's core library.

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
