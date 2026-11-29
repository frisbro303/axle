import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open scoped Matrix

#doc (Manual) "How Axle keeps its promise" =>

%%%
tag := "meaning"
number := false
%%%

This page explains how Axle knows that what XLA runs is your program. You do not need any of it
to write, run or prove things about programs; it is the reasoning behind the guarantee.

# The idea: every step computes the same function

Between your definition and XLA, a program changes form several times. It is traced into a list of
the operations it performs, compiled into Axle's typed model of StableHLO, printed as StableHLO
text, and finally compiled and run by XLA. Each form is a different kind of object, so they cannot
be compared directly. What can be compared is what they compute.

So each form is given a *meaning*: the function it computes, on exact real tensors. Your program's
meaning is simply the program itself on exact values (`A := Value`), an ordinary Lean function. The
guarantee is that every step keeps the meaning the same, which compiler writers call *preserving
meaning*. If each step computes the same function as the one before, XLA computes the function you
wrote.

![Each form of the program computes the same function](diagrams/lowering.svg)

How each step is known to keep the meaning:

* *Tracing* records the operations your program performs. That the traced program computes your
  program holds by `rfl`: tracing and exact values give every operation literally the same meaning.
  `jit` checks this for each program it runs, so you never write it.
* *Compiling* turns the traced program into the typed StableHLO model. That it keeps the meaning is
  a theorem, proven once for all programs, and checked by Lean.
* *Printing and running* are trusted: that the text is the typed program, and that XLA computes
  each StableHLO operation as specified, up to rounding. The page on trust lists exactly what is
  assumed.

Together they make `jit_computes`: what `jit f` runs computes `f` on exact values. Any theorem you
prove about `f` on exact values is therefore a theorem about what XLA computes, up to rounding.

The rest of this page looks at each step in turn.

# Tracing

A program is generic in `ArrayOps`. At `A := Tracer`, a tensor is an expression (`Expr s`): a tree
of operations whose leaves are the inputs, and running the program on traced inputs `x₀, x₁, …`
builds the expression it computes, as JAX's tracing does. For

```lean
def affine {A} [ArrayOps A] (M : A [2, 2]) (x b : A [2]) :
    A [2] :=
  mulVec M x + b
```

the traced program is `mulVec x₀ x₁ + x₂`. A loop is one node, whose step is traced once with a
symbolic counter and state, so its size does not grow with the number of steps. `share` binds a
value to a name, so that it is computed once.

# What a traced program means

Every traced program has a {tech}[meaning], `Expr.eval`, built from the meaning of each operation.
`meaning f` is the meaning of `f`'s trace, as a function of its inputs' values. It is the program
itself on exact values, by definition, so Lean checks it with `rfl`:

```lean
example (M : Value [2, 2]) (x b : Value [2]) :
    meaning (affine (A := Tracer)) M x b =
      affine M x b := rfl
```

This holds for every program, but not as one theorem: it is a fact about each program that Lean
checks by computing. `Value` and `Expr.eval` give every operation literally the same meaning, and a
loop the same `Fin.foldl`, in a form that Lean compares step against step rather than unrolling.
A program for which it holds is `Faithful`, and `jit` checks this, by `rfl`, for each program it
runs:

```lean
example : Faithful @affine := ⟨_, rfl, HEq.rfl⟩
```

# Compiling

`Expr.compile` turns a traced program into a program of Axle's typed model of StableHLO,
`StableHLO.Prog`, computing in `f32` or `f64`. Each operation becomes one StableHLO operation or a
few, each name a variable in scope, and a loop a StableHLO loop. The model's types record the type
of every operand and result, so the program is well-typed StableHLO by construction.

The model has its own exact meaning, `Prog.meaning`, defined operation by operation over the real
numbers (`Axle/Trusted/Semantics/`). `Expr.compile_spec` proves that the compiled program's meaning is the
traced program's, for every operation, loop and shared value, once and for all programs. With the
step above, the StableHLO that `jit f` runs computes `f` on exact values. For one program it
reads:

```lean
open StableHLO in
example (xs : Values [[2, 2], [2], [2]])
    (p : Prog [ty .f32 [2, 2], ty .f32 [2], ty .f32 [2]]
      [ty .f32 [2]])
    (h : compileFn .f32 (affine (A := Tracer)) = some p) :
    p.meaning (toVals .f32 xs) = Vals.single
      (ValueFn.uncurry [[2, 2], [2], [2]] affine xs) :=
  compileFn_computes .f32 affine affine rfl h xs
```

It depends on Lean's standard axioms only, which the build checks. Compiling fails only if a
program reads a name it never bound, which programs written against `ArrayOps` never do.

# What XLA receives

`Prog.toModule` prints a typed StableHLO program as a module, and `stablehlo f` is the module
`jit f` runs. This is the module for `affine`, and the output is checked when the manual is built:

```lean (name := affineHlo)
#eval IO.println (stablehlo affine)
```

```leanOutput affineHlo (whitespace := Lean.Elab.Tactic.GuardMsgs.WhitespaceMode.lax)
func.func @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2xf32>, %arg2: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.dot_general %arg0, %arg1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
  %1 = stablehlo.add %0, %arg2 : tensor<2xf32>
  return %1 : tensor<2xf32>
}
```

The matrix–vector product is StableHLO's `dot_general`, and the addition its `add`. A loop prints
as one `stablehlo.while`, whose `i32` counter runs from `0` to `n - 1`.

That the printed text is the typed program, and that XLA computes each StableHLO operation's
meaning, is assumed. The page on trust states these assumptions precisely. Together with the
checked proof, they make a theorem about a program on exact values a theorem about what XLA
computes.
