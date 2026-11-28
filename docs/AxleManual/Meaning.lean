import VersoManual
import Axle
import AxleManual.Diagrams

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr
open AxleManual.Dia
open scoped Matrix

#doc (Manual) "How a program is compiled" =>

%%%
tag := "meaning"
%%%

This chapter explains what happens between a program and the StableHLO XLA runs: tracing, the
meaning of a traced program, compiling it to a typed StableHLO program, the proof that the compiled
program computes the program on exact values, and printing it.

```diagram (cssScale := "0.075")
row (gap := 90) [box `f "your program\ngeneric in ArrayOps" user,
     box `e "traced program\nExpr, with a meaning" proven,
     box `s "StableHLO program\ntyped, with a meaning" proven,
     box `h "StableHLO text\nwhat XLA runs" external]
|> arrows [(`f, `e, "trace"), (`e, `s, "compile, proven"), (`s, `h, "print, trusted")]
```

# Tracing

A program is generic in `ArrayOps`. At `A := Tracer`, a tensor is an expression (`Expr s`): a tree
of operations whose leaves are the inputs, and running the program on traced inputs `x₀, x₁, …`
builds the expression it computes, as JAX's tracing does. For

```lean
def affine {A} [ArrayOps A] (M : A [2, 2]) (x b : A [2]) : A [2] := mulVec M x + b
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
    meaning (affine (A := Tracer)) M x b = affine M x b := rfl
```

This holds for every program, but not as one theorem: it is a fact about each program that Lean
checks by computing. `Value` and `Expr.eval` give every operation literally the same meaning, and a
loop the same `Fin.foldl`, in a form that Lean compares step against step rather than unrolling.

# Compiling

`Expr.compile` turns a traced program into a program of Axle's typed model of StableHLO,
`StableHLO.Prog`, computing in `f32` or `f64`. Each operation becomes one StableHLO operation or a
few, each name a variable in scope, and a loop a StableHLO loop. The model's types record the type
of every operand and result, so the program is well-typed StableHLO by construction.

The model has its own exact meaning, `Prog.meaning`, defined operation by operation over the real
numbers (`Axle/Trusted/Semantics/`). `Expr.compile_spec` proves that the compiled program's meaning is the
traced program's, for every operation, loop and shared value, once and for all programs. With the
step above, the StableHLO that `jit f` runs computes `f` on exact values:

```lean
example (xs : Values [[2, 2], [2], [2]])
    (p : StableHLO.Prog [StableHLO.ty .f32 [2, 2], StableHLO.ty .f32 [2], StableHLO.ty .f32 [2]]
      [StableHLO.ty .f32 [2]])
    (h : compileFn .f32 (affine (A := Tracer)) = some p) :
    p.meaning (toVals .f32 xs) =
      StableHLO.Vals.single (ValueFn.uncurry [[2, 2], [2], [2]] affine xs) :=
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
meaning, is assumed. The chapter on trust states these assumptions precisely. Together with the
checked proof, they make a theorem about a program on exact values a theorem about what XLA
computes.
