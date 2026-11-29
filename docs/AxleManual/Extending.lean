import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Adding an operation" =>

%%%
tag := "extending"
number := false
%%%

This guide adds a new operation to Axle. As a running example it adds `tanh`, the entrywise
hyperbolic tangent, which StableHLO calls `tanh`.

# First, consider a program instead

Most new functionality should not be a new operation. A function built from Axle's existing
operations needs no new proof and no new trust. Add an operation only when StableHLO has
something that cannot be built from the existing ones, or that is much faster as one operation.

# Entrywise functions

Entrywise functions are StableHLO's `UnaryFn` (one operand) and `BinaryFn` (two). Adding one touches
the model of StableHLO, its meaning, its printing, and the API. Each `match` involved is total, so
the build fails until all are given.

First, add the constructor to `UnaryFn` in `Axle/Trusted/StableHLO/Syntax.lean`:

```
inductive UnaryFn where
  | negate
  | abs
  | sqrt
  | exponential
  | sign
  | tanh
```

Second, give its exact meaning in `UnaryFn.eval`, in `Axle/Trusted/Semantics/Meaning.lean`. This is a
definition, about real numbers, and it should be exactly the Mathlib function the operation stands
for, so that `simp` turns programs into Mathlib's terms:

```
  | .tanh, x => Real.tanh x
```

Third, give its StableHLO name in `UnaryFn.mlir`, in `Axle/Trusted/Print.lean`:

```
  | .tanh => "tanh"
```

This line is trusted: nothing checks that `stablehlo.tanh` computes `Real.tanh`. Check its
semantics in the StableHLO specification.

Finally, add `Arr.tanh` to `Axle/Trace/Ops.lean`, as `sqrt` and `exp` are, and a `simp` lemma
`tanh_value` to `Axle/Trace/Value.lean`, saying that on exact values it is `Real.tanh`. Compiling and its correctness proof need no change: an
entrywise function compiles to the StableHLO operation of the same name, and its meaning is the
same by definition.

# Other operations

An operation that is not entrywise is a new field of `ArrayOps` and a new constructor of `FOp`, in
`Axle/Trace/Expr.lean`, with its input and result shapes in its type and a docstring. Give its
meaning in `FOp.meaning`, stated with Mathlib's operations, and the same formula in the `Value`
instance of `ArrayOps`, so that tracing a program still means the program by `rfl`. Give its
tracing in the `Tracer` instance and its StableHLO in `FOp.emit`, and prove the case of
`FOp.emit_spec`, which says the StableHLO computes the meaning. Keep the StableHLO to one operation when possible:
the proof is then usually `op1_spec`. If the model of StableHLO lacks an operation it needs, add a
constructor to `StableHLO.Op`, with the types of its operands and result in its type, its meaning
in `Op.meaning`, and its text in `Op.mlir`. Then add `simp` lemmas saying that its meaning, read
through `toVec` or `toMatrix`, is the Mathlib operation.

# Recording what it prints

Finally, add a golden test to `Tests/Ops.lean` showing the exact text the operation prints as:

```
def opTanh (a : A [2]) : A [2] := tanh a

/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.tanh %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval IO.println (stablehlo opTanh)
```

This is what a reviewer checks against the StableHLO specification, and the build fails if the
text later changes.
