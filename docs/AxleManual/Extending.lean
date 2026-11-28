import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Adding an operation" =>

%%%
tag := "extending"
%%%

This guide adds a new operation to Axle. As a running example it adds `tanh`, the entrywise
hyperbolic tangent, which StableHLO calls `tanh`.

# First, consider a program instead

Most new functionality should not be a new operation. A definition built from Mathlib operations
Axle already compiles needs no new trust. Add an operation only when StableHLO
has something that cannot be built from the existing ones, or that is much faster as one
operation.

# Entrywise functions

Entrywise functions are grouped in `UnOp` (one argument) and `BinOp` (two), so adding one touches
three short `match`es and nothing else. Each is total, so the build fails until all three are
given.

First, add the constructor to `UnOp` in `Axle/Op/Op.lean`:

```
inductive UnOp where
  | neg
  | abs
  | sqrt
  | exp
  | tanh
```

Second, give its exact meaning in `UnOp.eval`, in `Axle/Op/Meaning.lean`. This is a
definition, about real numbers, and it must be exactly the Mathlib function the operation stands
for, so that the proofs `axle%` generates go through:

```
  | .tanh, x => Real.tanh x
```

Third, lower it to StableHLO in `Lower.unary`, in `Axle/Trusted/Lower.lean`:

```
  | .tanh => .tanh
```

This line is trusted: nothing checks that `stablehlo.tanh` computes `Real.tanh`. Check its
semantics in the StableHLO specification. If Axle's model of StableHLO lacks the operation, add it
first: a constructor of `UnaryFn` in `Axle/StableHLO/Syntax.lean`, and its name in `UnaryFn.mlir`,
in `Axle/Trusted/Print.lean`.

# Other operations

An operation that is not entrywise is a new constructor of `Op`, in `Axle/Op/Op.lean`, with its
input and result shapes in its type and a docstring. Give its meaning in `Op.meaning`, stated with
Mathlib's own operations, and its lowering in `Lower.op`. Keep the StableHLO to one operation when
possible. If the model of StableHLO lacks an operation it needs, add a constructor to
`StableHLO.Op`, with the types of its operands and results in its type, and its text in
`StableHLO.Op.mlir`. Then add a bridge lemma next to the others in `Axle/Op/Meaning.lean`, saying
that its meaning, read through `toVec` or `toMatrix`, is the Mathlib operation. It should hold by
`rfl`.

# Teaching the reader

Once `axle%` exists, it must also recognise the Mathlib function the operation stands for, here
`Real.tanh`, and the bridge lemma it uses in its proofs must say that the operation's meaning is
that function. Until then, these steps are all there is.

# Recording what it prints

Finally, add a golden test to `Tests/Ops.lean` showing the exact text the operation prints as:

```
/--
info: func.func @main(%arg0: tensor<2xf32>) -> (tensor<2xf32>) {
  %0 = stablehlo.tanh %arg0 : tensor<2xf32>
  return %0 : tensor<2xf32>
}
-/
#guard_msgs in #eval emit (.unary .tanh [2])
```

This is what a reviewer checks against the StableHLO specification, and the build fails if the
text later changes.
