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

First, add the constructor to `UnOp` in `Axle/StableHLO/Op.lean`:

```
inductive UnOp where
  | neg
  | abs
  | sqrt
  | exp
  | tanh
```

Second, give its exact meaning in `UnOp.eval`, in `Axle/StableHLO/Meaning.lean`. This is a
definition, about real numbers, and it must be exactly the Mathlib function the operation stands
for, so that the proofs `axle%` generates go through:

```
  | .tanh, x => Real.tanh x
```

Third, give StableHLO's name for it in `UnOp.name`, in `Axle/Trusted/EmitOp.lean`:

```
  | .tanh => "tanh"
```

This line is trusted: nothing checks that `stablehlo.tanh` computes `Real.tanh`. Check its
semantics in the StableHLO specification.

# Other operations

An operation that is not entrywise is a new constructor of `Op`, in `Axle/StableHLO/Op.lean`, with
its input and result shapes in its type and a docstring. Give its meaning in `Op.meaning`, stated
with Mathlib's own operations, and its StableHLO in `emitOp`. Keep the StableHLO to one operation
when possible. Then add a bridge lemma next to the others in `Axle/StableHLO/Meaning.lean`, saying
that its meaning, read through `toVec` or `toMatrix`, is the Mathlib operation. It should hold by
`rfl`.

# Teaching the reader

Once `axle%` exists, it must also recognise the Mathlib function the operation stands for, here
`Real.tanh`, and the bridge lemma it uses in its proofs must say that the operation's meaning is
that function. Until then, these steps are all there is.

# Recording what it prints

Finally, add a golden test to `Tests/Ops.lean` showing the exact text the operation prints as:

```
/-- info: %r = stablehlo.tanh %a : tensor<2xf32> -/
#guard_msgs in #eval emit (.unary .tanh [2]) ["%a"]
```

This is what a reviewer checks against the StableHLO specification, and the build fails if the
text later changes.
