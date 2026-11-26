import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "Writing and running programs" =>

%%%
tag := "programs"
%%%

# Tensors are programs

{docstring Axle.Matrix}

A program is an ordinary Lean function of tensors (`Matrix m n`, `Vector n`, `Scalar`, or
`Expr s` for any shape `s : List ℕ`). Shapes are checked by Lean's type checker:

```lean
def affine (a x b : Matrix 2 2) : Matrix 2 2 := a * x + b

def gram (a : Matrix 4 3) : Matrix 3 3 := a.transpose * a
```

The operations: `+`, `-`, `*` (matrix product), `•` (by a rational or a `Scalar`),
`hadamard`, `div`, `sqrt`, `abs`, `sign`, `contract` (general tensor contraction),
`sum`, `sumLast`, `transpose`, `reshape`, `broadcast`, `concat`, `slice`,
`updateSlice`, and helpers `mulVec`, `row`, `col`, `trace`, `dot`, `normSq`,
`Expr.eye`, `Expr.const`.

# Loops and sharing

{docstring Axle.loop}

{docstring Axle.share}

```lean
/-- `A⁴` by three products in one loop. -/
def pow4 (a : Matrix 3 3) : Matrix 3 3 := loop 3 a fun _ x => x * a
```

# Running on XLA

{docstring Axle.jit}

The backend is the PJRT plugin named by the environment variable `AXLE_PJRT_PLUGIN`: XLA's CPU
plugin, a GPU plugin, or Apple's Metal plugin (which lacks XLA's factorizations).

```
#eval do
  let r ← jit affine (.fill 1) (.fill 2) (.fill 3)   -- compiled on first use, then cached
  return repr r                                      -- [[7, 7], [7, 7]]
```

`lake build Tests` runs every operation, gradient and certified factorization on the plugin and
fails the build when a result is outside what its theorem allows.
