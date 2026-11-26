import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle

#doc (Manual) "What is trusted, and extending Axle" =>

%%%
tag := "trust"
%%%

# Trusted

1. The StableHLO printed for each operation (`emitOp`) computes its meaning with the rounding
   its rule allows. For XLA's factorizations nothing is assumed: they are certified.
2. The `Float32` rounding model (`FloatSemantics`): presumes no overflow, underflow or NaN, and
   correctly rounded hardware.
3. The PJRT C bridge passes buffers unchanged.
4. The final maximum in `certifyRun` is `Float` arithmetic, with a `10⁻⁶` margin.
5. The PJRT plugin and XLA implement StableHLO in `f32`.

Everything else is proven, using only Lean's standard axioms (`propext`, `Classical.choice`,
`Quot.sound`).

# Adding an operation

{docstring Axle.Op}

Add a constructor to `Op`. The build then fails at every place it must be given: its meaning and
rounding rule, its StableHLO, its certificate data, its derivative and gradient program. Most
additions should instead be programs built from operations: they add no trust and inherit every
theorem.
