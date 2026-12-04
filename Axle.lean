import Axle.Compile.Command

/-! # Axle

Ordinary Mathlib functions, compiled for OpenXLA. `@[axle] def f … := …` reads `f` as a term of
StableHLO's primitives, checked by Lean's kernel to be `f`, and runs it on XLA. -/
