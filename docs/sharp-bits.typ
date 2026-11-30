#import "@local/tdg:0.1.0": *
#show: docs.doc.with("sharp-bits", title: "Floats and other sharp bits", order: 5,
  description: "Where results surprise: floating point, division by zero, overflow and more.")

= Rounding

Theorems are about real numbers. XLA computes in `f32` or `f64` and rounds every operation. Axle does
not bound the difference, which can be large for ill-conditioned problems.

= Division by zero and square roots of negatives

Mathlib defines `x / 0 = 0` and `Real.sqrt x = 0` for negative `x`. XLA returns infinity or NaN, so
there a theorem says nothing about XLA's result.

= Overflow

`f32` overflows above about 3.4 × 10³⁸ and `f64` above about 1.8 × 10³⁰⁸. In `f32`, `Real.exp`
overflows at about 88.

= Numerals

`0.1` is exactly one tenth in the function. XLA uses the nearest float.

= Sizes and loops

Sizes must be numbers. Loops are limited to 2³¹ steps, since their counter is a 32-bit integer.

= Real numbers do not run in Lean

`loss X w y` with real arguments cannot be evaluated. `loss.run` is how it runs.
