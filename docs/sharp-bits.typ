#import "@local/tdg:0.1.0": *
#show: docs.doc.with("sharp-bits", title: "Floats and other sharp bits", order: 5,
  description: "Where results can surprise you: floating point, division by zero, overflow and more.")

Where Axle behaves differently from what one might expect. Most of it comes from the gap between
real numbers, which theorems are about, and the floats XLA computes with.

= Floating point is not analysed

A function and every theorem about it are about real numbers. XLA computes in `f32` or `f64`,
rounding the result of each operation, so its results differ from the exact values. Usually the
difference is small. For ill-conditioned problems it can be large, and Axle will not tell you.

= Division by zero and square roots of negative numbers

In Mathlib, `x / 0 = 0` and `Real.sqrt x = 0` for negative `x`. XLA returns infinity or NaN there
instead. At such inputs XLA does not compute the function, and a theorem about the function says
nothing about XLA's result. Avoid them, or prove your inputs avoid them.

= Overflow

Real numbers do not overflow, but floats do: `f32` above about 3.4 × 10³⁸, `f64` above about
1.8 × 10³⁰⁸. In `f32`, `Real.exp` overflows already at about 88.

= Numerals are exact

A numeral such as `0.1` is an exact rational in the function. XLA uses the nearest float.

= Sizes must be numbers

XLA compiles a function for fixed sizes, so `@[jit]` functions have sizes like `ℝ^[4, 3]`. A
Mathlib function of any size `n` can be proved about once for all `n`, and a `@[jit]` function for
each size you need can call it.

= Loops are limited to 2³¹ steps

Loop counters are 32-bit integers in StableHLO, so a loop of 2³¹ steps or more does not run as
written.

= Gradients exist only where derivatives do

`∇` compiles only functions whose every operation has a derivative everywhere; see
#link("/functions/#gradients")[writing functions]. Mathlib's gradient is `0` where a function has no
derivative, which is rarely what an optimiser wants.

= `f32` unless you ask for `f64`

`f.run` computes in `f32` unless its tensors are `f64` (`Tensor s .f64`) or you write
`f.run (ft := .f64)`.

= Real numbers do not run in Lean

`loss X w y` with real `X`, `w` and `y` is mathematics: Lean cannot evaluate it, because real
numbers are not finite objects. `loss.run` is how it runs. This is also why `@[jit]` declares the
function without compiling it for Lean itself.
