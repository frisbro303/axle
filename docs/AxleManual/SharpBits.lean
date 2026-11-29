import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean

#doc (Manual) "Floats and other sharp bits" =>

%%%
tag := "sharp-bits"
number := false
%%%

Where Axle behaves differently from what one might expect. Most of it comes from the gap between
exact real numbers, which theorems are about, and the floats XLA computes with.

# Floating point is not analysed

A program's meaning, and every theorem about it, is about real numbers. XLA computes the program in
`f32` or `f64`, rounding the result of each operation, so the numbers it returns differ from the
exact values.
Usually the difference is small. For ill-conditioned problems it can be large, and Axle will not
tell you.

# Division by zero and square roots of negative numbers

In Mathlib, `x / 0 = 0`, and `Real.sqrt x = 0` for negative `x`. XLA returns infinity or NaN there
instead. At these inputs XLA does not compute the program's meaning, and a theorem about the meaning
says nothing about XLA's results. Avoid them, or prove that your inputs avoid them.

# Overflow

Real numbers do not overflow, but floats do: `f32` above about $`3.4 \times 10^{38}`, `f64` above
about $`1.8 \times 10^{308}`. A program whose intermediate values exceed that returns infinity,
whatever the exact value is. In `f32`, `exp` overflows already at about $`88`.

# Numerals are exact

A numeral in a program, such as `0.1` or `const s (1/3)`, is an exact rational in its meaning. XLA
uses the nearest float, so it is rounded before any computation happens.

# Dimensions must be concrete

XLA compiles a program for fixed shapes, so the dimensions of a program's inputs must be numbers,
as in `A [4, 3]`. A program generic in `n` can be proved about once, for all `n`, and compiled for
each `n` you need.

# Loops are limited to 2³¹ steps

Loop counters are `i32` in StableHLO, so a loop of $`2^{31}` steps or more does not run as written.

# Entries are clamped

`a[i]` reads entry `i` of an array at a loop counter. As StableHLO's `dynamic_slice` does, a counter
past the end of the array reads the last entry instead. In a loop of `n` steps over an array of `n`
entries this never happens.

# Lean's `let` does not share

A traced program is a tree. `let y := v; y + y` contains `v` twice, and XLA computes it twice. Use
`share v fun y => y + y` to compute it once.

# `f32` unless you ask for `f64`

Programs run in `f32` unless their input tensors are `f64` (`Tensor s .f64`) or you write
`jit (ft := .f64) f`. A program on exact values, over the real numbers, does not depend on the
float type.
