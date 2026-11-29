import VersoManual
import Axle

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle Arr

#doc (Manual) "Writing programs" =>

%%%
tag := "programs"
number := false
%%%

A program is a Lean definition generic in `{A} [ArrayOps A]`, whose arguments and result are
tensors `A s`: `A [m, n]` for a matrix, `A [n]` for a vector, `A []` for a number. Dimensions are
concrete numbers, because XLA compiles a program for fixed shapes.

# Operations

:::table +header
*
  * Axle
  * Meaning
*
  * `a + b`, `a - b`, `-a`, `a * b`, `a / b`
  * entrywise arithmetic (as in JAX, `*` is entrywise)
*
  * numerals such as `2` and `0.5`, `const s c`
  * every entry the same rational
*
  * `c • a`, for a scalar `c`
  * a scalar times a tensor
*
  * `matmul a b`, `mulVec a v`, `dot v w`, `transpose a`
  * matrix product, matrix–vector product, dot product, transpose
*
  * `sum a`, `sumLast s t a`
  * the sum of all entries, or over trailing dimensions
*
  * `sqrt a`, `exp a`, `abs a`, `sign a`
  * entrywise functions
*
  * `eye n`, `broadcast p a`, `reshape t a`
  * the identity matrix, copies along new dimensions, another shape
*
  * `share v fun y => …`
  * `v` computed once, named `y`
*
  * `loop n init fun i x => …`, `a[i]`
  * JAX's `fori_loop`, and entry `i` of an array at the counter
*
  * a call to another function of yours
  * that function, inlined
:::

# Loops

`loop n init fun i x => step` starts from `init` and computes `step` for `i = 0, …, n - 1`, where
`x` is the current state. Inside the step, `a[i]` is entry `i` of an array, such as a row of a
matrix. The loop runs as one compiled loop on XLA, however large `n` is:

```lean
def rowSum {A} [ArrayOps A] (X : A [3, 2]) : A [2] :=
  loop 3 0 fun i x => x + X[i]

def euler {A} [ArrayOps A] (M : A [2, 2]) (x₀ : A [2]) :
    A [2] :=
  loop 1000 x₀ fun _ x =>
    x + (0.01 : A []) • mulVec M x
```

# Computing a value once

A Lean `let` does not share a value: the program contains it once per use, and XLA computes it each
time. `share v fun y => body` computes `v` once and names it `y`.

# Running

`jit f` compiles `f` for XLA. Keep it and call it many times; it compiles once:

```
let step := jit euler
let x₁ ← step M x₀
let x₂ ← step M x₁
```

A result stays with XLA: reading it costs nothing on the CPU, and passing it to the next call
copies nothing. Tensors are `f32` by default; a program called with `Tensor s .f64` computes in
`f64`, and `jit (ft := .f64) f` asks for `f64` whatever the tensors' type would be inferred as.
`stablehlo f` is the StableHLO text XLA receives.
