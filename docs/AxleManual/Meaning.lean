import VersoManual
import Axle
import AxleManual.Diagrams

open Verso.Genre Manual
open Verso.Genre.Manual.InlineLean
open Axle
open AxleManual.Dia
open scoped Matrix

#doc (Manual) "How a definition is compiled" =>

%%%
tag := "meaning"
%%%

This chapter explains what `axle%` does with a definition: the program it builds, the meaning of
that program, the proof that the program computes the definition, and the StableHLO module that
XLA receives. None of this is something you write or need to look at. It is how Axle keeps its
promise.

```diagram (cssScale := "0.075")
row [box `f "your definition\nover ℝ, vectors, matrices" user,
     box `t "Term\none step per operation" proven,
     box `h "StableHLO module\nwhat XLA runs" trusted]
|> arrows [(`f, `t, "read, with a proof"), (`t, `h, "print")]
```

# Programs

`axle%` reads a definition and recognises the Mathlib operations in it: `+`, `*`, `*ᵥ`, `ᵀ`, `∑`,
`Real.exp`, `Fin.foldl` and so on. From them it builds a program, a `Term`, in which every step
applies one operation, and so prints as one line of StableHLO, or a few. For

```
def affine (A : Matrix (Fin 2) (Fin 2) ℝ) (x b : Fin 2 → ℝ) : Fin 2 → ℝ := A *ᵥ x + b
```

the program is the following. Its type says the shapes of its inputs and of its results:

```lean
def affineTerm : Term [[2, 2], [2], [2]] [[2]] :=
  .op (.mulVec 2 2) (.cons .here (.cons (.there .here) .nil))
    (.op (.binary .add [2])
      (.cons .here (.cons (.there (.there (.there .here))) .nil))
      (.ret (.cons .here .nil)))
```

It reads as two assignments and a return: multiply the matrix by the first vector, add the second
vector, return the sum. A variable is not a name but a position in the scope, counted from the
innermost: `.here` is the newest value, `.there .here` the one before it. Shapes and scope are part
of the types, so a program that multiplies a matrix by a vector of the wrong length, or reads a
value that is not in scope, does not typecheck.

A program is built in three ways:

* `ret xs` returns the variables `xs`.
* `op o xs body` applies the operation `o` to the variables `xs`. Its results become new variables,
  in front of the scope, for the rest of the program `body`.
* `loop n arrays init step body` runs `step` `n` times, starting from the state `init`. Step `k`
  sees entry `k` of each array in `arrays`, then the current state. `body` sees the final state.
  This is what `Fin.foldl` compiles to.

# What a program means, and the proof

Every program has a {tech}[meaning], `Term.meaning`: the function of exact real tensors it computes,
defined step by step from the meaning of each operation. A loop means `Fin.foldl`.

When `axle%` builds a program, it also states and proves that its meaning is the definition it was
read from. For `affine`, the statement is the following, and since every operation's meaning is
stated with Mathlib's own operations, it holds by definition:

```lean
example (A : Value [2, 2]) (x b : Value [2]) :
    (affineTerm.meaning (A, x, b, ())).1.toVec =
      A.toMatrix *ᵥ x.toVec + b.toVec := rfl
```

`Value [2, 2]` is an exact matrix, a real number at each position, and `toMatrix` and `toVec` read
values as Mathlib matrices and vectors. Lean's kernel checks the proof when the definition is
compiled. So the reader itself does not need to be trusted: if it built the wrong program, the
proof would fail and compilation would stop with an error.

# What XLA receives

`Backend.toModule` prints a program as a StableHLO module, one operation per step. This is the
module for `affine`, and the output is checked when the manual is built:

```lean (name := affineHlo)
#eval IO.println (Backend.toModule affineTerm)
```

```leanOutput affineHlo (whitespace := Lean.Elab.Tactic.GuardMsgs.WhitespaceMode.lax)
func.func @main(%x0: tensor<2x2xf32>, %x1: tensor<2xf32>, %x2: tensor<2xf32>) -> (tensor<2xf32>) {
    %vo = stablehlo.dot_general %x0, %x1, contracting_dims = [1] x [0] : (tensor<2x2xf32>, tensor<2xf32>) -> tensor<2xf32>
    %vno = stablehlo.add %vo, %x2 : tensor<2xf32>
    return %vno : tensor<2xf32>
}
```

The matrix–vector product is StableHLO's `dot_general`, and the addition its `add`. A loop prints
as one `stablehlo.while`, whose counter `k` runs from `0` to `n - 1`, and the entries step `k` reads
are taken with `dynamic_slice`.

That the module computes the program's meaning is not proven. It is assumed, step by step: each
operation's StableHLO computes its meaning, and the module computes the steps in order. The chapter
on trust states these assumptions precisely. Together with the checked proof, they make a theorem
about your definition a theorem about what XLA computes.
