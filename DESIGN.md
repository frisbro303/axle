# Axle: design of the redesign

Status: in progress. Steps 1 and 4 are done (see the table in `README.md`).

## Goal

Write numerical algorithms as ordinary Mathlib definitions, over `ℝ`, `Fin n → ℝ`,
`Matrix (Fin m) (Fin n) ℝ` and loops. Prove theorems about those definitions directly. Compile them
to StableHLO and run them fast on XLA, in `f32` or `f64`, with a proof checked by Lean that the
compiled program computes the definition.

```lean
def eulerStep (A : Matrix (Fin 2) (Fin 2) ℝ) (h t : ℝ) (x : Fin 2 → ℝ) : Fin 2 → ℝ :=
  x + h • (A *ᵥ x)

/-- `n` steps, step `k` at time `ts k`. -/
def solve (A : Matrix (Fin 2) (Fin 2) ℝ) (ts : Fin 1000 → ℝ) (x₀ : Fin 2 → ℝ) : Fin 2 → ℝ :=
  Fin.foldl 1000 (fun x k => eulerStep A (1/100) (ts k) x) x₀

def solveXLA := axle% solve
#eval solveXLA.run (elem := .f64) A ts x₀
```

## What changes, and why

| # | Change | Why |
|---|---|---|
| 1 | A reader turns Mathlib definitions into programs (`Term`) directly. The traced front end (`Expr`, `Name`, `Traceable`, traced `Matrix`/`Vector`/`Scalar`, `meaning`, the `Expr → Term` compiler and its proof) is removed. | Users write mathematics, not traced code. The named layer and its name generation exist only for tracing. |
| 2 | The element type (`f32` or `f64`) is a parameter of running a program. | Numerical analysis needs `f64`. The meaning, over `ℝ`, does not depend on it. |
| 3 | Operations are the ones the reader needs, each on concrete shapes. General contraction over concatenated shapes goes. | Types like `[] ++ [n] ++ [n]` broke proofs. Simple operations are easier to read, print and prove. |
| 4 | The trusted printer produces a small typed StableHLO syntax, and a separate function formats it as text. | The trusted part becomes a table from operations to StableHLO operations, with no string assembly in it. |
| 5 | Loops go over arrays. Step `k` of a loop may read entry `k` of arrays (for example time points). The loop's counter is internal and used only for that. General run-time offset arithmetic (`IndexExpr`) and `slice`/`updateSlice` go. | Time-dependent methods call the step on entries of step arrays, as with JAX's `lax.scan`. Nothing else needs run-time offsets. |

## Layers

From the foundation up. Trusted files sit beside the layer they concern.

| Directory | Contents | Status |
|---|---|---|
| `Axle/Tensor` | `Shape`, `Index`, `Value`, `Values`, and bridges to `ℝ`, `Fin n → ℝ`, `Matrix` | proven |
| `Axle/StableHLO` | `Op` and `Op.meaning`. `ElemType` (`f32`, `f64`). | definitions |
| `Axle/Trusted/StableHLO` | The typed StableHLO syntax, `emitOp` (each operation as StableHLO), and the formatter | trusted |
| `Axle/Term` | Programs (`Term`) and `Term.meaning`. Bridge lemmas from `Term.meaning` to Mathlib, one per operation. | proven |
| `Axle/Front` | The reader (metaprogramming) and `Compiled f`. Generates and checks a proof for each compiled function. | untrusted: its output is proof-checked |
| `Axle/Trusted/PJRT` | Host tensors for each element type, running a module | trusted |
| `c/` | The PJRT bridge, with the element type passed through | trusted |

The build enforces the layers: `Tests/Architecture.lean` holds them as a table (each layer and the
layers it may import) and fails if any import under `Axle/` goes another way, or if a file is in no
layer. Trusted code may import `Tensor`, `StableHLO` and `Term`, but never the untrusted reader
`Front`. Change the table and this section together.

## Core types

```lean
inductive ElemType | f32 | f64

/-- Operations on concrete shapes, with their input and result shapes. -/
inductive Op : List Shape → List Shape → Type
  | const (s : Shape) (c : ℚ)          : Op [] [s]
  | identity (n : ℕ)                   : Op [] [[n, n]]
  | unary (f : UnOp) (s : Shape)       : Op [s] [s]
  | binary (f : BinOp) (s : Shape)     : Op [s, s] [s]
  | scale (s : Shape)                  : Op [[], s] [s]
  | matmul (m k n : ℕ)                 : Op [[m, k], [k, n]] [[m, n]]
  | mulVec (m n : ℕ)                   : Op [[m, n], [n]] [[m]]
  | dot (n : ℕ)                        : Op [[n], [n]] [[]]
  | transpose (m n : ℕ)                : Op [[m, n]] [[n, m]]
  | sum (n : ℕ)                        : Op [[n]] [[]]

/-- Programs: one operation per step. A variable is a position in the scope. -/
inductive Term : Scope → List Shape → Type
  | ret  (xs : Args Γ r)                                                  : Term Γ r
  | op   (o : Op ins outs) (xs : Args Γ ins) (body : Term (outs ++ Γ) r)  : Term Γ r
  /-- `n` steps from `init`. Step `k` sees the state and entry `k` of each array in `over`. -/
  | loop (n : ℕ) (over : Args Γ (arrays n)) (init : Args Γ ss)
      (step : Term (entries ++ ss ++ Γ) ss) (body : Term (ss ++ Γ) r)    : Term Γ r

/-- A compiled function: its program, and the proof that the program computes it. -/
structure Compiled (f : α) where
  term : Term ins [out]
  correct : ∀ xs, decode (term.meaning (encode xs)) = uncurry f xs
```

Entrywise operations are grouped (`unary`, `binary`) so that adding one, such as `exp`, is one
constructor of a small enumeration, with its meaning and its StableHLO name.

## What the reader supports (first milestone)

| Mathlib | Becomes |
|---|---|
| `ℝ`, `Fin n → ℝ`, `Matrix (Fin m) (Fin n) ℝ`, concrete `m`, `n` | shapes `[]`, `[n]`, `[m, n]` |
| `+`, `-`, unary `-` | `binary`, `unary` |
| `c • v`, `c` a numeral or a scalar expression | `scale`, with `const` for numerals |
| `A * B`, `A *ᵥ v`, `Aᵀ`, `v ⬝ᵥ w`, `∑ i, v i` | `matmul`, `mulVec`, `transpose`, `dot`, `sum` |
| `Real.sqrt`, `Real.exp`, `abs` on scalars | `unary` |
| `1 : Matrix (Fin n) (Fin n) ℝ` | `identity` |
| `let x := e; b` | one step, used twice |
| a call to your own definition | inlined |
| `Fin.foldl n (fun x k => step … (ts k) … x) x₀`, `n` concrete (second milestone) | `loop` over the arrays `ts` |

Anything else is a compile-time error that names the construct. Later: entrywise functions on
vectors (`fun i => Real.exp (v i)`), tuples as loop state, more operations.

## How a function is compiled

1. The reader unfolds the function's own definitions, recognises Mathlib operations before they
   unfold, and builds a `Term`.
2. It states `correct` for that `Term` and proves it with `simp`, using the bridge lemmas.
   Lean's kernel checks the proof. If the reader built the wrong program, the proof fails and
   compilation stops with an error.
3. Running prints the `Term` as StableHLO for the chosen element type and runs it on XLA.

The guarantee for a compiled function is its own `correct`, checked when it is compiled, together
with the trusted printer, runner and XLA. The theorem `compileFn_meaning` is no longer needed,
because there is no separate compiler between the reader and `Term`.

## What is trusted, after the redesign

1. Each operation's StableHLO computes its meaning, in the chosen element type's arithmetic.
2. The formatter prints the typed StableHLO syntax faithfully, and a loop reads entry `k` of its
   arrays at step `k`.
3. Host tensors, the FFI, and the C bridge pass buffers unchanged.
4. XLA implements StableHLO.

Floating point is not analysed. The `Tests.Trust` checks stay: generated theorems for a set of
test functions use only Lean's standard axioms, and no file outside `Axle/Trusted/` contains an
escape hatch.

## Order of work

Each step leaves the library building, with its tests passing.

1. New `Op` (point 3) and `Term` with loops over arrays (point 5), with `Term.meaning` and bridge
   lemmas.
2. Typed StableHLO syntax and printer (point 4), with the element type (point 2) through the
   printer, the host tensors and the C bridge.
3. The reader and `Compiled` (point 1), for the first milestone's fragment.
4. Remove the traced front end.
5. Loops in the reader (`Fin.foldl`).
6. Tests on XLA for every operation in both element types, and the manual rewritten around
   writing mathematics and running it.
