import Tests.Check

/-! `vmap` on XLA: the batched program against `f` run on each slice, for programs using
elementwise operations, products, loops, slices, `concat`, `reshape`, `broadcast`, triangles,
and XLA's batched factorizations; and `grad` of a `vmap`. -/

open Axle Axle.Tests

/-- Slice `i` of a batched tensor, on the host. -/
def sliceT {B : ℕ} {s : Shape} (X : Tensor (B :: s)) (i : Fin B) : Tensor s :=
  .ofFn fun o => X.get (i, o)

/-- `vmap f` on `X` against `f` on each slice. -/
def checkVmap {B : ℕ} {s t : Shape} (name : String) (f : Expr s → Expr t) (X : Tensor (B :: s))
    (tol : Float := 1e-4) : IO Unit := do
  let Y ← jit (vmap f) X
  let mut err := 0.0
  for i in List.finRange B do
    let yi ← jit f (sliceT X i)
    err := max err (maxAbsDiff (sliceT Y i) yi)
  expect s!"vmap {name} (max difference {err})" (err ≤ tol)

def poly (x : Matrix 3 4) : Matrix 4 4 := x.transpose * x + (2 : ℚ) • Expr.eye 4
def withLoop (x : Matrix 4 4) : Matrix 4 4 := loop 3 x fun _ y => (y * x).hadamard (Expr.const _ (1/4))
def moves (x : Matrix 4 3) : Matrix 9 2 :=
  let top := (x.slice (w := 2) 1).reshape [2, 3]
  (Expr.concat top (x.updateSlice 0 (Expr.const [1, 3] 7))).transpose.broadcast [1] |>.reshape [9, 2]
def tri (x : Matrix 4 4) : Matrix 4 4 := x.tril - x.triu
def spd (x : Matrix 4 4) : Matrix 4 4 := x.transpose * x + (4 : ℚ) • Expr.eye 4
def solves (x : Matrix 4 4) : Matrix 4 2 :=
  share (spd x).cholesky fun l => Expr.solveUpper l.transpose (Expr.solveLower l (Expr.const [4, 2] 1))
def qrR (x : Matrix 6 4) : Matrix 4 4 := (x.qrR).abs
def eigvals (x : Matrix 4 4) : Vector 4 := (spd x).eighValues
def pair (x : Matrix 3 4) (y : Matrix 4 2) : Matrix 3 2 := x * y + (x * y).hadamard (x * y)

example (X : Value [5, 3, 4]) (i : Fin 5) (o : Index [4, 4]) :
    meaning (ins := [[5, 3, 4]]) (out := [5, 4, 4]) (vmap poly) (Values.single X) (i, o) =
      meaning (ins := [[3, 4]]) (out := [4, 4]) poly (Values.single (X.slice i)) o :=
  vmap_correct poly X i o

def sumSq (x : Matrix 3 4) : Scalar := (x.hadamard x).sum

def runVmap : IO String := do
  checkVmap "xᵀx + 2I" poly (random [5, 3, 4] 1)
  checkVmap "a loop" withLoop (random [3, 4, 4] 2)
  checkVmap "slice, concat, reshape, broadcast" moves (random [4, 4, 3] 3)
  checkVmap "tril - triu" tri (random [3, 4, 4] 4)
  checkVmap "Cholesky and triangular solves" solves (random [6, 4, 4] 5) (tol := 1e-3)
  checkVmap "|R| of QR" qrR (random [3, 6, 4] 6) (tol := 1e-3)
  checkVmap "eigenvalues" eigvals (random [3, 4, 4] 7) (tol := 1e-3)
  let X := random [5, 3, 4] 8
  let Y := random [5, 4, 2] 9
  let Z ← jit (vmap₂ pair) X Y
  let mut err := 0.0
  for i in List.finRange 5 do
    err := max err (maxAbsDiff (sliceT Z i) (← jit pair (sliceT X i) (sliceT Y i)))
  expect s!"vmap₂ (max difference {err})" (err ≤ 1e-4)
  -- `grad` through `vmap`: the gradient of `Σᵢ f(Xᵢ)` is `vmap (grad f)`.
  let G ← jit (grad fun X : Expr [5, 3, 4] => (vmap sumSq X).sum) X
  let H ← jit (vmap (grad sumSq)) X
  expect "∇ Σᵢ f(Xᵢ) = vmap (∇ f)" (maxAbsDiff G H ≤ 1e-5)
  return "ok"

#eval runVmap
