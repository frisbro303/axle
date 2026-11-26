import Tests.Check

/-! `grad` through `reshape`, `concat`, slices, `triangle` and triangular solves, on XLA: closed
forms on small integers, and central differences for the solve. -/

open Axle Axle.Tests

def A : Tensor [3, 4] := ints [3, 4] 1

def at2 {m n : ℕ} (t : Tensor [m, n]) (i : Fin m) (j : Fin n) : Float := (t.get (i, j, ())).toFloat

def checkMatrix {m n : ℕ} (name : String) (out : Tensor [m, n]) (f : Fin m → Fin n → Float)
    (tol : Float := 1e-4) : IO Unit := do
  let mut ok := true
  for i in List.finRange m do
    for j in List.finRange n do
      if Float.abs (at2 out i j - f i j) > tol then ok := false
  expect name ok

/-- `Σ (reshape A)²`: gradient `2A`. -/
def reshapeSq (x : Matrix 3 4) : Scalar := (x.reshape [12]).normSq
/-- `Σ [A; A]²`: gradient `4A`. -/
def concatSq (x : Matrix 3 4) : Scalar := (Expr.concat x x).normSq
/-- `Σ (rows 1–2 of A)²`: gradient `2A` on those rows, `0` on row 0. -/
def sliceSq (x : Matrix 3 4) : Scalar := (x.slice (w := 2) 1).normSq
/-- `Σ (A with row 0 replaced by ones)²`: gradient `2A` off row 0, `0` on it. -/
def updateSq (x : Matrix 3 4) : Scalar := (x.updateSlice 0 (Expr.const [1, 4] 1)).normSq
/-- `Σ tril(A)²` for a square `A`: gradient `2 tril(A)`. -/
def trilSq (x : Matrix 4 4) : Scalar := x.tril.normSq
/-- `Σ L⁻¹ 1` with `L` the lower triangle of the input. -/
def solveSum (x : Matrix 4 4) : Scalar := (Expr.solveLower x (Expr.const [4, 2] 1)).sum
/-- `Σ U⁻¹ 1` with `U` the upper triangle of the input. -/
def solveUSum (x : Matrix 4 4) : Scalar := (Expr.solveUpper x (Expr.const [4, 2] 1)).sum

/-- `Σ chol(A) ⊙ A`. -/
def cholW (x : Matrix 4 4) : Scalar := (x.cholesky.hadamard x).sum

example : SmoothEverywhere reshapeSq = true := by decide
example : SmoothEverywhere concatSq = true := by decide
example : SmoothEverywhere sliceSq = true := by decide
example : SmoothEverywhere updateSq = true := by decide
example : SmoothEverywhere trilSq = true := by decide
example : HasGradient solveSum = true := by decide

/-- A well-conditioned square matrix: `4 I` plus entries in `[-1, 1)`. -/
def L0 : Tensor [4, 4] := .ofFn fun ⟨i, j, _⟩ =>
  (random [4, 4] 11).get (i, j, ()) + (if i == j then 4 else 0)

/-- Central differences of `f` at `x`, entry by entry. -/
def numGrad (f : Tensor [4, 4] → IO Float) (x : Tensor [4, 4]) (h : Float32 := 1e-2) :
    IO (Fin 4 → Fin 4 → Float) := do
  let mut g : Array Float := #[]
  for i in List.finRange 4 do
    for j in List.finRange 4 do
      let bump (c : Float32) : Tensor [4, 4] := .ofFn fun ⟨a, b, _⟩ =>
        x.get (a, b, ()) + (if a == i && b == j then c else 0)
      let fp ← f (bump h)
      let fm ← f (bump (-h))
      g := g.push ((fp - fm) / (2 * h.toFloat))
  return fun i j => g[i.val * 4 + j.val]!

def runGradMoves : IO String := do
  checkMatrix "∇ Σ (reshape A)² = 2A" (← jit (grad reshapeSq) A) fun i j => 2 * at2 A i j
  checkMatrix "∇ Σ [A; A]² = 4A" (← jit (grad concatSq) A) fun i j => 4 * at2 A i j
  checkMatrix "∇ Σ (A[1:3])² = 2A on rows 1, 2" (← jit (grad sliceSq) A)
    fun i j => if i.val ≥ 1 then 2 * at2 A i j else 0
  checkMatrix "∇ Σ (A with row 0 replaced)² = 2A off row 0" (← jit (grad updateSq) A)
    fun i j => if i.val = 0 then 0 else 2 * at2 A i j
  let S : Tensor [4, 4] := ints [4, 4] 5
  checkMatrix "∇ Σ tril(A)² = 2 tril(A)" (← jit (grad trilSq) S)
    fun i j => if j.val ≤ i.val then 2 * at2 S i j else 0
  let evalF (f : Matrix 4 4 → Scalar) (x : Tensor [4, 4]) : IO Float := do
    return (← jit f x).toList.head!.toFloat
  let gL ← jit (grad solveSum) L0
  let nL ← numGrad (evalF solveSum) L0
  checkMatrix "∇ Σ L⁻¹1: central differences" gL nL (tol := 2e-3)
  checkMatrix "∇ Σ L⁻¹1 is 0 above the diagonal" gL (fun i j => if i.val < j.val then 0 else at2 gL i j)
    (tol := 0)
  let gU ← jit (grad solveUSum) L0
  let nU ← numGrad (evalF solveUSum) L0
  checkMatrix "∇ Σ U⁻¹1: central differences" gU nU (tol := 2e-3)
  let spd ← jit (fun x : Matrix 4 4 => x.transpose * x + (4 : ℚ) • Expr.eye 4) (random [4, 4] 12)
  let gC ← jit (grad cholW) spd
  let nC ← numGrad (evalF cholW) spd
  checkMatrix "∇ Σ chol(A) ⊙ A: central differences" gC nC (tol := 5e-3)
  checkMatrix "∇ Σ chol(A) ⊙ A is 0 above the diagonal (chol reads the lower triangle)" gC
    (fun i j => if i.val < j.val then 0 else at2 gC i j) (tol := 0)
  return "ok"

#eval runGradMoves
