import Tests.Check

/-! `grad` on XLA against closed forms, on small integers (exact in `Float32`). -/

open Axle Axle.Tests

def A : Tensor [3, 4] := ints [3, 4] 1

def at2 {m n : ℕ} (t : Tensor [m, n]) (i : Fin m) (j : Fin n) : Float := (t.get (i, j, ())).toFloat

def checkMatrix {m n : ℕ} (name : String) (out : Tensor [m, n]) (f : Fin m → Fin n → Float) : IO Unit := do
  let mut ok := true
  for i in List.finRange m do
    for j in List.finRange n do
      if Float.abs (at2 out i j - f i j) > 1e-4 then ok := false
  expect name ok

/-- `Σ A⊙A`: gradient `2A`. -/
def sumSq (x : Matrix 3 4) : Scalar := (x.hadamard x).sum

/-- `trace(Aᵀ A)`: gradient `2A`. -/
def gram (x : Matrix 3 4) : Scalar := (x.transpose * x).trace

/-- `Σ (A ⊙ A ⊙ A) - 2 Σ A`: gradient `3A⊙A - 2`. -/
def cubic (x : Matrix 3 4) : Scalar := ((x.hadamard x).hadamard x).sum - (2 : ℚ) • x.sum

example : HasGradient sumSq = true := by decide

def runGrad : IO String := do
  checkMatrix "∇ Σ A⊙A = 2A" (← jit (grad sumSq) A) fun i j => 2 * at2 A i j
  checkMatrix "∇ trace(AᵀA) = 2A" (← jit (grad gram) A) fun i j => 2 * at2 A i j
  checkMatrix "∇ (Σ A³ - 2 Σ A) = 3A² - 2" (← jit (grad cubic) A)
    fun i j => 3 * at2 A i j * at2 A i j - 2
  return "ok"

#eval runGrad
