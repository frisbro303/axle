import Tests.Check

/-! Every operation on XLA, on small integers (where every result is exact in `Float32`), against
the same computation done on the host. -/

open Axle Axle.Tests

def A : Tensor [3, 4] := ints [3, 4] 1
def B : Tensor [4, 2] := ints [4, 2] 2
def C : Tensor [3, 4] := ints [3, 4] 3

/-- The host value of entry `(i, j)` of a matrix. -/
def at2 {m n : ℕ} (t : Tensor [m, n]) (i : Fin m) (j : Fin n) : Float := (t.get (i, j, ())).toFloat

def checkMatrix {m n : ℕ} (name : String) (out : Tensor [m, n]) (f : Fin m → Fin n → Float) : IO Unit := do
  let mut ok := true
  for i in List.finRange m do
    for j in List.finRange n do
      if Float.abs (at2 out i j - f i j) > 1e-6 then ok := false
  expect name ok

def runOps : IO String := do
  checkMatrix "add" (← jit (fun (x y : Matrix 3 4) => x + y) A C)
    fun i j => at2 A i j + at2 C i j
  checkMatrix "sub" (← jit (fun (x y : Matrix 3 4) => x - y) A C)
    fun i j => at2 A i j - at2 C i j
  checkMatrix "hadamard" (← jit (fun (x y : Matrix 3 4) => x.hadamard y) A C)
    fun i j => at2 A i j * at2 C i j
  checkMatrix "matmul" (← jit (fun (x : Matrix 3 4) (y : Matrix 4 2) => x * y) A B)
    fun i j => (List.finRange 4).foldl (fun s k => s + at2 A i k * at2 B k j) 0
  checkMatrix "transpose" (← jit (fun (x : Matrix 3 4) => x.transpose) A)
    fun i j => at2 A j i
  checkMatrix "smul" (← jit (fun (x : Matrix 3 4) => (2 : ℚ) • x) A)
    fun i j => 2 * at2 A i j
  checkMatrix "abs, sign" (← jit (fun (x : Matrix 3 4) => x.abs.hadamard x.sign) A)
    fun i j => at2 A i j
  let s ← jit (fun (x : Matrix 3 4) => x.sum) A
  let host := (List.finRange 3).foldl (fun t i => (List.finRange 4).foldl (fun t j => t + at2 A i j) t) 0
  expect "sum" (Float.abs ((s.getFlat ⟨0, by decide⟩).toFloat - host) < 1e-6)
  checkMatrix "loop: x ← x + a, 3 times" (← jit (fun (x : Matrix 3 4) => loop 3 x fun _ y => y + x) A)
    fun i j => 4 * at2 A i j
  checkMatrix "share" (← jit (fun (x : Matrix 3 4) => share (x + x) fun y => y.hadamard y) A)
    fun i j => 4 * at2 A i j * at2 A i j
  checkMatrix "loop with a counter: shift rows" (← jit (fun (x : Matrix 3 4) =>
      loop 3 x fun i y => y.updateSlice i (x.slice (i : Idx) (w := 1) |>.hadamard (Expr.const _ 2))) A)
    fun i j => 2 * at2 A i j
  return "ok"

#eval runOps
