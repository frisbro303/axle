import Axle

/-! A gradient, run on XLA and proven correct. -/

open Axle

def loss (x : Matrix 2 2) : Scalar := ((x.hadamard x).hadamard x).sum

/-- `grad loss` is the derivative of `meaning loss`; both side conditions are checked by
`decide`. -/
example (A D : Value [2, 2]) :
    HasDerivAt (fun τ => meaning (ins := [[2, 2]]) (out := []) loss
        (Values.single fun i => A i + τ * D i) ())
      (∑ i, meaning (ins := [[2, 2]]) (out := [2, 2]) (grad loss) (Values.single A) i * D i) 0 :=
  grad_correct loss A D (.of_smoothEverywhere (by decide) A)

def run : IO String := do
  let g ← jit (grad loss) (.ofFn fun ⟨i, j, _⟩ => (i.val * 2 + j.val + 1).toFloat32)
  return s!"∇loss = {repr g}  (expected 3·A⊙A = [[3, 12], [27, 48]])"

#eval run
