import Mathlib
import Axle.Trusted.StableHLO.Type

/-! # Positions and values

A tensor of shape `[d₀, d₁, …]` (`Shape`, from `Axle/Trusted/StableHLO/Type.lean`) has a value at every
position `(i₀, i₁, …)` with `iₖ < dₖ`. Its exact meaning is a real number at each position
(`Value`). Rank 2 is a Mathlib matrix, rank 1 a vector, rank 0 a real number; the bridges below
turn one into the other. -/

namespace Axle

/-- A position in a tensor of shape `s`. -/
def Index : Shape → Type
  | [] => Unit
  | n :: s => Fin n × Index s

instance Index.instDecidableEq : (s : Shape) → DecidableEq (Index s)
  | [] => inferInstanceAs (DecidableEq Unit)
  | _ :: s => @instDecidableEqProd _ _ _ (Index.instDecidableEq s)

instance Index.instFintype : (s : Shape) → Fintype (Index s)
  | [] => inferInstanceAs (Fintype Unit)
  | _ :: s => @instFintypeProd _ _ _ (Index.instFintype s)

/-- Positions in row-major order: `(i₀, i₁, …)` is entry `i₀·(d₁·d₂⋯) + i₁·(d₂⋯) + …`. This is
the layout of tensors in memory and in StableHLO. -/
def Index.equivFin : (s : Shape) → Index s ≃ Fin s.size
  | [] => Equiv.ofUnique Unit (Fin 1)
  | n :: s => (Equiv.prodCongr (Equiv.refl (Fin n)) (Index.equivFin s)).trans
      (finProdFinEquiv.trans (finCongr (List.prod_cons).symm))

/-- The exact value of a tensor of shape `s`: a real number at each position. -/
abbrev Value (s : Shape) : Type := Index s → ℝ

/-! ## Bridges to Mathlib -/

/-- A real number as a rank-0 tensor value, and back. -/
def Value.ofReal (x : ℝ) : Value [] := fun _ => x

def Value.toReal (v : Value []) : ℝ := v ()

/-- A vector as a rank-1 value, and back. -/
def Value.ofVec {n : ℕ} (v : Fin n → ℝ) : Value [n] := fun i => v i.1

def Value.toVec {n : ℕ} (v : Value [n]) : Fin n → ℝ := fun i => v (i, ())

/-- A Mathlib matrix as a rank-2 value, and back. -/
def Value.ofMatrix {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) : Value [m, n] := fun i => A i.1 i.2.1

def Value.toMatrix {m n : ℕ} (v : Value [m, n]) : Matrix (Fin m) (Fin n) ℝ :=
  Matrix.of fun i j => v (i, j, ())

@[simp] theorem Value.toReal_ofReal (x : ℝ) : (Value.ofReal x).toReal = x := rfl

@[simp] theorem Value.ofReal_toReal (v : Value []) : Value.ofReal v.toReal = v := by
  funext i; cases i; rfl

@[simp] theorem Value.toVec_ofVec {n : ℕ} (v : Fin n → ℝ) : (Value.ofVec v).toVec = v := rfl

@[simp] theorem Value.ofVec_toVec {n : ℕ} (v : Value [n]) : Value.ofVec v.toVec = v := by
  funext ⟨i, u⟩; cases u; rfl

@[simp] theorem Value.toMatrix_ofMatrix {m n : ℕ} (A : Matrix (Fin m) (Fin n) ℝ) :
    (Value.ofMatrix A).toMatrix = A := rfl

@[simp] theorem Value.ofMatrix_toMatrix {m n : ℕ} (v : Value [m, n]) :
    Value.ofMatrix v.toMatrix = v := by
  funext ⟨i, j, u⟩; cases u; rfl

/-- The exact values of a list of tensors. -/
def Values : List Shape → Type
  | [] => Unit
  | s :: ss => Value s × Values ss

/-- One value as a list of one. -/
def Values.single {s : Shape} (v : Value s) : Values [s] := (v, ())

/-- Rank-2 values are Mathlib matrices. -/
def Value.matrixEquiv (m n : ℕ) : Value [m, n] ≃ Matrix (Fin m) (Fin n) ℝ where
  toFun := Value.toMatrix
  invFun := Value.ofMatrix
  left_inv := Value.ofMatrix_toMatrix
  right_inv := Value.toMatrix_ofMatrix

@[simp] theorem Value.toMatrix_add {m n : ℕ} (v w : Value [m, n]) :
    (v + w).toMatrix = v.toMatrix + w.toMatrix := rfl

@[simp] theorem Value.toMatrix_neg {m n : ℕ} (v : Value [m, n]) : (-v).toMatrix = -v.toMatrix :=
  rfl

@[simp] theorem Value.toMatrix_sub {m n : ℕ} (v w : Value [m, n]) :
    (v - w).toMatrix = v.toMatrix - w.toMatrix := rfl

@[simp] theorem Value.toMatrix_smul {m n : ℕ} (c : ℝ) (v : Value [m, n]) :
    (c • v).toMatrix = c • v.toMatrix := rfl

@[simp] theorem Value.toMatrix_zero {m n : ℕ} : (0 : Value [m, n]).toMatrix = 0 := rfl

@[simp] theorem Value.toMatrix_mul {m n : ℕ} (v w : Value [m, n]) :
    (v * w).toMatrix = Matrix.hadamard v.toMatrix w.toMatrix := rfl

@[simp] theorem Value.toVec_add {n : ℕ} (v w : Value [n]) : (v + w).toVec = v.toVec + w.toVec := rfl
@[simp] theorem Value.toVec_sub {n : ℕ} (v w : Value [n]) : (v - w).toVec = v.toVec - w.toVec := rfl
@[simp] theorem Value.toVec_neg {n : ℕ} (v : Value [n]) : (-v).toVec = -v.toVec := rfl
@[simp] theorem Value.toVec_mul {n : ℕ} (v w : Value [n]) : (v * w).toVec = v.toVec * w.toVec := rfl
@[simp] theorem Value.toVec_div {n : ℕ} (v w : Value [n]) : (v / w).toVec = v.toVec / w.toVec := rfl
@[simp] theorem Value.toVec_zero {n : ℕ} : (0 : Value [n]).toVec = 0 := rfl

@[simp] theorem Value.toReal_add (v w : Value []) : (v + w).toReal = v.toReal + w.toReal := rfl
@[simp] theorem Value.toReal_sub (v w : Value []) : (v - w).toReal = v.toReal - w.toReal := rfl
@[simp] theorem Value.toReal_neg (v : Value []) : (-v).toReal = -v.toReal := rfl
@[simp] theorem Value.toReal_mul (v w : Value []) : (v * w).toReal = v.toReal * w.toReal := rfl
@[simp] theorem Value.toReal_div (v w : Value []) : (v / w).toReal = v.toReal / w.toReal := rfl
@[simp] theorem Value.toReal_zero : (0 : Value []).toReal = 0 := rfl

/-- An entrywise function, read through the bridges. -/
@[simp] theorem Value.toReal_map (f : ℝ → ℝ) (v : Value []) :
    Value.toReal (fun i => f (v i)) = f v.toReal := rfl

@[simp] theorem Value.toVec_map {n : ℕ} (f : ℝ → ℝ) (v : Value [n]) :
    Value.toVec (fun i => f (v i)) = fun j => f (v.toVec j) := rfl

@[simp] theorem Value.toMatrix_map {m n : ℕ} (f : ℝ → ℝ) (v : Value [m, n]) :
    Value.toMatrix (fun i => f (v i)) = v.toMatrix.map f := rfl

@[simp] theorem Value.toReal_const (c : ℝ) : Value.toReal (fun _ => c) = c := rfl

/-- An entry of a rank-2 value is an entry of its matrix. -/
@[simp] theorem Value.apply_matrix {m n : ℕ} (v : Value [m, n]) (i : Fin m) (j : Fin n) :
    v (i, j, ()) = v.toMatrix i j := rfl

/-- An entry of a rank-1 value is an entry of its vector. -/
@[simp] theorem Value.apply_vec {n : ℕ} (v : Value [n]) (i : Fin n) : v (i, ()) = v.toVec i := rfl

/-- A row of a rank-2 value, as a vector, is a row of its matrix. -/
@[simp] theorem Value.toVec_row {m n : ℕ} (v : Value [m, n]) (i : Fin m) :
    Value.toVec (fun j => v (i, j)) = v.toMatrix i := rfl

/-- A sum over the positions of a vector is a sum over `Fin n`. -/
theorem Index.sum_vector {n : ℕ} (f : Index [n] → ℝ) : ∑ l, f l = ∑ j : Fin n, f (j, ()) :=
  Fintype.sum_equiv (Equiv.prodPUnit (Fin n)) _ _ fun _ => rfl

/-- A sum over the positions of a matrix is a double sum over rows and columns. -/
theorem Index.sum_matrix {m n : ℕ} (f : Index [m, n] → ℝ) :
    ∑ o, f o = ∑ i : Fin m, ∑ j : Fin n, f (i, j, ()) := by
  calc ∑ o, f o = ∑ p : Fin m × (Fin n × Unit), f p := rfl
    _ = ∑ i : Fin m, ∑ q : Fin n × Unit, f (i, q) := Fintype.sum_prod_type _
    _ = _ := Finset.sum_congr rfl fun i _ => by
      rw [Fintype.sum_prod_type]; simp; rfl

end Axle

namespace Axle

/-! ## Positions of concatenated shapes

General operations are stated on shapes split into parts (batch, free and summed dimensions),
so a position of `s ++ t` is a position of `s` followed by one of `t`. -/

/-- A position of `s ++ t` from positions of `s` and `t`. -/
def Index.append : {s : Shape} → (t : Shape) → Index s → Index t → Index (s ++ t)
  | [], _, _, j => j
  | _ :: _, t, (a, i), j => (a, Index.append t i j)

/-- The `s` part of a position of `s ++ t`. -/
def Index.fst : {s : Shape} → (t : Shape) → Index (s ++ t) → Index s
  | [], _, _ => ()
  | _ :: _, t, (a, i) => (a, Index.fst t i)

/-- The `t` part of a position of `s ++ t`. -/
def Index.snd : {s : Shape} → (t : Shape) → Index (s ++ t) → Index t
  | [], _, j => j
  | _ :: _, t, (_, i) => Index.snd t i

@[simp] theorem Index.fst_append {s : Shape} (t : Shape) (i : Index s) (j : Index t) :
    Index.fst t (Index.append t i j) = i := by
  induction s with
  | nil => rfl
  | cons a s ih => obtain ⟨x, i⟩ := i; exact Prod.ext rfl (ih i)

@[simp] theorem Index.snd_append {s : Shape} (t : Shape) (i : Index s) (j : Index t) :
    Index.snd t (Index.append t i j) = j := by
  induction s with
  | nil => rfl
  | cons a s ih => obtain ⟨x, i⟩ := i; exact ih i

@[simp] theorem Index.append_fst_snd {s : Shape} (t : Shape) (k : Index (s ++ t)) :
    Index.append t (Index.fst t k) (Index.snd t k) = k := by
  induction s with
  | nil => rfl
  | cons a s ih => obtain ⟨x, k⟩ := k; exact Prod.ext rfl (ih k)

/-- Positions of `s ++ t` are pairs of positions. -/
def Index.appendEquiv (s t : Shape) : Index (s ++ t) ≃ Index s × Index t where
  toFun k := (Index.fst t k, Index.snd t k)
  invFun p := Index.append t p.1 p.2
  left_inv k := Index.append_fst_snd t k
  right_inv p := by simp

/-- A sum over positions of `s ++ t` is a double sum. -/
theorem Index.sum_append {s t : Shape} (f : Index (s ++ t) → ℝ) :
    ∑ k, f k = ∑ i : Index s, ∑ j : Index t, f (Index.append t i j) := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Index.appendEquiv s t) _ _ fun k => by simp [Index.appendEquiv])

end Axle
