import Mathlib
import Axle.Trusted.StableHLO.Type

/-! # Positions and values

A tensor of shape `[d₀, d₁, …]` (`Shape`, from `Axle/Trusted/StableHLO/Type.lean`) has a value at every
position `(i₀, i₁, …)` with `iₖ < dₖ`. Its exact meaning is a real number at each position
(`Value`). `Value.view` reads it as Mathlib's types: a real number, a vector `Fin n → ℝ`, or a
matrix. -/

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

/-- The exact values of a list of tensors. -/
def Values : List Shape → Type
  | [] => Unit
  | s :: ss => Value s × Values ss

/-- One value as a list of one. -/
def Values.single {s : Shape} (v : Value s) : Values [s] := (v, ())

/-! ## Values as Mathlib's types -/

/-- A tensor of shape `s` as a curried function: `ℝ` at `[]`, `Fin n → ℝ` at `[n]`, and
`Fin m → Fin n → ℝ`, a Mathlib `Matrix (Fin m) (Fin n) ℝ`, at `[m, n]`. -/
@[reducible] def View : Shape → Type
  | [] => ℝ
  | n :: s => Fin n → View s

/-- A value as a curried function. -/
def Value.view : {s : Shape} → Value s → View s
  | [], v => v ()
  | _ :: _, v => fun i => Value.view fun is => v (i, is)

/-- A curried function as a value. -/
def Value.ofView : {s : Shape} → View s → Value s
  | [], x => fun _ => x
  | _ :: _, x => fun i => Value.ofView (x i.1) i.2

theorem Value.ofView_view : {s : Shape} → (v : Value s) → Value.ofView (Value.view v) = v
  | [], _ => rfl
  | _ :: s, v => by
    funext i
    exact congrFun (Value.ofView_view (s := s) fun is => v (i.1, is)) i.2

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

/-- Positions of `b ++ (s ++ t)` as positions of `b ++ (t ++ s)`: the blocks `s` and `t` swapped,
as a transpose with batch dimensions `b` reads them. -/
def Index.swapEquiv (b s t : Shape) : Index (b ++ (s ++ t)) ≃ Index (b ++ (t ++ s)) where
  toFun i :=
    let r := Index.snd (s ++ t) i
    Index.append (t ++ s) (Index.fst (s ++ t) i) (Index.append s (Index.snd t r) (Index.fst t r))
  invFun i :=
    let r := Index.snd (t ++ s) i
    Index.append (s ++ t) (Index.fst (t ++ s) i) (Index.append t (Index.snd s r) (Index.fst s r))
  left_inv i := by simp
  right_inv i := by simp

/-- A sum over positions of `s ++ t` is a double sum. -/
@[simp] theorem Index.fst_nil (t : Shape) (i : Index ([] ++ t)) : Index.fst (s := []) t i = () := rfl

@[simp] theorem Index.snd_nil (t : Shape) (i : Index ([] ++ t)) : Index.snd (s := []) t i = i := rfl

@[simp] theorem Index.append_nil (t : Shape) (j : Index t) : Index.append (s := []) t () j = j := rfl

theorem Index.sum_append {s t : Shape} (f : Index (s ++ t) → ℝ) :
    ∑ k, f k = ∑ i : Index s, ∑ j : Index t, f (Index.append t i j) := by
  rw [← Fintype.sum_prod_type']
  exact (Fintype.sum_equiv (Index.appendEquiv s t) _ _ fun k => by simp [Index.appendEquiv])

end Axle
