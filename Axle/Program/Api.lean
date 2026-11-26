import Axle.Program.Compile
import Axle.Backend.Run

/-! # Writing programs

A program is an ordinary Lean function of `Tensor`s (`Matrix m n` for rank 2, `Vector n`,
`Scalar`), written with matrix algebra, `loop` and `share`. `meaning f` is the Mathlib function it
computes; `jit f` runs it on XLA. -/

namespace Axle

/-- A traced `m × n` matrix. -/
abbrev Matrix (m n : ℕ) := Expr [m, n]
/-- A traced vector. -/
abbrev Vector (n : ℕ) := Expr [n]
/-- A traced scalar. -/
abbrev Scalar := Expr []

namespace Expr

variable {s : Shape} {m n k : ℕ}

private def args1 (a : Expr s) : Exprs [s] := .cons a .nil
private def args2 {t : Shape} (a : Expr s) (b : Expr t) : Exprs [s, t] := .cons a (.cons b .nil)

/-- Apply a one-result operation without run-time indices. -/
def apply {ins : List Shape} {out : Shape} (o : Op ins [out]) (h : o.indices = 0) (args : Exprs ins) :
    Expr out :=
  .op o ⟨0, by simp⟩ (fun j => absurd j.isLt (by simp [h])) args

/-- The tensor with every entry `c`. -/
def const (s : Shape) (c : ℚ) : Expr s := apply (.constant s c) rfl .nil
/-- The identity matrix. -/
def eye (n : ℕ) : Matrix n n := apply (.identity n) rfl .nil

instance : Add (Expr s) := ⟨fun a b => apply (.add s) rfl (args2 a b)⟩
instance : Neg (Expr s) := ⟨fun a => apply (.negate s) rfl (args1 a)⟩
instance : Sub (Expr s) := ⟨fun a b => a + -b⟩
instance : Zero (Expr s) := ⟨const s 0⟩
/-- `c • A`: every entry times the rational `c`. -/
instance : HSMul ℚ (Expr s) (Expr s) := ⟨fun c a => apply (.multiply s) rfl (args2 (const s c) a)⟩

/-- Entrywise product. -/
def hadamard (a b : Expr s) : Expr s := apply (.multiply s) rfl (args2 a b)
/-- Entrywise quotient. -/
def div (a b : Expr s) : Expr s := apply (.divide s) rfl (args2 a b)
/-- Entrywise square root. -/
def sqrt (a : Expr s) : Expr s := apply (.sqrt s) rfl (args1 a)
/-- Entrywise absolute value. -/
def abs (a : Expr s) : Expr s := apply (.abs s) rfl (args1 a)
/-- Entrywise sign (`1` where `≥ 0`, else `-1`). -/
def sign (a : Expr s) : Expr s := apply (.sign s) rfl (args1 a)

/-- Batched contraction `out[b, i, j] = Σₖ x[b, i, k] y[b, k, j]`. -/
def contract (b m k n : Shape) (x : Expr (b ++ m ++ k)) (y : Expr (b ++ k ++ n)) : Expr (b ++ m ++ n) :=
  apply (.contract b m k n) rfl (args2 x y)

/-- Matrix product. -/
instance : HMul (Matrix m n) (Matrix n k) (Matrix m k) := ⟨fun a b => contract [] [m] [n] [k] a b⟩

/-- Matrix-vector product. -/
def mulVec (a : Matrix m n) (v : Vector n) : Vector m := contract [] [m] [n] [] a v

/-- Sum over the trailing dimensions `t`. -/
def sumLast (s t : Shape) (x : Expr (s ++ t)) : Expr s := apply (.sum s t) rfl (args1 x)

/-- The sum of all entries. -/
def sum (x : Expr s) : Scalar := sumLast [] s x

/-- The transpose of a matrix. -/
def transpose (a : Matrix m n) : Matrix n m := apply (.swap [] [m] [n]) rfl (args1 a)

/-- The same entries in another shape. -/
def reshape (t : Shape) (h : s.size = t.size := by decide) (x : Expr s) : Expr t :=
  apply (.reshape s t h) rfl (args1 x)

/-- Copies of `x` along new leading dimensions `p`. -/
def broadcast (p : Shape) (x : Expr s) : Expr (p ++ s) := apply (.broadcast p s) rfl (args1 x)

/-- The lower triangle of a square matrix (entries `j ≤ i`); the others `0`. -/
def tril (a : Matrix n n) : Matrix n n := apply (.triangle [] n true) rfl (args1 a)

/-- The upper triangle of a square matrix (entries `i ≤ j`); the others `0`. -/
def triu (a : Matrix n n) : Matrix n n := apply (.triangle [] n false) rfl (args1 a)

/-- `x` above `y`. -/
def concat {a b : ℕ} (x : Expr (a :: s)) (y : Expr (b :: s)) : Expr ((a + b) :: s) :=
  apply (.concat a b s) rfl (args2 x y)

/-- `w` leading slices of `x` from offset `i` (clamped to fit). -/
def slice {w : ℕ} (x : Expr (n :: s)) (i : Idx) (h : w ≤ n := by omega) : Expr (w :: s) :=
  .op (.slice n w s h) ⟨0, by simp⟩ (fun _ => i) (args1 x)

/-- `x` with the leading slices from offset `i` (clamped) replaced by `y`. -/
def updateSlice {w : ℕ} (x : Expr (n :: s)) (i : Idx) (y : Expr (w :: s)) (h : w ≤ n := by omega) :
    Expr (n :: s) :=
  .op (.updateSlice n w s h) ⟨0, by simp⟩ (fun _ => i) (args2 x y)

/-- Row `i` of a matrix. -/
def row (a : Matrix m n) (i : Idx) (h : 1 ≤ m := by omega) : Matrix 1 n := slice a i h

/-- Column `j` of a matrix. -/
def col (a : Matrix m n) (j : Idx) (h : 1 ≤ n := by omega) : Matrix m 1 :=
  transpose (slice (transpose a) j h)

/-- The trace of a square matrix. -/
def trace (a : Matrix n n) : Scalar := sum (hadamard a (eye n))

/-- The Frobenius inner product `Σ aᵢⱼ bᵢⱼ`. -/
def dot (a b : Expr s) : Scalar := sum (hadamard a b)

/-- `Σ aᵢⱼ²`. -/
def normSq (a : Expr s) : Scalar := dot a a

/-- `s • A` for a scalar `s`. -/
instance : HSMul Scalar (Expr s) (Expr s) := ⟨fun c a => hadamard (List.append_nil s ▸ broadcast s c) a⟩

end Expr

/-! ## Loops and sharing -/

/-- The number of a loop or share variable (`0` for inputs). -/
def Name.localNum : Name → ℕ
  | .local k => k
  | .input _ => 0

mutual
/-- The largest loop/share variable number bound in `e`. -/
def Expr.maxLocal : {s : Shape} → Expr s → ℕ
  | _, .arg _ => 0
  | _, .op _ _ _ args => Exprs.maxLocal args
  | _, .share b v body => max b.localNum (max v.maxLocal body.maxLocal)
  | _, .loop _ _ x init step => max x.localNum (max init.maxLocal step.maxLocal)
  | _, .call _ args => Exprs.maxLocal args

def Exprs.maxLocal : {ss : List Shape} → Exprs ss → ℕ
  | _, .nil => 0
  | _, .cons e es => max e.maxLocal (Exprs.maxLocal es)
end

/-- `loop n init body`: from `init`, apply `body i X` for `i = 0, …, n - 1` (`X` the current
state). One `stablehlo.while` however large `n` is. -/
def loop {s : Shape} (n : ℕ) (init : Expr s) (body : Idx → Expr s → Expr s) : Expr s :=
  let k := (body (.var (.local 0)) (.arg (.local 0))).maxLocal + 1
  .loop n false (.local k) init (body (.var (.local k)) (.arg (.local k)))

/-- `loopDown n init body`: like `loop`, with `i = n - 1, …, 0`. -/
def loopDown {s : Shape} (n : ℕ) (init : Expr s) (body : Idx → Expr s → Expr s) : Expr s :=
  let k := (body (.var (.local 0)) (.arg (.local 0))).maxLocal + 1
  .loop n true (.local k) init (body (.var (.local k)) (.arg (.local k)))

/-- `share v body`: compute `v` once, use it in `body`. -/
def share {s t : Shape} (v : Expr t) (body : Expr t → Expr s) : Expr s :=
  let k := (body (.arg (.local 0))).maxLocal + 1
  .share (.local k) v (body (.arg (.local k)))

/-! ## Tracing, meaning, running -/

/-- Functions of tensors, traced with inputs `x₀, x₁, …`. -/
class Traceable (F : Type) (ins : outParam (List Shape)) (out : outParam Shape) where
  trace : F → ℕ → Expr out

instance {s : Shape} : Traceable (Expr s) [] s := ⟨fun e _ => e⟩

instance {s : Shape} {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] :
    Traceable (Expr s → F) (s :: ins) out :=
  ⟨fun f i => Traceable.trace (f (.arg (.input i))) (i + 1)⟩

/-- The traced program of `f`. -/
def trace {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F) : Expr out :=
  Traceable.trace f 0

/-- The names of inputs `i, i+1, …` in scope. -/
def inputNames : (ins : List Shape) → ℕ → NameMap (Shape.kinds ins)
  | [], _ => []
  | s :: ins, i => (.input i, ⟨.tensor s, .here⟩) :: (inputNames ins (i + 1)).rename (fun v => .there v)

/-- The program `f` compiles to (`none` if it reads a name it never bound, which programs written
with `loop`/`share` never do). -/
def compileFn {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F) :
    Option (Term (Shape.kinds ins) [out]) :=
  (trace f).compile _ (inputNames ins 0) fun _ _ v => some (.ret (.cons v .nil))

/-- Named values of inputs. -/
noncomputable def inputEnv : (ins : List Shape) → ℕ → Values ins → NEnv
  | [], _, _ => default
  | s :: ins, i, (v, vs) => (inputEnv ins (i + 1) vs).set s (.input i) v

/-- **What a program means**: the Mathlib function of its inputs' values. -/
noncomputable def meaning {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F)
    (xs : Values ins) : Value out :=
  (trace f).eval (inputEnv ins 0 xs)

/-- A function taking tensors of shapes `ins` one by one. -/
@[reducible] def Curried : List Shape → Type → Type
  | [], R => R
  | s :: ss, R => Tensor s → Curried ss R

def curry {R : Type} : (ins : List Shape) → (Tensors ins → R) → Curried ins R
  | [], f => f ()
  | _ :: ss, f => fun t => curry ss fun ts => f (t, ts)

/-- **Run a program on XLA**: `jit f A B …` (compiled once per program, then cached). -/
def jit {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F) :
    Curried ins (IO (Tensor out)) :=
  curry ins fun xs => do
    match compileFn f with
    | some t => return (← t.run xs).1
    | none => throw (IO.userError "axle: the program reads a name it never bound")

end Axle

namespace Axle

theorem inputNames_names : (ins : List Shape) → (i : ℕ) →
    ∀ e ∈ inputNames ins i, ∃ j, i ≤ j ∧ e.1 = .input j
  | [], _, _, he => by simp [inputNames] at he
  | s :: ins, i, e, he => by
    simp only [inputNames, List.mem_cons, NameMap.rename, List.mem_map] at he
    rcases he with rfl | ⟨e', he', rfl⟩
    · exact ⟨i, le_rfl, rfl⟩
    · obtain ⟨j, hj, h⟩ := inputNames_names ins (i + 1) e' he'
      exact ⟨j, by omega, h⟩

theorem inputNames_consistent : (ins : List Shape) → (i : ℕ) → (xs : Values ins) →
    (inputNames ins i).Consistent (inputEnv ins i xs) (Env.ofValues xs)
  | [], _, _ => fun _ he => by simp [inputNames] at he
  | s :: ins, i, (v, vs) => by
    intro e he
    simp only [inputNames, List.mem_cons] at he
    rcases he with rfl | he
    · show v = ((inputEnv ins (i + 1) vs).set s (.input i) v).val s (.input i)
      simp [NEnv.set]
    · have h1 := NameMap.Consistent.rename (Δ := Kind.tensor s :: Shape.kinds ins)
        (inputNames_consistent ins (i + 1) vs)
        (f := fun w => Var.there w) (ρ' := ((v, Env.ofValues vs) : Env (Kind.tensor s :: Shape.kinds ins)))
        (fun _ => rfl) e he
      simp only [NameMap.rename, List.mem_map] at he
      obtain ⟨e', he', rfl⟩ := he
      obtain ⟨j, hj, hn⟩ := inputNames_names ins (i + 1) e' he'
      obtain ⟨n, k, w⟩ := e'
      simp only at hn; subst hn
      cases k with
      | tensor t =>
        show _ = ((inputEnv ins (i + 1) vs).set s (.input i) v).val t (.input j)
        simp only [NEnv.set]
        rw [dif_neg (fun h => by simp at h; omega)]
        exact h1
      | counter => exact h1

/-- **What runs is what the program means.** If `f` compiles (it always does for programs written
with Axle's operations, `loop` and `share`), the compiled program — the one `jit` prints as
StableHLO — means `meaning f`. -/
theorem compileFn_meaning {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F)
    {t : Term (Shape.kinds ins) [out]} (h : compileFn f = some t) (xs : Values ins) :
    t.meaning (Env.ofValues xs) = Values.single (meaning f xs) :=
  Expr.compile_spec (trace f) _ _ _ (inputEnv ins 0 xs) _ Values.single
    (inputNames_consistent ins 0 xs) (fun _ _ _ _ t' _ ht' => by
      simp only [Option.some.injEq] at ht'; subst ht'; rfl) h

end Axle
