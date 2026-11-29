import Axle.Trace.Correct
import Axle.Trace.Grad

/-! # Tracing

Running a program on traced tensors (`Tracer s`) builds the expression it computes, as JAX's tracing
does. `meaning f` is what the traced program computes, and `compileFn_meaning` proves that the
StableHLO program it compiles to computes the same. A program written against `ArrayOps` has the
same meaning on exact values (`Value`), by definition. -/

namespace Axle

open StableHLO

/-- A traced tensor of shape `s`: the expression it was computed by. Programs written against
`ArrayOps` are traced by running them on `Tracer`. -/
abbrev Tracer (s : Shape) := Expr s

/-- A traced loop counter. -/
structure Ctr where
  /-- The counter's name. -/
  name : Ident

/-! ## Loops and sharing -/

/-- The number of a loop or share variable (`0` for inputs). -/
def Ident.localNum : Ident → ℕ
  | .local k => k
  | .input _ => 0

mutual
/-- The largest loop or share variable bound in `e`. -/
def Expr.maxLocal : {s : Shape} → Expr s → ℕ
  | _, .arg _ => 0
  | _, .op _ args => Exprs.maxLocal args
  | _, .index a i => max a.maxLocal i.localNum
  | _, .share b v body => max b.localNum (max v.maxLocal body.maxLocal)
  | _, .loop _ x init step => max x.localNum (max init.maxLocal step.maxLocal)

/-- The largest loop or share variable bound in `es`. -/
def Exprs.maxLocal : {ss : List Shape} → Exprs ss → ℕ
  | _, .nil => 0
  | _, .cons e es => max e.maxLocal (Exprs.maxLocal es)
end

/-- A traced loop: the step is traced once, with a fresh name for the counter and the state. -/
def Tracer.loop {s : Shape} (n : ℕ) (init : Tracer s) (body : Ctr → Tracer s → Tracer s) :
    Tracer s :=
  let k := Expr.maxLocal (body ⟨.local 0⟩ (Expr.arg (.local 0))) + 1
  Expr.loop n (.local k) init (body ⟨.local k⟩ (Expr.arg (.local k)))

/-- A traced shared value: `v` is named, with a fresh name, and computed once. -/
def Tracer.share {s t : Shape} (v : Tracer t) (body : Tracer t → Tracer s) : Tracer s :=
  let k := Expr.maxLocal (body (Expr.arg (.local 0))) + 1
  Expr.share (.local k) v (body (Expr.arg (.local k)))

/-! ## Tracing and meaning -/

/-- Functions of traced tensors, traced with inputs `x₀, x₁, …`. -/
class Traceable (F : Type) (ins : outParam (List Shape)) (out : outParam Shape) where
  /-- Trace with inputs numbered from `i`. -/
  trace : F → ℕ → Expr out

instance {s : Shape} : Traceable (Tracer s) [] s := ⟨fun e _ => e⟩

instance {s : Shape} {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] :
    Traceable (Tracer s → F) (s :: ins) out :=
  ⟨fun f i => Traceable.trace (f (.arg (.input i))) (i + 1)⟩

/-- The traced program of `f`. -/
def trace {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (f : F) : Expr out :=
  Traceable.trace f 0

/-- Named values of inputs. -/
noncomputable def inputEnv : (ins : List Shape) → ℕ → Values ins → NEnv
  | [], _, _ => default
  | s :: ins, i, vs => (inputEnv ins (i + 1) vs.2).set s (.input i) vs.1

/-- What a program computes from the values of all its inputs. -/
noncomputable def meaningAt {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (f : F) (xs : Values ins) : Value out :=
  (trace f).eval (inputEnv ins 0 xs)

/-- Functions of values of shapes `ins`, taking them one by one. -/
@[reducible] def ValueFn : List Shape → Type → Type
  | [], R => R
  | s :: ss, R => Value s → ValueFn ss R

/-- A function of several values, taking them one by one. -/
def ValueFn.curry {R : Type} : (ins : List Shape) → (Values ins → R) → ValueFn ins R
  | [], f => f ()
  | _ :: ss, f => fun v => ValueFn.curry ss fun vs => f (v, vs)

/-- A function of several values, taking them all at once. -/
def ValueFn.uncurry {R : Type} : (ins : List Shape) → ValueFn ins R → Values ins → R
  | [], f, _ => f
  | _ :: ss, f, vs => ValueFn.uncurry ss (f vs.1) vs.2

theorem ValueFn.uncurry_curry {R : Type} : (ins : List Shape) → (g : Values ins → R) →
    (xs : Values ins) → ValueFn.uncurry ins (ValueFn.curry ins g) xs = g xs
  | [], _, _ => rfl
  | _ :: ss, g, xs => ValueFn.uncurry_curry ss (fun vs => g (xs.1, vs)) xs.2

/-- **What a traced program means**: the function of its inputs' values, `meaning f A x …`. For a
program written against `ArrayOps`, it is the program itself on exact values. -/
noncomputable def meaning {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (f : F) : ValueFn ins (Value out) :=
  ValueFn.curry ins (meaningAt f)

/-! ## Gradients -/

/-- Several arrays of shapes `ss`, one after another. -/
def Arrays (A : Shape → Type) : List Shape → Type
  | [] => Unit
  | s :: ss => A s × Arrays A ss

/-- Several exact values as `Values`. -/
def Arrays.toValues : {ss : List Shape} → Arrays Value ss → Values ss
  | [], _ => ()
  | _ :: _, (v, vs) => (v, Arrays.toValues vs)

/-- Functions of arrays of shapes `ss`, taking them one by one. -/
@[reducible] def ArraysFn (A : Shape → Type) : List Shape → Type → Type
  | [], R => R
  | s :: ss, R => A s → ArraysFn A ss R

/-- A function of several arrays, taking them one by one. -/
def ArraysFn.curry {A : Shape → Type} {R : Type} : (ss : List Shape) → (Arrays A ss → R) →
    ArraysFn A ss R
  | [], f => f ()
  | _ :: ss, f => fun a => ArraysFn.curry ss fun as => f (a, as)

/-- A function of several arrays, taking them all at once. -/
def ArraysFn.uncurry {A : Shape → Type} {R : Type} : (ss : List Shape) → ArraysFn A ss R →
    Arrays A ss → R
  | [], f, _ => f
  | _ :: ss, f, as => ArraysFn.uncurry ss (f as.1) as.2

theorem ArraysFn.uncurry_curry {A : Shape → Type} {R : Type} : (ss : List Shape) →
    (g : Arrays A ss → R) → (as : Arrays A ss) → ArraysFn.uncurry ss (ArraysFn.curry ss g) as = g as
  | [], _, _ => rfl
  | _ :: ss, g, as => ArraysFn.uncurry_curry ss (fun bs => g (as.1, bs)) as.2

/-- The largest local name in several traced programs. -/
def Arrays.maxLocal : {ss : List Shape} → Arrays Tracer ss → ℕ
  | [], _ => 0
  | _ :: _, (e, es) => max (Expr.maxLocal e) (Arrays.maxLocal es)

/-- The backward pass of a scalar program `e` of inputs `s :: cs`, with respect to input `0`, or
`none` if `e` is not made of operations. -/
def gradBody {s : Shape} (e : Expr []) : Option (Expr s) :=
  if Supported e then some (back (.input 0) s e (.cst [] 1)) else none

/-- `body` with inputs `i, i+1, …` bound to the locals `k, k+1, …`. -/
def bindInputs {t : Shape} : (ins : List Shape) → ℕ → ℕ → Expr t → Expr t
  | [], _, _, body => body
  | s :: ss, i, k, body => .share (.input i) (Expr.arg (s := s) (.local k)) (bindInputs ss (i + 1) (k + 1) body)

/-- `body` with the locals `k, k+1, …` bound to `xs`. -/
def bindLocals {t : Shape} : (ins : List Shape) → Arrays Tracer ins → ℕ → Expr t → Expr t
  | [], _, _, body => body
  | _ :: ss, (x, xs), k, body => .share (.local k) x (bindLocals ss xs (k + 1) body)

/-- A traced gradient: `xs` computed, then bound to the inputs of the backward pass of `e`. If
`e` is not made of operations, a reference to a name that is never bound, so that compiling
fails. -/
def Tracer.grad {s : Shape} {cs : List Shape} (e : Expr []) (xs : Arrays Tracer (s :: cs)) :
    Tracer s :=
  match gradBody (s := s) e with
  | some body =>
    let k := Arrays.maxLocal xs + 1
    bindLocals (s :: cs) xs k (bindInputs (s :: cs) 0 k body)
  | none => Expr.arg (.local 0)

/-- What a traced gradient computes at the exact values `xs`: the backward pass of `e`, with its
inputs bound to `xs`. -/
noncomputable def Tracer.gradValue {s : Shape} {cs : List Shape} (e : Expr [])
    (xs : Values (s :: cs)) : Value s :=
  match gradBody (s := s) e with
  | some body => body.eval (inputEnv (s :: cs) 0 xs)
  | none => (default : NEnv).val s (.local 0)

/-! ## Compiling -/

/-- The names of inputs `i, i+1, …` in scope. -/
def inputNames (ft : FloatType) : (ins : List Shape) → ℕ → NameMap ft (ins.map (ty ft))
  | [], _ => []
  | s :: ins, i =>
    (.input i, ⟨.tensor s, .here⟩) :: (inputNames ft ins (i + 1)).rename (fun v => .there v)

/-- **The StableHLO program** `f` compiles to, computing in `ft` (`none` if it reads a name it
never bound, which programs written with Axle's API never do). -/
def compileFn {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out] (ft : FloatType)
    (f : F) : Option (Prog (ins.map (ty ft)) [ty ft out]) :=
  (trace f).compile ft _ (inputNames ft ins 0) fun _ _ v => some (.ret (.cons v .nil))

/-- Values of tensors, as StableHLO values. -/
def toVals (ft : FloatType) : {ss : List Shape} → Values ss → Vals (ss.map (ty ft))
  | [], _ => ()
  | _ :: _, vs => Vals.cons vs.1 (toVals ft vs.2)

theorem inputNames_names (ft : FloatType) : (ins : List Shape) → (i : ℕ) →
    ∀ e ∈ inputNames ft ins i, ∃ j, i ≤ j ∧ e.1 = .input j
  | [], _, _, he => by simp [inputNames] at he
  | s :: ins, i, e, he => by
    simp only [inputNames, List.mem_cons, NameMap.rename, List.mem_map] at he
    rcases he with rfl | ⟨e', he', rfl⟩
    · exact ⟨i, le_rfl, rfl⟩
    · obtain ⟨j, hj, h⟩ := inputNames_names ft ins (i + 1) e' he'
      exact ⟨j, by omega, h⟩

theorem inputNames_consistent (ft : FloatType) : (ins : List Shape) → (i : ℕ) → (xs : Values ins) →
    (inputNames ft ins i).Consistent (inputEnv ins i xs) (toVals ft xs)
  | [], _, _ => fun _ he => by simp [inputNames] at he
  | s :: ins, i, xs => by
    intro e he
    simp only [inputNames, List.mem_cons] at he
    rcases he with rfl | he
    · show xs.1 = ((inputEnv ins (i + 1) xs.2).set s (.input i) xs.1).val s (.input i)
      simp [NEnv.set]
    · have h1 := NameMap.Consistent.rename (inputNames_consistent ft ins (i + 1) xs.2)
        (f := fun w => Var.there w) (ρ' := toVals ft (ss := s :: ins) xs) (fun _ => rfl) e he
      simp only [NameMap.rename, List.mem_map] at he
      obtain ⟨e', he', rfl⟩ := he
      obtain ⟨j, hj, hn⟩ := inputNames_names ft ins (i + 1) e' he'
      obtain ⟨n, k, w⟩ := e'
      simp only at hn
      subst hn
      cases k with
      | tensor t =>
        show _ = ((inputEnv ins (i + 1) xs.2).set s (.input i) xs.1).val t (.input j)
        simp only [NEnv.set]
        split_ifs with h
        · exact absurd h.2 (by simp; omega)
        · exact h1
      | counter => exact h1

/-- **What runs is what the program means.** If `f` compiles (it always does for programs written
with Axle's API), the StableHLO program it compiles to, the one `jit` runs, computes `meaning f`
(here `meaningAt f`, its form on all inputs at once). -/
theorem compileFn_meaning {F : Type} {ins : List Shape} {out : Shape} [Traceable F ins out]
    (ft : FloatType) (f : F) {p : Prog (ins.map (ty ft)) [ty ft out]} (h : compileFn ft f = some p)
    (xs : Values ins) : p.meaning (toVals ft xs) = Vals.single (meaningAt f xs) :=
  Expr.compile_spec (trace f) _ _ _ (inputEnv ins 0 xs) _ (fun V => Vals.single V)
    (inputNames_consistent ft ins 0 xs) (fun _ _ _ _ p' _ hp' => by
      simp only [Option.some.injEq] at hp'
      subst hp'
      rfl) h

end Axle
