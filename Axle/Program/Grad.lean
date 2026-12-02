import Mathlib.Analysis.Calculus.FDeriv.Basic
import Axle.Program.Expr

/-! # Reverse-mode differentiation

`back f x e ct` is the backward pass of reverse-mode differentiation: from the cotangent `ct` of
the program `e`, the cotangent of the variable `x`. `e` has the variables `Γ` in scope, and `x` and
`ct` the variables `Δ`, into which `f` renames `Γ`. For a scalar program, with `ct` the constant
`1`, it is the gradient with respect to `x`. Each operation contributes its pullback, the transpose
of its derivative, and the backward pass applies them from the result back to the inputs.

It computes the cotangents of all variables in one sweep (`backK`), adding what each use of a
variable contributes to its cotangent (`Cot`). At a shared value it sweeps the body, shares the
cotangent of the value, and sweeps the value once with it. So each value and each cotangent is
computed once, and the backward pass grows in proportion to the program.

The backward pass is defined for programs made of operations and shared values (`Supported`), and the
theorem `back_gradient` (`Axle/Program/GradCorrect.lean`) proves that it computes the gradient
wherever every operation is differentiable at its inputs (`DiffAt`). -/

namespace Axle

open StableHLO

/-- The pullback of an entrywise function of one tensor `a`, applied to the cotangent `ct`: `ct`
times the derivative at `a`, entry by entry. -/
def pullUnary {Γ : Ctx} {s : Shape} : UnaryFn → Expr Γ s → Expr Γ s → Expr Γ s
  | .negate, _, ct => .un .negate ct
  | .abs, a, ct => .bin .multiply ct (.un .sign a)
  | .sqrt, a, ct => .bin .divide ct (.bin .multiply (.cst s 2) (.un .sqrt a))
  | .exponential, a, ct => .bin .multiply ct (.un .exponential a)
  | .sign, _, _ => .cst s 0

/-- The pullback of an entrywise function of two tensors to its first argument. -/
def pullLeft {Γ : Ctx} {s : Shape} : BinaryFn → Expr Γ s → Expr Γ s → Expr Γ s → Expr Γ s
  | .add, _, _, ct => ct
  | .subtract, _, _, ct => ct
  | .multiply, _, b, ct => .bin .multiply ct b
  | .divide, _, b, ct => .bin .divide ct b

/-- The pullback of an entrywise function of two tensors to its second argument. -/
def pullRight {Γ : Ctx} {s : Shape} : BinaryFn → Expr Γ s → Expr Γ s → Expr Γ s → Expr Γ s
  | .add, _, _, ct => ct
  | .subtract, _, _, ct => .un .negate ct
  | .multiply, a, _, ct => .bin .multiply ct a
  | .divide, a, b, ct => .un .negate (.bin .divide (.bin .multiply ct a) (.bin .multiply b b))

/-- What a transpose that keeps `q` and swaps `s` and `t` moves: nothing when `s` or `t` is empty,
which XLA does without moving any entry. -/
def transposeCost (q s t : Shape) : ℕ :=
  if s = [] ∨ t = [] then 0 else q.size * s.size * t.size

/-- The pullback of a contraction of `a` and `b` (`FOp.contract q m k n`) to `a`, given `b`: `ct`
contracted with `b` transposed, or if that moves fewer entries, `b` contracted with `ct` transposed,
transposed. -/
def pullContractLeft {Γ : Ctx} (q m k n : Shape) (b : Expr Γ (q ++ (k ++ n)))
    (ct : Expr Γ (q ++ (m ++ n))) : Expr Γ (q ++ (m ++ k)) :=
  if transposeCost q m n + transposeCost q k m < transposeCost q k n then
    .op (.transpose q k m) (.cons (.op (.contract q k n m)
      (.cons b (.cons (.op (.transpose q m n) (.cons ct .nil)) .nil))) .nil)
  else .op (.contract q m n k) (.cons ct (.cons (.op (.transpose q k n) (.cons b .nil)) .nil))

/-- The pullback of a contraction of `a` and `b` (`FOp.contract q m k n`) to `b`, given `a`: `a`
transposed contracted with `ct`, or if that moves fewer entries, `ct` transposed contracted with
`a`, transposed. -/
def pullContractRight {Γ : Ctx} (q m k n : Shape) (a : Expr Γ (q ++ (m ++ k)))
    (ct : Expr Γ (q ++ (m ++ n))) : Expr Γ (q ++ (k ++ n)) :=
  if transposeCost q m n + transposeCost q n k < transposeCost q m k then
    .op (.transpose q n k) (.cons (.op (.contract q n m k)
      (.cons (.op (.transpose q m n) (.cons ct .nil)) (.cons a .nil))) .nil)
  else .op (.contract q k m n) (.cons (.op (.transpose q m k) (.cons a .nil)) (.cons ct .nil))

/-- `c` if the variables `z` and `x` are the same, else `zero`: what a variable passes back to `x`. -/
def Idx.pick {α : Shape → Type} (zero : (s : Shape) → α s) : {Δ : Ctx} → {t s : Shape} →
    Idx Δ (.tensor t) → Idx Δ (.tensor s) → α t → α s
  | _, _, _, .here, .here, c => c
  | _, _, _, .there z, .there x, c => Idx.pick zero z x c
  | _, _, s, .here, .there _, _ => zero s
  | _, _, s, .there _, .here, _ => zero s

/-- The cotangents of the variables of `Γ` that hold tensors, as expressions with the variables
`Ξ` in scope. -/
abbrev Cot (Γ Ξ : Ctx) : Type := ∀ {s : Shape}, Idx Γ (.tensor s) → Expr Ξ s

/-- No cotangents: `0` for every variable. -/
def Cot.zero {Γ Ξ : Ctx} : Cot Γ Ξ := fun {s} _ => .cst s 0

/-- `h a` at the variable `y`, and `a` at every other: what adding to one cotangent changes. -/
def Idx.upd {α : Shape → Type} {t : Shape} (h : α t → α t) : {Γ : Ctx} → {s : Shape} →
    Idx Γ (.tensor t) → Idx Γ (.tensor s) → α s → α s
  | _, _, .here, .here, a => h a
  | _, _, .there y, .there z, a => Idx.upd h y z a
  | _, _, .here, .there _, a => a
  | _, _, .there _, .here, a => a

/-- The cotangents `G`, with `c` added to the cotangent of `y`. -/
def Cot.add {Γ Ξ : Ctx} {t : Shape} (G : Cot Γ Ξ) (y : Idx Γ (.tensor t)) (c : Expr Ξ t) : Cot Γ Ξ :=
  fun z => Idx.upd (fun a => .bin .add a c) y z (G z)

/-- The cotangents `G`, under one more binder, with the cotangent `0` for a variable bound there. -/
def Cot.ext {Γ Ξ : Ctx} {t : Shape} (G : Cot Γ Ξ) : Cot (.tensor t :: Γ) (.tensor t :: Ξ)
  | _, .here => .cst _ 0
  | _, .there y => (G y).weaken

/-- The cotangent of `x`, from the cotangents `G` of the variables `f` renames: the sum of those
of the variables `f` renames to `x`. -/
def Cot.collect {Δ Ξ : Ctx} {sx : Shape} (x : Idx Δ (.tensor sx)) :
    {Γ : Ctx} → Rename Γ Δ → Cot Γ Ξ → Expr Ξ sx
  | [], _, _ => .cst sx 0
  | .tensor _ :: _, f, G =>
    .bin .add (Idx.pick (fun s => .cst s 0) (f .here) x (G .here))
      (Cot.collect x (fun z => f (.there z)) (fun z => G (.there z)))
  | .counter :: _, f, G => Cot.collect x (fun z => f (.there z)) (fun z => G (.there z))

/-- What the backward pass passes on when it is done: the program built from the cotangents of
every variable, with more values shared in front (`Ξ'`, into which the renaming goes). -/
abbrev Then (Γ Ξ : Ctx) (r : Shape) : Type :=
  ∀ {Ξ' : Ctx}, Rename Ξ Ξ' → Cot Γ Ξ' → Expr Ξ' r

mutual

/-- **The backward pass**, in one sweep: the cotangents `G` of every variable of `e`, with what
the cotangent `ct` of `e` contributes added, passed to `K`. `e`'s variables are renamed by `f` into
those of `ct`. The backward pass of `share v body` sweeps `body`, shares the cotangent of the shared
value, and sweeps `v` once with it, so that each value and each cotangent is computed once. Programs
that are not made of operations alone (`Supported`) pass `G` on unchanged, and the compiler rejects
their gradient. -/
def backK {Γ Ξ : Ctx} {r : Shape} (f : Rename Γ Ξ) :
    {t : Shape} → Expr Γ t → Expr Ξ t → Cot Γ Ξ → Then Γ Ξ r → Expr Ξ r
  | _, .var y, ct, G, K => K (fun z => z) (Cot.add G y ct)
  | _, .op o args, ct, G, K => backOpK f o args ct G K
  | _, .index .., _, G, K => K (fun z => z) G
  | _, .share v body, ct, G, K =>
    .share (v.rename f) (backK (Rename.lift f) body ct.weaken (Cot.ext G) fun g G1 =>
      .share (G1 .here) (backK (fun y => .there (g (.there (f y)))) v (.var .here)
        (fun y => (G1 (.there y)).weaken) fun g' G2 => K (fun z => g' (.there (g (.there z)))) G2))
  | _, .loop .., _, G, K => K (fun z => z) G

/-- The backward pass through one operation applied to `args`. -/
def backOpK {Γ Ξ : Ctx} {r : Shape} (f : Rename Γ Ξ) :
    {ins : List Shape} → {t : Shape} → FOp ins t → Exprs Γ ins → Expr Ξ t → Cot Γ Ξ →
      Then Γ Ξ r → Expr Ξ r
  | _, _, .const .., _, _, G, K => K (fun z => z) G
  | _, _, .eye _, _, _, G, K => K (fun z => z) G
  | _, _, .unary g _, .cons a .nil, ct, G, K => backK f a (pullUnary g (a.rename f) ct) G K
  | _, _, .binary g _, .cons a (.cons b .nil), ct, G, K =>
    backK f a (pullLeft g (a.rename f) (b.rename f) ct) G fun h G1 =>
      backK (fun y => h (f y)) b ((pullRight g (a.rename f) (b.rename f) ct).rename h) G1
        fun h' G2 => K (fun z => h' (h z)) G2
  | _, _, .broadcast p t, .cons a .nil, ct, G, K =>
    backK f a (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil)) G K
  | _, _, .contract q m k n, .cons a (.cons b .nil), ct, G, K =>
    backK f a (pullContractLeft q m k n (b.rename f) ct) G fun h G1 =>
      backK (fun y => h (f y)) b ((pullContractRight q m k n (a.rename f) ct).rename h) G1
        fun h' G2 => K (fun z => h' (h z)) G2
  | _, _, .transpose q s t, .cons a .nil, ct, G, K =>
    backK f a (.op (.transpose q t s) (.cons ct .nil)) G K
  | _, _, .sum s t, .cons a .nil, ct, G, K =>
    backK f a (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil)) G K
  | _, _, .reshape s t h, .cons a .nil, ct, G, K =>
    backK f a (.op (.reshape t s h.symm) (.cons ct .nil)) G K

end

/-- **The backward pass**, the cotangent of `x`, given the cotangent `ct` of `e`, whose variables `f`
renames into those of `x` and `ct`: one sweep (`backK`) from no cotangents, read at `x`. -/
def back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) {t : Shape}
    (e : Expr Γ t) (ct : Expr Δ t) : Expr Δ sx :=
  backK f e ct Cot.zero fun _ G => Cot.collect x f G

mutual

/-- Programs made of operations on their variables, the ones `back` differentiates. -/
def Supported : {Γ : Ctx} → {t : Shape} → Expr Γ t → Bool
  | _, _, .var _ => true
  | _, _, .op _ args => SupportedArgs args
  | _, _, .index .. => false
  | _, _, .share v body => Supported v && Supported body
  | _, _, .loop .. => false

/-- Several supported programs. -/
def SupportedArgs : {Γ : Ctx} → {ss : List Shape} → Exprs Γ ss → Bool
  | _, _, .nil => true
  | _, _, .cons e es => Supported e && SupportedArgs es

end

/-- What an entrywise function needs at its inputs: to be differentiable there, once
(`Smoothness.once`) or twice over (`Smoothness.twice`). Negation, the exponential and every function
of two arguments but division need nothing. -/
structure Smoothness where
  /-- What an entrywise function of one argument needs at `y`. -/
  un : UnaryFn → ℝ → Prop
  /-- What an entrywise function of two arguments needs at `a` and `b`. -/
  bin : BinaryFn → ℝ → ℝ → Prop
  /-- Negation and the exponential need nothing. -/
  un_total : ∀ f y, f = .negate ∨ f = .exponential → un f y
  /-- Functions of two arguments other than division need nothing. -/
  bin_total : ∀ f a b, f ≠ .divide → bin f a b

mutual

/-- Every operation of `e` has what `c` asks at its inputs, in the environment `ρ`. -/
def DiffWith (c : Smoothness) : {Γ : Ctx} → Env Γ → {t : Shape} → Expr Γ t → Prop
  | _, _, _, .var _ => True
  | _, ρ, _, .op o args => DiffWithOp c ρ o args
  | _, _, _, .index .. => False
  | _, ρ, _, .share v body => DiffWith c ρ v ∧ DiffWith c (v.eval ρ, ρ) body
  | _, _, _, .loop .. => False

/-- One operation applied to `args` has what `c` asks at them, and so do the arguments. -/
def DiffWithOp (c : Smoothness) : {Γ : Ctx} → Env Γ → {ins : List Shape} → {t : Shape} →
    FOp ins t → Exprs Γ ins → Prop
  | _, _, _, _, .const .., _ => True
  | _, _, _, _, .eye _, _ => True
  | _, ρ, _, _, .unary f _, .cons a .nil => DiffWith c ρ a ∧ ∀ i, c.un f (a.eval ρ i)
  | _, ρ, _, _, .binary f _, .cons a (.cons b .nil) =>
    DiffWith c ρ a ∧ DiffWith c ρ b ∧ ∀ i, c.bin f (a.eval ρ i) (b.eval ρ i)
  | _, ρ, _, _, .broadcast .., .cons a .nil => DiffWith c ρ a
  | _, ρ, _, _, .contract .., .cons a (.cons b .nil) => DiffWith c ρ a ∧ DiffWith c ρ b
  | _, ρ, _, _, .transpose .., .cons a .nil => DiffWith c ρ a
  | _, ρ, _, _, .sum .., .cons a .nil => DiffWith c ρ a
  | _, ρ, _, _, .reshape .., .cons a .nil => DiffWith c ρ a

end

/-- The gradient of a function of tensors to a number: the partial derivative along each
position. -/
noncomputable def gradientOf {s : Shape} (φ : Value s → ℝ) (v : Value s) : Value s :=
  fun i => fderiv ℝ φ v (Pi.single i 1)

end Axle
