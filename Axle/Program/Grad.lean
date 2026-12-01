import Mathlib.Analysis.Calculus.FDeriv.Basic
import Axle.Program.Expr

/-! # Reverse-mode differentiation

`back f x e ct` is the backward pass of reverse-mode differentiation: from the cotangent `ct` of
the program `e`, the cotangent of the variable `x`. `e` has the variables `Γ` in scope, and `x` and
`ct` the variables `Δ`, into which `f` renames `Γ`, so that the backward pass of a shared value
continues under its binder. For a scalar program,
with `ct` the constant `1`, it is the gradient with respect to `x`. Each operation contributes its
pullback, the transpose of its derivative, and the backward pass applies them from the result back
to the inputs.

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

/-- `c` if the variables `z` and `x` are the same, else `zero`: what a variable passes back to `x`. -/
def Idx.pick {α : Shape → Type} (zero : (s : Shape) → α s) : {Δ : Ctx} → {t s : Shape} →
    Idx Δ (.tensor t) → Idx Δ (.tensor s) → α t → α s
  | _, _, _, .here, .here, c => c
  | _, _, _, .there z, .there x, c => Idx.pick zero z x c
  | _, _, s, .here, .there _, _ => zero s
  | _, _, s, .there _, .here, _ => zero s

mutual

/-- **The backward pass**, the cotangent of `x`, given the cotangent `ct` of `e`, whose variables `f`
renames into those of `x` and `ct`. Programs that are not made of operations alone (`Supported`)
get `0`, and the compiler rejects their gradient. -/
def back {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) :
    {t : Shape} → Expr Γ t → Expr Δ t → Expr Δ sx
  | _, .var y, ct => Idx.pick (fun s => Expr.cst s 0) (f y) x ct
  | _, .op o args, ct => backOp f x o args ct
  | _, .index .., _ => .cst sx 0
  | _, .share v body, ct =>
    .share (v.rename f) (.bin .add (back (Rename.lift f) (.there x) body ct.weaken)
      (back (fun y => .there (f y)) (.there x) v (back (Rename.lift f) .here body ct.weaken)))
  | _, .loop .., _ => .cst sx 0

/-- The backward pass through one operation applied to `args`. -/
def backOp {Γ Δ : Ctx} {sx : Shape} (f : Rename Γ Δ) (x : Idx Δ (.tensor sx)) :
    {ins : List Shape} → {t : Shape} → FOp ins t → Exprs Γ ins → Expr Δ t → Expr Δ sx
  | _, _, .const .., _, _ => .cst sx 0
  | _, _, .eye _, _, _ => .cst sx 0
  | _, _, .unary g _, .cons a .nil, ct => back f x a (pullUnary g (a.rename f) ct)
  | _, _, .binary g _, .cons a (.cons b .nil), ct =>
    .bin .add (back f x a (pullLeft g (a.rename f) (b.rename f) ct))
      (back f x b (pullRight g (a.rename f) (b.rename f) ct))
  | _, _, .broadcast p t, .cons a .nil, ct =>
    back f x a (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil))
  | _, _, .contract q m k n, .cons a (.cons b .nil), ct =>
    .bin .add
      (back f x a (.op (.contract q m n k)
        (.cons ct (.cons (.op (.transpose q k n) (.cons (b.rename f) .nil)) .nil))))
      (back f x b (.op (.contract q k m n)
        (.cons (.op (.transpose q m k) (.cons (a.rename f) .nil)) (.cons ct .nil))))
  | _, _, .transpose q s t, .cons a .nil, ct => back f x a (.op (.transpose q t s) (.cons ct .nil))
  | _, _, .sum s t, .cons a .nil, ct =>
    back f x a (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil))
  | _, _, .reshape s t h, .cons a .nil, ct => back f x a (.op (.reshape t s h.symm) (.cons ct .nil))

end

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

mutual

/-- **Every operation of `e` is differentiable at its inputs**, in the environment `ρ`, as Mathlib
defines it (`DifferentiableAt`). Only entrywise functions can fail to be, `|x|`, `Real.sqrt x` and
`sign x` where `x = 0`, and `x / y` where `y = 0`. The others are differentiable everywhere. -/
def DiffAt : {Γ : Ctx} → Env Γ → {t : Shape} → Expr Γ t → Prop
  | _, _, _, .var _ => True
  | _, ρ, _, .op o args => DiffAtOp ρ o args
  | _, _, _, .index .. => False
  | _, ρ, _, .share v body => DiffAt ρ v ∧ DiffAt (v.eval ρ, ρ) body
  | _, _, _, .loop .. => False

/-- One operation applied to `args` is differentiable at them, and so are the arguments. -/
def DiffAtOp : {Γ : Ctx} → Env Γ → {ins : List Shape} → {t : Shape} → FOp ins t → Exprs Γ ins → Prop
  | _, _, _, _, .const .., _ => True
  | _, _, _, _, .eye _, _ => True
  | _, ρ, _, _, .unary f _, .cons a .nil =>
    DiffAt ρ a ∧ ∀ i, DifferentiableAt ℝ f.eval (a.eval ρ i)
  | _, ρ, _, _, .binary f _, .cons a (.cons b .nil) =>
    DiffAt ρ a ∧ DiffAt ρ b ∧
      ∀ i, DifferentiableAt ℝ (fun p : ℝ × ℝ => f.eval p.1 p.2) (a.eval ρ i, b.eval ρ i)
  | _, ρ, _, _, .broadcast .., .cons a .nil => DiffAt ρ a
  | _, ρ, _, _, .contract .., .cons a (.cons b .nil) => DiffAt ρ a ∧ DiffAt ρ b
  | _, ρ, _, _, .transpose .., .cons a .nil => DiffAt ρ a
  | _, ρ, _, _, .sum .., .cons a .nil => DiffAt ρ a
  | _, ρ, _, _, .reshape .., .cons a .nil => DiffAt ρ a

end

/-- The gradient of a function of tensors to a number: the partial derivative along each
position. -/
noncomputable def gradientOf {s : Shape} (φ : Value s → ℝ) (v : Value s) : Value s :=
  fun i => fderiv ℝ φ v (Pi.single i 1)

end Axle
