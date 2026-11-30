import Axle.Program.Reads

/-! # Reverse-mode differentiation

`back x sx e ct` is the backward pass of reverse-mode differentiation: from the cotangent `ct` of
the program `e`, the cotangent of the variable `x` (of shape `sx`). For a scalar program,
with `ct` the constant `1`, it is the gradient with respect to `x`. Each operation contributes its
pullback, the transpose of its derivative, and the backward pass applies them from the result back
to the inputs.

The backward pass is defined for programs made of operations and shared values (`Supported`), and the
theorem `back_gradient` (`Axle/Program/GradCorrect.lean`) proves that it computes the gradient
wherever every operation is differentiable at its inputs (`Smooth`). -/

namespace Axle

open StableHLO

/-- The pullback of an entrywise function of one tensor `a`, applied to the cotangent `ct`: `ct`
times the derivative at `a`, entry by entry. -/
def pullUnary {s : Shape} : UnaryFn → Expr s → Expr s → Expr s
  | .negate, _, ct => .un .negate ct
  | .abs, a, ct => .bin .multiply ct (.un .sign a)
  | .sqrt, a, ct => .bin .divide ct (.bin .multiply (.cst s 2) (.un .sqrt a))
  | .exponential, a, ct => .bin .multiply ct (.un .exponential a)
  | .sign, _, _ => .cst s 0

/-- The pullback of an entrywise function of two tensors to its first argument. -/
def pullLeft {s : Shape} : BinaryFn → Expr s → Expr s → Expr s → Expr s
  | .add, _, _, ct => ct
  | .subtract, _, _, ct => ct
  | .multiply, _, b, ct => .bin .multiply ct b
  | .divide, _, b, ct => .bin .divide ct b

/-- The pullback of an entrywise function of two tensors to its second argument. -/
def pullRight {s : Shape} : BinaryFn → Expr s → Expr s → Expr s → Expr s
  | .add, _, _, ct => ct
  | .subtract, _, _, ct => .un .negate ct
  | .multiply, a, _, ct => .bin .multiply ct a
  | .divide, a, b, ct => .un .negate (.bin .divide (.bin .multiply ct a) (.bin .multiply b b))

mutual

/-- **The backward pass**, the cotangent of `x : sx`, given the cotangent `ct` of `e`. Programs
that are not made of operations alone (`Supported`) get `0`, and the compiler rejects their
gradient. -/
def back (x : Ident) (sx : Shape) : {t : Shape} → Expr t → Expr t → Expr sx
  | t, .arg n, ct => if h : t = sx ∧ n = x then h.1 ▸ ct else .cst sx 0
  | _, .op o args, ct => backOp x sx o args ct
  | _, .index .., _ => .cst sx 0
  | _, .share (t := t) b v body, ct =>
    if t = sx ∧ b = x then .cst sx 0
    else .share b v (.bin .add (back x sx body ct) (back x sx v (back b t body ct)))
  | _, .loop .., _ => .cst sx 0

/-- The backward pass through one operation applied to `args`. -/
def backOp (x : Ident) (sx : Shape) : {ins : List Shape} → {t : Shape} → FOp ins t → Exprs ins →
    Expr t → Expr sx
  | _, _, .const .., _, _ => .cst sx 0
  | _, _, .eye _, _, _ => .cst sx 0
  | _, _, .unary f _, .cons a .nil, ct => back x sx a (pullUnary f a ct)
  | _, _, .binary f _, .cons a (.cons b .nil), ct =>
    .bin .add (back x sx a (pullLeft f a b ct)) (back x sx b (pullRight f a b ct))
  | _, _, .broadcast p t, .cons a .nil, ct =>
    back x sx a (.op (.sum t p) (.cons (.op (.transpose [] p t) (.cons ct .nil)) .nil))
  | _, _, .contract q m k n, .cons a (.cons b .nil), ct =>
    .bin .add
      (back x sx a (.op (.contract q m n k)
        (.cons ct (.cons (.op (.transpose q k n) (.cons b .nil)) .nil))))
      (back x sx b (.op (.contract q k m n)
        (.cons (.op (.transpose q m k) (.cons a .nil)) (.cons ct .nil))))
  | _, _, .transpose q s t, .cons a .nil, ct => back x sx a (.op (.transpose q t s) (.cons ct .nil))
  | _, _, .sum s t, .cons a .nil, ct =>
    back x sx a (.op (.transpose [] t s) (.cons (.op (.broadcast t s) (.cons ct .nil)) .nil))
  | _, _, .reshape s t h, .cons a .nil, ct => back x sx a (.op (.reshape t s h.symm) (.cons ct .nil))

end

mutual

/-- Programs made of operations on inputs, the ones `back` differentiates. -/
def Supported : {t : Shape} → Expr t → Bool
  | _, .arg _ => true
  | _, .op _ args => SupportedArgs args
  | _, .index .. => false
  | _, .share _ v body => Supported v && Supported body
  | _, .loop .. => false

/-- Several supported programs. -/
def SupportedArgs : {ss : List Shape} → Exprs ss → Bool
  | _, .nil => true
  | _, .cons e es => Supported e && SupportedArgs es

end

mutual

/-- Every operation of `e` is differentiable at its inputs, in the environment `ρ`: no absolute
value, square root or sign of `0`, and no division by `0`. -/
def Smooth (ρ : NEnv) : {t : Shape} → Expr t → Prop
  | _, .arg _ => True
  | _, .op o args => SmoothOp ρ o args
  | _, .index .. => False
  | _, .share (t := t) b v body => Smooth ρ v ∧ Smooth (ρ.set t b (v.eval ρ)) body
  | _, .loop .. => False

/-- One operation applied to `args` is differentiable at them, and so are the arguments. -/
def SmoothOp (ρ : NEnv) : {ins : List Shape} → {t : Shape} → FOp ins t → Exprs ins → Prop
  | _, _, .const .., _ => True
  | _, _, .eye _, _ => True
  | _, _, .unary f _, .cons a .nil =>
    Smooth ρ a ∧ (f = .abs ∨ f = .sqrt ∨ f = .sign → ∀ i, a.eval ρ i ≠ 0)
  | _, _, .binary f _, .cons a (.cons b .nil) =>
    Smooth ρ a ∧ Smooth ρ b ∧ (f = .divide → ∀ i, b.eval ρ i ≠ 0)
  | _, _, .broadcast .., .cons a .nil => Smooth ρ a
  | _, _, .contract .., .cons a (.cons b .nil) => Smooth ρ a ∧ Smooth ρ b
  | _, _, .transpose .., .cons a .nil => Smooth ρ a
  | _, _, .sum .., .cons a .nil => Smooth ρ a
  | _, _, .reshape .., .cons a .nil => Smooth ρ a

end

mutual

/-- The variables `e` binds, with `share` or `loop`. -/
def Expr.binders : {s : Shape} → Expr s → List (Shape × Ident)
  | _, .arg _ => []
  | _, .op _ args => Exprs.binders args
  | _, .index a _ => a.binders
  | _, .share (t := t) b v body => (t, b) :: (v.binders ++ body.binders)
  | s, .loop _ x init step => (s, x) :: (init.binders ++ step.binders)

/-- The variables several expressions bind. -/
def Exprs.binders : {ss : List Shape} → Exprs ss → List (Shape × Ident)
  | _, .nil => []
  | _, .cons e es => e.binders ++ Exprs.binders es

end

/-- `e` binds each variable once, and reads none of them outside the `share` that binds it, as the
programs the reifier builds do with their fresh names. The backward pass of `share` relies on it. -/
def WellBound {s : Shape} (e : Expr s) : Bool :=
  e.binders.Nodup && e.binders.all fun q => !e.reads q.1 q.2

/-- The gradient of a function of tensors to a number: the partial derivative along each
position. -/
noncomputable def gradientOf {s : Shape} (φ : Value s → ℝ) (v : Value s) : Value s :=
  fun i => fderiv ℝ φ v (Pi.single i 1)

end Axle
