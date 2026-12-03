import Axle.Program.Expr

/-! # From expressions to StableHLO

`Expr.compile ft` turns an expression into a typed StableHLO program computing in the float type
`ft`: every operation becomes one StableHLO operation or a few, the expression's
variables become StableHLO variables, and a loop becomes a StableHLO loop. It fails (`none`) only for
a loop of `2³¹` steps or more, whose `i32` counter would overflow.

`Expr.compile_spec`: the StableHLO program means what the expression does. This is proven, once,
for all expressions, so the compiler is not trusted. -/

namespace Axle

open StableHLO

/-- The StableHLO type of a variable of kind `k`. -/
abbrev Kind.ty (ft : FloatType) : Kind → TensorType
  | .tensor s => StableHLO.ty ft s
  | .counter => .scalar .i32

/-- The StableHLO value of a variable of kind `k`: a tensor as it is, a counter as an `i32`. -/
def Kind.toVal (ft : FloatType) : (k : Kind) → k.Val → (k.ty ft).Val
  | .tensor _, v => v
  | .counter, n => fun _ => (n : ℤ)

/-- The values of tensors of shapes `ss`, as StableHLO values. -/
def ofVals (ft : FloatType) : {ss : List Shape} → Vals (ss.map (ty ft)) → Values ss
  | [], _ => ()
  | _ :: _, v => (v.1, ofVals ft v.2)

/-- Values of tensors, as StableHLO values. -/
def toVals (ft : FloatType) : {ss : List Shape} → Values ss → Vals (ss.map (ty ft))
  | [], _ => ()
  | _ :: _, vs => Vals.cons vs.1 (toVals ft vs.2)

/-- What comes after something with a result of type `t` in scope `Δ`: the rest of the program,
in a scope `Δ'` that extends `Δ`, from the variable holding the result. -/
abbrev Cont (Δ : Scope) (t : TensorType) (r : List TensorType) : Type :=
  (Δ' : Scope) → Ren Δ Δ' → Var Δ' t → Option (Prog Δ' r)

/-- `K` computes `Φ` of the result, in any scope that agrees with `ρ`. -/
def ContSpec {Δ : Scope} {t : TensorType} {r : List TensorType} (K : Cont Δ t r) (ρ : Vals Δ)
    (Φ : t.Val → Vals r) : Prop :=
  ∀ (Δ' : Scope) (f : Ren Δ Δ') (v : Var Δ' t) (ρ' : Vals Δ') (p : Prog Δ' r),
    Ren.Agrees f ρ ρ' → K Δ' f v = some p → p.meaning ρ' = Φ (v.get ρ')

/-! ## Operations -/

/-- Apply `o` to `xs`, then continue. -/
def op1 {Δ : Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
    (o : Op ins t) (xs : Args Δ ins) (K : Cont Δ t r) : Option (Prog Δ r) :=
  (K _ (fun v => .there v) .here).map (Prog.op o xs)

/-- Zero indices, `k` times. -/
def zeros {Δ : Scope} (z : Var Δ (.scalar .i32)) : (k : ℕ) → Args Δ (List.replicate k (.scalar .i32))
  | 0 => .nil
  | k + 1 => .cons z (zeros z k)

/-- The StableHLO of an operation, applied to `xs`, then `K`. -/
def FOp.emit (ft : FloatType) {Δ : Scope} {r : List TensorType} :
    {ins : List Shape} → {s : Shape} → FOp ins s → Args Δ (ins.map (ty ft)) →
    Cont Δ (ty ft s) r → Option (Prog Δ r)
  | _, _, .const s c, _, K => op1 (.constant (ty ft s) ⟨c.num, c.den⟩) .nil K
  | _, _, .eye n, _, K =>
    (K (ty ft [n, n] :: ty ft [n, n] :: ty ft [n, n] :: ⟨[n, n], .i1⟩ :: ⟨[n, n], .i32⟩ ::
        ⟨[n, n], .i32⟩ :: Δ) (fun w => .there (.there (.there (.there (.there (.there w))))))
        .here).map fun body =>
      .op (.iota [n, n] ⟨0, by simp⟩) .nil <|
      .op (.iota [n, n] ⟨1, by simp⟩) .nil <|
      .op (.compare .eq ⟨[n, n], .i32⟩) (.cons (.there .here) (.cons .here .nil)) <|
      .op (.constant (ty ft [n, n]) ⟨1, 1⟩) .nil <|
      .op (.constant (ty ft [n, n]) ⟨0, 1⟩) .nil <|
      .op (.select (ty ft [n, n])) (.cons (.there (.there .here)) (.cons (.there .here)
        (.cons .here .nil))) body
  | _, _, .unary f s, xs, K => op1 (.unary f ft s) xs K
  | _, _, .binary f s, xs, K => op1 (.binary f ft s) xs K
  | _, _, .broadcast s t, xs, K => op1 (.broadcast (.float ft) s t) xs K
  | _, _, .contract b m k n lt rt, xs, K => op1 (.dotGeneral ft b m k n lt rt) xs K
  | _, _, .transpose b s t, xs, K => op1 (.transpose (.float ft) b s t) xs K
  | _, _, .sum s t, .cons x .nil, K =>
    (K (ty ft s :: ty ft (s ++ []) :: ty ft (t ++ []) :: Δ) (fun w => .there (.there (.there w)))
        .here).map fun body =>
      .op (.constant (ty ft (t ++ [])) ⟨1, 1⟩) .nil <|
      .op (.dotGeneral ft [] s t [] false false) (.cons (.there x) (.cons .here .nil)) <|
      .op (.reshape (ty ft (s ++ [])) s (by simp [Shape.size])) (.cons .here .nil) body
  | _, _, .reshape s t h, xs, K => op1 (.reshape (ty ft s) t h) xs K

/-- Entry `k` (a counter) of the array `x`, then `K`. -/
def emitIndex (ft : FloatType) {Δ : Scope} {r : List TensorType} (n : ℕ) (s : Shape)
    (x : Var Δ (ty ft (n :: s))) (k : Var Δ (.scalar .i32)) (K : Cont Δ (ty ft s) r) :
    Option (Prog Δ r) :=
  (K (ty ft s :: ty ft (1 :: s) :: .scalar .i32 :: Δ) (fun w => .there (.there (.there w)))
      .here).map fun body =>
    .op (.constant (.scalar .i32) (0 : Int)) .nil <|
    .op (.dynamicSlice (.float ft) n s) (.cons (.there x) (.cons (.there k) (zeros .here s.length))) <|
    .op (.reshape (ty ft (1 :: s)) s (by simp [Shape.size])) (.cons .here .nil) body

/-! ## Variables -/

/-- Where the expression's variables `Γ` are, as StableHLO variables of the scope `Δ`. -/
abbrev VarMap (ft : FloatType) (Γ : Ctx) (Δ : Scope) : Type := ∀ {k : Kind}, Idx Γ k → Var Δ (k.ty ft)

/-- `σ`, with one more variable `x` in front. -/
def VarMap.cons {ft : FloatType} {Γ : Ctx} {Δ : Scope} {k : Kind} (x : Var Δ (k.ty ft))
    (σ : VarMap ft Γ Δ) : VarMap ft (k :: Γ) Δ
  | _, .here => x
  | _, .there y => σ y

/-- Each of the expression's variables, in `ρE`, has the value of its StableHLO variable, in `ρ`. -/
def VarMap.Agrees {ft : FloatType} {Γ : Ctx} {Δ : Scope} (σ : VarMap ft Γ Δ) (ρE : Env Γ)
    (ρ : Vals Δ) : Prop :=
  ∀ {k : Kind} (x : Idx Γ k), (σ x).get ρ = k.toVal ft (x.get ρE)

/-! ## Compiling -/

mutual

/-- **Compile an expression**, with its variables at `σ`, continuing with `K` on the variable holding
its value. -/
def Expr.compile (ft : FloatType) {r : List TensorType} : {Γc : Ctx} → {s : Shape} → Expr Γc s →
    (Γ : Scope) → VarMap ft Γc Γ → Cont Γ (ty ft s) r → Option (Prog Γ r)
  | _, _, .var x, Γ, σ, K => K Γ (fun v => v) (σ x)
  | _, _, .op o args, Γ, σ, K =>
    Exprs.compile ft args Γ σ fun _ f xs => o.emit ft xs fun Δ' g v => K Δ' (fun w => g (f w)) v
  | _, _, .index (n := n) (s := s) a i, Γ, σ, K =>
    a.compile ft Γ σ fun _ f x => emitIndex ft n s x (f (σ i)) fun Δ' g v => K Δ' (fun w => g (f w)) v
  | _, _, .share v body, Γ, σ, K =>
    v.compile ft Γ σ fun Δ f x =>
      body.compile ft Δ (VarMap.cons x fun y => f (σ y)) fun Δ' g y => K Δ' (fun w => g (f w)) y
  | _, s, .loop n init step, Γ, σ, K =>
    if n < 2 ^ 31 then
    init.compile ft Γ σ fun Δ f v => do
      let σs : VarMap ft (.counter :: .tensor s :: _) (.scalar .i32 :: ([ty ft s] ++ Δ)) :=
        VarMap.cons .here (VarMap.cons (.there .here) fun y => .there (.there (f (σ y))))
      let stepP ← step.compile ft _ σs fun _ _ y => some (.ret (.cons y .nil))
      let bodyP ← K ([ty ft s] ++ Δ) (fun w => .there (f w)) .here
      some (.loop n (.cons v .nil) stepP bodyP)
    else none

/-- Compile several expressions, continuing with their variables. -/
def Exprs.compile (ft : FloatType) {r : List TensorType} : {Γc : Ctx} → {ss : List Shape} →
    Exprs Γc ss → (Γ : Scope) → VarMap ft Γc Γ →
    ((Δ : Scope) → Ren Γ Δ → Args Δ (ss.map (ty ft)) → Option (Prog Δ r)) → Option (Prog Γ r)
  | _, _, .nil, Γ, _, K => K Γ (fun v => v) .nil
  | _, _, .cons e es, Γ, σ, K =>
    e.compile ft Γ σ fun Δ f x =>
      Exprs.compile ft es Δ (fun y => f (σ y)) fun Δ' g xs => K Δ' (fun v => g (f v)) (.cons (g x) xs)

end

/-- **Compile a body**: the program computing its results, with its variables at `σ`. -/
def Body.compile (ft : FloatType) : {Γc : Ctx} → {outs : List Shape} → Body Γc outs → (Γ : Scope) →
    VarMap ft Γc Γ → Option (Prog Γ (outs.map (ty ft)))
  | _, _, .ret es, Γ, σ => Exprs.compile ft es Γ σ fun _ _ xs => some (.ret xs)
  | _, _, .share v b, Γ, σ =>
    v.compile ft Γ σ fun Δ f x => b.compile ft Δ (VarMap.cons x fun y => f (σ y))

end Axle
