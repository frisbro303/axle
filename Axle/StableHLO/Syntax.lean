import Axle.StableHLO.Type

/-! # StableHLO programs, typed

A typed model of the fragment of StableHLO that Axle emits. A program (`Prog Γ r`) computes values
of types `r` from the values in scope, whose types are `Γ`. Every value is named, a variable is a
position in the scope, and each operation (`Op ins outs`) has the types of its operands and results
in its type. So a value of `Prog Γ r` is a well-typed StableHLO program by construction: operands
have the types their operation expects, and only values in scope are used.

Where StableHLO's operations take attributes that fix how dimensions line up (`dot_general`,
`transpose`, `reduce`, `broadcast_in_dim`), the model takes the shapes in blocks instead and derives
the attributes when printing, so that no invalid combination can be written.

What the operations compute is StableHLO's specification. The model has no semantics of its own:
the printer (`Axle/Trusted/Print.lean`) gives each constructor its StableHLO text. -/

namespace Axle.StableHLO

/-- The types of the values in scope, innermost first. -/
abbrev Scope := List TensorType

/-- A variable of type `t` in scope `Γ`: its position. -/
inductive Var : Scope → TensorType → Type
  /-- The innermost value in scope. -/
  | here {Γ : Scope} {t : TensorType} : Var (t :: Γ) t
  /-- A variable of the rest of the scope. -/
  | there {Γ : Scope} {t u : TensorType} : Var Γ t → Var (u :: Γ) t

/-- Operands: variables of the given types. -/
inductive Args (Γ : Scope) : List TensorType → Type
  /-- No operands. -/
  | nil : Args Γ []
  /-- One more operand, `v`, in front of `rest`. -/
  | cons {t : TensorType} {ts : List TensorType} (v : Var Γ t) (rest : Args Γ ts) : Args Γ (t :: ts)

/-- Entrywise operations of one operand. -/
inductive UnaryFn where
  /-- `stablehlo.negate`. -/
  | negate
  /-- `stablehlo.abs`. -/
  | abs
  /-- `stablehlo.sqrt`. -/
  | sqrt
  /-- `stablehlo.exponential`. -/
  | exponential
  deriving DecidableEq, Repr

/-- Entrywise operations of two operands. -/
inductive BinaryFn where
  /-- `stablehlo.add`. -/
  | add
  /-- `stablehlo.subtract`. -/
  | subtract
  /-- `stablehlo.multiply`. -/
  | multiply
  /-- `stablehlo.divide`. -/
  | divide
  deriving DecidableEq, Repr

/-- The comparisons of `stablehlo.compare`. -/
inductive CompareDir where
  /-- `=`. -/
  | eq
  /-- `≠`. -/
  | ne
  /-- `<`. -/
  | lt
  /-- `≤`. -/
  | le
  /-- `>`. -/
  | gt
  /-- `≥`. -/
  | ge
  deriving DecidableEq, Repr

/-- **StableHLO's operations**, with the types of their operands and of their results. -/
inductive Op : List TensorType → List TensorType → Type
  /-- `stablehlo.constant`: every entry the literal `x`. -/
  | constant (t : TensorType) (x : t.elem.Lit) : Op [] [t]
  /-- `stablehlo.iota`: each entry its position along dimension `dim`. -/
  | iota (s : Shape) (e : ElemType) (dim : Fin s.length) : Op [] [⟨s, e⟩]
  /-- An entrywise operation of one operand. -/
  | unary (f : UnaryFn) (t : TensorType) : Op [t] [t]
  /-- An entrywise operation of two operands of the same type. -/
  | binary (f : BinaryFn) (t : TensorType) : Op [t, t] [t]
  /-- `stablehlo.compare`, entrywise. Integers compare as signed, booleans as unsigned. -/
  | compare (d : CompareDir) (t : TensorType) : Op [t, t] [⟨t.shape, .i1⟩]
  /-- `stablehlo.select`: entrywise, the second operand where the first is true, else the
  third. -/
  | select (t : TensorType) : Op [⟨t.shape, .i1⟩, t, t] [t]
  /-- `stablehlo.broadcast_in_dim`: a tensor of shape `t` repeated over new leading
  dimensions `s`. -/
  | broadcast (e : ElemType) (s t : Shape) : Op [⟨t, e⟩] [⟨s ++ t, e⟩]
  /-- `stablehlo.dot_general` contracting the trailing dimensions `k` of the first operand with
  the leading dimensions `k` of the second (no batch dimensions). -/
  | dotGeneral (e : ElemType) (m k n : Shape) : Op [⟨m ++ k, e⟩, ⟨k ++ n, e⟩] [⟨m ++ n, e⟩]
  /-- `stablehlo.transpose` swapping the leading dimensions `s` with the trailing ones `t`. -/
  | transpose (e : ElemType) (s t : Shape) : Op [⟨s ++ t, e⟩] [⟨t ++ s, e⟩]
  /-- `stablehlo.reduce` of the trailing dimensions `t` with the entrywise `f`, from the initial
  value given by the second operand. -/
  | reduce (f : BinaryFn) (e : ElemType) (s t : Shape) : Op [⟨s ++ t, e⟩, .scalar e] [⟨s, e⟩]
  /-- `stablehlo.dynamic_slice` of one entry along the leading dimension: the slice of shape
  `1 :: s` that starts at the indices given by the other operands, one per dimension. -/
  | dynamicSlice (e : ElemType) (n : Nat) (s : Shape) :
      Op (⟨n :: s, e⟩ :: List.replicate (s.length + 1) (.scalar .i32)) [⟨1 :: s, e⟩]
  /-- `stablehlo.reshape` to a shape with as many entries. -/
  | reshape (t : TensorType) (s : Shape) (h : t.shape.size = s.size) : Op [t] [⟨s, t.elem⟩]

/-- **StableHLO programs.** `Prog Γ r`: from the values in scope `Γ`, compute values of types
`r`. -/
inductive Prog : Scope → List TensorType → Type
  /-- The result is the variables `xs`. -/
  | ret {Γ : Scope} {r : List TensorType} (xs : Args Γ r) : Prog Γ r
  /-- Apply `o` to `xs`; its results are new variables in `body`. -/
  | op {Γ : Scope} {ins outs r : List TensorType} (o : Op ins outs) (xs : Args Γ ins)
      (body : Prog (outs ++ Γ) r) : Prog Γ r
  /-- `stablehlo.while` from the state `init`: while `cond` holds of the state, `step` computes
  the next one. Both see the state in front of the enclosing scope, and so does `body`, with the
  final state. -/
  | whileLoop {Γ : Scope} {ts r : List TensorType} (init : Args Γ ts)
      (cond : Prog (ts ++ Γ) [.scalar .i1]) (step : Prog (ts ++ Γ) ts) (body : Prog (ts ++ Γ) r) :
      Prog Γ r

/-! ## Scopes -/

/-- A renaming from scope `Γ` to `Δ`: each variable of `Γ` as a variable of `Δ`. -/
abbrev Ren (Γ Δ : Scope) : Type := ∀ {t : TensorType}, Var Γ t → Var Δ t

/-- Operands, renamed. -/
def Args.rename {Γ Δ : Scope} (ρ : Ren Γ Δ) : {ts : List TensorType} → Args Γ ts → Args Δ ts
  | [], .nil => .nil
  | _ :: _, .cons v rest => .cons (ρ v) (rest.rename ρ)

/-- Operands `xs`, followed by `ys`. -/
def Args.append {Γ : Scope} : {ts us : List TensorType} → Args Γ ts → Args Γ us → Args Γ (ts ++ us)
  | [], _, .nil, ys => ys
  | _ :: _, _, .cons v rest, ys => .cons v (rest.append ys)

/-- The variables `ts` in front of the scope, as operands. -/
def Args.front : (ts : List TensorType) → {Γ : Scope} → Args (ts ++ Γ) ts
  | [], _ => .nil
  | _ :: ts, _ => .cons .here ((Args.front ts).rename .there)

/-- A variable at an equal type. -/
def Var.cast {Γ : Scope} {t u : TensorType} (h : t = u) (v : Var Γ t) : Var Γ u := h ▸ v

/-- The variables of the rest of the scope, past `ts`. -/
def Var.skip : (ts : List TensorType) → {Γ : Scope} → Ren Γ (ts ++ Γ)
  | [], _, _, v => v
  | _ :: ts, _, _, v => .there (Var.skip ts v)

end Axle.StableHLO
