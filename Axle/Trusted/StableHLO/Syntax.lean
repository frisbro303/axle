import Axle.Trusted.StableHLO.Type

/-! # StableHLO programs, typed

A typed model of the fragment of StableHLO that Axle emits. A program (`Prog Γ r`) computes values
of types `r` from the values in scope, whose types are `Γ`. Every value is named, a variable is a
position in the scope, and each operation (`Op ins t`) has the types of its operands and of its
result in its type. So a value of `Prog Γ r` is a well-typed StableHLO program by construction:
operands have the types their operation expects, and only values in scope are used.

Where StableHLO's operations take attributes that fix how dimensions line up (`dot_general`,
`transpose`, `reduce`, `broadcast_in_dim`), the model takes the shapes in blocks instead and derives
the attributes when printing, so that no invalid combination can be written. Loops are counted:
`loop n` runs its step `n` times, and prints as a `stablehlo.while` with an `i32` counter.

What is trusted: each constructor of `Op` is the StableHLO operation its docstring names, with the
operands, attributes and types it describes.

The exact meaning of programs is `Prog.meaning` (`Axle/Trusted/Semantics/`). The printer
(`Axle/Trusted/Print.lean`) gives each constructor its StableHLO text. -/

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

/-- Entrywise operations of one float operand. -/
inductive UnaryFn where
  /-- `stablehlo.negate`. -/
  | negate
  /-- `stablehlo.abs`. -/
  | abs
  /-- `stablehlo.sqrt`. -/
  | sqrt
  /-- `stablehlo.exponential`. -/
  | exponential
  /-- `stablehlo.sign`: `-1`, `0` or `1`. -/
  | sign
  deriving DecidableEq, Repr

/-- Entrywise operations of two float operands. -/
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

/-- The reductions of `stablehlo.reduce`. -/
inductive ReduceFn where
  /-- Sum, with `stablehlo.add`. -/
  | add
  deriving DecidableEq, Repr

/-- The comparisons of `stablehlo.compare`. -/
inductive CompareDir where
  /-- `=`. -/
  | eq
  deriving DecidableEq, Repr

/-- **StableHLO's operations**, with the types of their operands and of their result. -/
inductive Op : List TensorType → TensorType → Type
  /-- `stablehlo.constant`: every entry the literal `x`. -/
  | constant (t : TensorType) (x : t.elem.Lit) : Op [] t
  /-- `stablehlo.iota`: each entry its position along dimension `dim`. -/
  | iota (s : Shape) (dim : Fin s.length) : Op [] ⟨s, .i32⟩
  /-- An entrywise operation of one float operand. -/
  | unary (f : UnaryFn) (ft : FloatType) (s : Shape) : Op [⟨s, .float ft⟩] ⟨s, .float ft⟩
  /-- An entrywise operation of two float operands of the same type. -/
  | binary (f : BinaryFn) (ft : FloatType) (s : Shape) :
      Op [⟨s, .float ft⟩, ⟨s, .float ft⟩] ⟨s, .float ft⟩
  /-- `stablehlo.compare`, entrywise. Integers compare as signed, booleans as unsigned. -/
  | compare (d : CompareDir) (t : TensorType) : Op [t, t] ⟨t.shape, .i1⟩
  /-- `stablehlo.select`: entrywise, the second operand where the first is true, else the
  third. -/
  | select (t : TensorType) : Op [⟨t.shape, .i1⟩, t, t] t
  /-- `stablehlo.broadcast_in_dim`: a tensor of shape `t` repeated over new leading
  dimensions `s`. -/
  | broadcast (e : ElemType) (s t : Shape) : Op [⟨t, e⟩] ⟨s ++ t, e⟩
  /-- `stablehlo.dot_general` with batch dimensions `b`, the leading dimensions of both operands,
  contracting the trailing dimensions `k` of the first operand with the dimensions `k` after the
  batch dimensions of the second. -/
  | dotGeneral (ft : FloatType) (b m k n : Shape) :
      Op [⟨b ++ (m ++ k), .float ft⟩, ⟨b ++ (k ++ n), .float ft⟩] ⟨b ++ (m ++ n), .float ft⟩
  /-- `stablehlo.transpose` keeping the leading dimensions `b` and swapping the dimensions `s` after
  them with the trailing ones `t`. -/
  | transpose (e : ElemType) (b s t : Shape) : Op [⟨b ++ (s ++ t), e⟩] ⟨b ++ (t ++ s), e⟩
  /-- `stablehlo.reduce` of the trailing dimensions `t` with `f`, from the initial value given by
  the second operand. -/
  | reduce (f : ReduceFn) (ft : FloatType) (s t : Shape) :
      Op [⟨s ++ t, .float ft⟩, .scalar (.float ft)] ⟨s, .float ft⟩
  /-- `stablehlo.dynamic_slice` of one entry along the leading dimension: the slice of shape
  `1 :: s` that starts at the indices given by the other operands, one per dimension. As in
  StableHLO, start indices are clamped so that the slice fits. -/
  | dynamicSlice (e : ElemType) (n : Nat) (s : Shape) :
      Op (⟨n :: s, e⟩ :: List.replicate (s.length + 1) (.scalar .i32)) ⟨1 :: s, e⟩
  /-- `stablehlo.reshape` to a shape with as many entries, in row-major order. -/
  | reshape (t : TensorType) (s : Shape) (h : t.shape.size = s.size) : Op [t] ⟨s, t.elem⟩

/-- **StableHLO programs.** `Prog Γ r`: from the values in scope `Γ`, compute values of types
`r`. -/
inductive Prog : Scope → List TensorType → Type
  /-- The result is the variables `xs`. -/
  | ret {Γ : Scope} {r : List TensorType} (xs : Args Γ r) : Prog Γ r
  /-- Apply `o` to `xs`; its result is a new variable in `body`. -/
  | op {Γ : Scope} {ins : List TensorType} {t : TensorType} {r : List TensorType}
      (o : Op ins t) (xs : Args Γ ins) (body : Prog (t :: Γ) r) : Prog Γ r
  /-- `n` steps from the state `init`. Step `k` sees the counter `k`, then the state, in front of
  the enclosing scope; `body` sees the final state. Prints as a `stablehlo.while`. -/
  | loop {Γ : Scope} {ts r : List TensorType} (n : Nat) (init : Args Γ ts)
      (step : Prog (.scalar .i32 :: (ts ++ Γ)) ts) (body : Prog (ts ++ Γ) r) : Prog Γ r

/-! ## Scopes -/

/-- A renaming from scope `Γ` to `Δ`: each variable of `Γ` as a variable of `Δ`. -/
abbrev Ren (Γ Δ : Scope) : Type := ∀ {t : TensorType}, Var Γ t → Var Δ t

/-- Operands, renamed. -/
def Args.rename {Γ Δ : Scope} (ρ : Ren Γ Δ) : {ts : List TensorType} → Args Γ ts → Args Δ ts
  | [], .nil => .nil
  | _ :: _, .cons v rest => .cons (ρ v) (rest.rename ρ)

/-- The variables `ts` in front of the scope, as operands. -/
def Args.front : (ts : List TensorType) → {Γ : Scope} → Args (ts ++ Γ) ts
  | [], _ => .nil
  | _ :: ts, _ => .cons .here ((Args.front ts).rename .there)

/-- The variables of the rest of the scope, past `ts`. -/
def Var.skip : (ts : List TensorType) → {Γ : Scope} → Ren Γ (ts ++ Γ)
  | [], _, _, v => v
  | _ :: ts, _, _, v => .there (Var.skip ts v)

end Axle.StableHLO
