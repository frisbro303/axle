import Lean
import Axle.Trusted.Primitives

/-! # Lowering to StableHLO

**Everything in `Axle/Trusted/` is assumed, not proven.** A program is a Lean term
`fun x₀ x₁ … => b` whose body `b` is built from the inputs, `let`, and the definitions of
`Axle/Trusted/Primitives.lean`, with shapes written out as lists of numerals. `lowerModule` prints it
as a StableHLO module: input `xⱼ` is `%argj`, each application of a primitive is the StableHLO
operation its docstring names, applied to its operands, and terms that are equal are computed once.

**This is Axle's assumption**: that each primitive lowers to a StableHLO operation that computes it,
and so that what XLA computes running the module is the term. Lean cannot check it, since XLA runs
outside Lean's logic. It is an idealization in one respect: XLA rounds every operation to `f32` or
`f64`, and a constant prints as the float nearest to its numeral, where the term computes on exact
real numbers.

What is trusted: each primitive prints as the StableHLO operation that computes it, at the types of
its operands, and `lowerModule` prints exactly the term it is given. -/

namespace Axle.HLO

open Lean Meta

/-- The floating-point types programs compute in. -/
inductive FloatType where
  /-- 32-bit IEEE floats. -/
  | f32
  /-- 64-bit IEEE floats. -/
  | f64
  deriving DecidableEq, Repr, Inhabited

/-- The MLIR type of a tensor of shape `s`. -/
def tyMlir (ft : FloatType) (s : Shape) : String :=
  let e := match ft with | .f32 => "f32" | .f64 => "f64"
  "tensor<" ++ String.join (s.map (s!"{·}x")) ++ e ++ ">"

/-- `n` as `digits` hexadecimal digits, prefixed `0x`. -/
def hexDigits (digits n : Nat) : String :=
  let d := Nat.toDigits 16 n
  "0x" ++ String.ofList (List.replicate (digits - d.length) '0' ++ d)

/-- The rational number `q` as the bits of the nearest float of type `ft`. -/
def litMlir (ft : FloatType) (q : ℚ) : String :=
  let x := Float.ofInt q.num / Float.ofNat q.den
  match ft with
  | .f32 => hexDigits 8 x.toFloat32.toBits.toNat
  | .f64 => hexDigits 16 x.toBits.toNat

/-- `[a, a+1, …, a+n-1]`. -/
def dimRange (a n : Nat) : List Nat := (List.range n).map (a + ·)

/-- A list of dimensions as StableHLO writes it, `[0, 1]`. -/
def dimsMlir (ds : List Nat) : String := "[" ++ ", ".intercalate (ds.map toString) ++ "]"

/-- A shape written as a list of numerals. -/
def shapeOf (e : Expr) (fuel : Nat := 64) : MetaM Shape := do
  let fuel + 1 := fuel | throwError "lowering: the shape is too long"
  let e ← instantiateMVars e
  if e.isAppOfArity ``List.nil 1 then return []
  if e.isAppOfArity ``List.cons 3 then
    let some d ← (evalNat (e.getArg! 1)).run | throwError "lowering: not a numeral{indentExpr e}"
    return d :: (← shapeOf (e.getArg! 2) fuel)
  throwError "lowering: not a shape{indentExpr e}"

/-- A natural number written as a numeral. -/
def natOf (e : Expr) : MetaM Nat := do
  let some d ← (evalNat (← instantiateMVars e)).run | throwError "lowering: not a numeral{indentExpr e}"
  return d

/-- A real numeral: `n`, `m.e`, `-a` or `a / b` of numerals. -/
def numeral (e : Expr) (fuel : Nat := 64) : MetaM ℚ := do
  let fuel + 1 := fuel | throwError "lowering: the numeral is too deep"
  let e ← instantiateMVars e
  if e.isAppOfArity ``OfNat.ofNat 3 then return (← natOf (e.getArg! 1) : ℚ)
  if e.isAppOfArity ``OfScientific.ofScientific 5 then
    let m ← natOf (e.getArg! 2)
    let x ← natOf (e.getArg! 4)
    let some neg := (e.getArg! 3).constName? | throwError "lowering: not a numeral{indentExpr e}"
    return if neg == ``Bool.true then (m : ℚ) / 10 ^ x else (m : ℚ) * 10 ^ x
  if e.isAppOfArity ``Neg.neg 3 then return -(← numeral (e.getArg! 2) fuel)
  if e.isAppOfArity ``HDiv.hDiv 6 then return (← numeral (e.getArg! 4) fuel) / (← numeral (e.getArg! 5) fuel)
  throwError "lowering: not a numeral{indentExpr e}"

/-- The state of lowering: the lines so far, the next fresh name, and the name of every term
computed. -/
structure St where
  /-- The lines so far. -/
  lines : Array String := #[]
  /-- The next fresh name. -/
  next : Nat := 0
  /-- The name of each term computed, and of each input. -/
  names : Std.HashMap Expr String := {}

/-- Lowering, in `MetaM`, with its state. -/
abbrev M := StateT St MetaM

/-- Bind the line `rhs` to a fresh name, for the term `e`. -/
def bind (e : Expr) (rhs : String) : M String := do
  let st ← get
  let v := "%" ++ toString st.next
  let line := v ++ " = " ++ rhs
  set ({ lines := st.lines.push line, next := st.next + 1, names := st.names.insert e v } : St)
  return v

/-- `stablehlo.dot_general` of `x` and `y`, of shapes `sx` and `sy`, batched over their `b` leading
dimensions, contracting dimensions `cx` of `x` with `cy` of `y`, into shape `sr`. -/
def dotGeneral (ft : FloatType) (x y : String) (b : Nat) (cx cy : List Nat) (sx sy sr : Shape) :
    String :=
  let batching := if b == 0 then ""
    else s!"batching_dims = {dimsMlir (dimRange 0 b)} x {dimsMlir (dimRange 0 b)}, "
  s!"stablehlo.dot_general {x}, {y}, {batching}contracting_dims = {dimsMlir cx} x {dimsMlir cy} : " ++
    s!"({tyMlir ft sx}, {tyMlir ft sy}) -> {tyMlir ft sr}"

/-- The matrix `A` when `e` is `transpose q m n [] A`, over the same batch dimensions `q`, so that a
product can contract `A` along its other dimension instead of transposing it. -/
def transposed? (q : Shape) (e : Expr) : MetaM (Option Expr) := do
  unless e.isAppOfArity ``transpose 5 do return none
  let a := e.getAppArgs
  if (← shapeOf a[0]!) == q && (← shapeOf a[3]!) == [] then return some a[4]! else return none

/-- **The StableHLO of each primitive** (trusted). The name of the value of `e`, after the lines
computing it. A product of a transposed matrix contracts the matrix along its other dimension,
as `dot_general` allows, rather than transposing it first (`transposed?`). -/
def lower (ft : FloatType) : Nat → Expr → M String
  | 0, _ => throwError "lowering: the program is too deep"
  | fuel + 1, e => do
    if let some v := (← get).names[e]? then return v
    if let .letE _ _ v b _ := e then return ← lower ft fuel (b.instantiate1 v)
    let go := lower ft fuel
    let a := e.getAppArgs
    let some f := e.getAppFn.constName? | throwError "lowering: not a primitive{indentExpr e}"
    let un (op : String) := do
      let s ← shapeOf a[0]!
      bind e s!"stablehlo.{op} {← go a[1]!} : {tyMlir ft s}"
    let bin (op : String) := do
      let s ← shapeOf a[0]!
      bind e s!"stablehlo.{op} {← go a[1]!}, {← go a[2]!} : {tyMlir ft s}"
    match f, a.size with
    | ``constant, 2 => bind e s!"stablehlo.constant dense<{litMlir ft (← numeral a[1]!)}> : {tyMlir ft (← shapeOf a[0]!)}"
    | ``eye, 1 =>
      let n ← natOf a[0]!
      let row (i : Nat) := "[" ++ ", ".intercalate ((List.range n).map fun j =>
        litMlir ft (if i == j then 1 else 0)) ++ "]"
      let rows := ", ".intercalate ((List.range n).map row)
      bind e s!"stablehlo.constant dense<[{rows}]> : {tyMlir ft [n, n]}"
    | ``negate, 2 => un "negate"
    | ``exponential, 2 => un "exponential"
    | ``sqrt, 2 => un "sqrt"
    | ``abs, 2 => un "abs"
    | ``square, 2 => do
      let s ← shapeOf a[0]!
      let x ← go a[1]!
      bind e s!"stablehlo.multiply {x}, {x} : {tyMlir ft s}"
    | ``add, 3 => bin "add"
    | ``subtract, 3 => bin "subtract"
    | ``multiply, 3 => bin "multiply"
    | ``divide, 3 => bin "divide"
    | ``broadcast, 4 => do
      let (q, n, s) := (← shapeOf a[0]!, ← natOf a[1]!, ← shapeOf a[2]!)
      let dims := dimRange 0 q.length ++ dimRange (q.length + 1) s.length
      bind e s!"stablehlo.broadcast_in_dim {← go a[3]!}, dims = {dimsMlir dims} : ({tyMlir ft (q ++ s)}) -> {tyMlir ft (q ++ n :: s)}"
    | ``transpose, 5 => do
      let (q, m, n, s) := (← shapeOf a[0]!, ← natOf a[1]!, ← natOf a[2]!, ← shapeOf a[3]!)
      let dims := dimRange 0 q.length ++ [q.length + 1, q.length] ++ dimRange (q.length + 2) s.length
      bind e s!"stablehlo.transpose {← go a[4]!}, dims = {dimsMlir dims} : ({tyMlir ft (q ++ m :: n :: s)}) -> {tyMlir ft (q ++ n :: m :: s)}"
    | ``reduce, 4 => do
      let (q, n, s) := (← shapeOf a[0]!, ← natOf a[1]!, ← shapeOf a[2]!)
      let x ← go a[3]!
      let ones ← bind (mkApp2 (mkConst ``constant) (toExpr [n]) (mkNatLit 1))
        s!"stablehlo.constant dense<{litMlir ft 1}> : {tyMlir ft [n]}"
      bind e (dotGeneral ft x ones 0 [q.length] [0] (q ++ n :: s) [n] (q ++ s))
    | ``dot, 4 => do
      let (q, k) := (← shapeOf a[0]!, ← natOf a[1]!)
      bind e (dotGeneral ft (← go a[2]!) (← go a[3]!) q.length [q.length] [q.length] (q ++ [k]) (q ++ [k]) q)
    | ``mulVec, 5 => do
      let (q, m, k) := (← shapeOf a[0]!, ← natOf a[1]!, ← natOf a[2]!)
      let (x, cx, sx) ← match ← transposed? q a[3]! with
        | some A => pure (← go A, q.length, q ++ [k, m])
        | none => pure (← go a[3]!, q.length + 1, q ++ [m, k])
      bind e (dotGeneral ft x (← go a[4]!) q.length [cx] [q.length] sx (q ++ [k]) (q ++ [m]))
    | ``matmul, 6 => do
      let (q, m, k, n) := (← shapeOf a[0]!, ← natOf a[1]!, ← natOf a[2]!, ← natOf a[3]!)
      let (x, cx, sx) ← match ← transposed? q a[4]! with
        | some A => pure (← go A, q.length, q ++ [k, m])
        | none => pure (← go a[4]!, q.length + 1, q ++ [m, k])
      let (y, cy, sy) ← match ← transposed? q a[5]! with
        | some B => pure (← go B, q.length + 1, q ++ [n, k])
        | none => pure (← go a[5]!, q.length, q ++ [k, n])
      bind e (dotGeneral ft x y q.length [cx] [cy] sx sy (q ++ [m, n]))
    | _, _ => throwError "lowering: not a primitive{indentExpr e}"

/-- **The StableHLO module** of the program `p`, a function of inputs of shapes `ins` to a tensor of
shape `out`, computing in `ft`. -/
def lowerModule (ft : FloatType) (ins : List Shape) (out : Shape) (p : Expr) : MetaM String :=
  lambdaBoundedTelescope p ins.length fun xs body => do
    let names := Std.HashMap.ofList ((xs.toList.zip (List.range xs.size)).map fun (x, j) => (x, s!"%arg{j}"))
    let (res, st) ← (lower ft 100000 body).run { names }
    let params := ", ".intercalate ((ins.zip (List.range ins.length)).map fun (s, j) => s!"%arg{j}: {tyMlir ft s}")
    return s!"func.func @main({params}) -> ({tyMlir ft out}) \{\n" ++
      String.join ((st.lines.toList ++ [s!"return {res} : {tyMlir ft out}"]).map (s!"  {·}\n")) ++ "}\n"

end Axle.HLO
