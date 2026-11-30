import Axle.Trusted.StableHLO.Syntax

/-! # Trusted: StableHLO programs as text

**Everything in `Axle/Trusted/` is assumed, not proven.** `Prog.toModule` prints a typed StableHLO
program (`Axle/Trusted/StableHLO/Syntax.lean`) as a module in StableHLO's textual form, which is what XLA
receives. Every value gets a fresh name `%0`, `%1`, …, and the inputs are `%arg0`, `%arg1`, ….

What is trusted: each constructor of `Op` prints as the StableHLO operation its docstring names,
with the operands, attributes and types it describes; a program prints its operations in order,
each reading the values its variables point to; and `loop n` prints as a `stablehlo.while` whose
`i32` counter runs `0, …, n - 1` (exact below `2³¹`). A float literal prints as the float of the
tensor's type nearest to it (for `f32`, up to double rounding), followed by its exact value as a
location, `loc("num/den")`, which XLA ignores: the text of a constant determines the literal, so
that the same text never stands for two values. -/

namespace Axle.StableHLO

/-- The MLIR name of an element type. -/
def ElemType.mlir : ElemType → String
  | .float .f32 => "f32"
  | .float .f64 => "f64"
  | .i1 => "i1"
  | .i32 => "i32"

/-- The MLIR type of a tensor. -/
def TensorType.mlir (t : TensorType) : String :=
  match t.shape with
  | [] => s!"tensor<{t.elem.mlir}>"
  | s => "tensor<" ++ "x".intercalate (s.map toString) ++ "x" ++ t.elem.mlir ++ ">"

/-- Several types, separated by commas. -/
def typesMlir (ts : List TensorType) : String := ", ".intercalate (ts.map TensorType.mlir)

/-- `n` as `digits` hexadecimal digits, prefixed `0x`. -/
def hexDigits (digits n : Nat) : String :=
  let d := Nat.toDigits 16 n
  "0x" ++ String.ofList (List.replicate (digits - d.length) '0' ++ d)

/-- A float literal as a `Float`: `num / den`, correctly rounded. -/
def FloatLit.toFloat (x : FloatLit) : Float := Float.ofInt x.num / Float.ofNat x.den

/-- A literal. Floats print as the bits of the nearest float of their type. -/
def ElemType.litMlir : (e : ElemType) → e.Lit → String
  | .float .f32, x => hexDigits 8 x.toFloat.toFloat32.toBits.toNat
  | .float .f64, x => hexDigits 16 x.toFloat.toBits.toNat
  | .i1, b => toString b
  | .i32, n => toString n

/-- The exact value of a literal, as a location XLA ignores: `loc("num/den")` for a float, since
its bits are only the nearest float, and nothing for an integer or a boolean, which print exactly. -/
def ElemType.litLoc : (e : ElemType) → e.Lit → String
  | .float _, x => s!" loc(\"{x.num}/{x.den}\")"
  | .i1, _ => ""
  | .i32, _ => ""

/-- The StableHLO operation of an entrywise function of one tensor. -/
def UnaryFn.mlir : UnaryFn → String
  | .negate => "negate"
  | .abs => "abs"
  | .sqrt => "sqrt"
  | .exponential => "exponential"
  | .sign => "sign"

/-- The StableHLO operation of an entrywise function of two tensors. -/
def BinaryFn.mlir : BinaryFn → String
  | .add => "add"
  | .subtract => "subtract"
  | .multiply => "multiply"
  | .divide => "divide"

/-- The StableHLO operation a reduction applies. -/
def ReduceFn.mlir : ReduceFn → String
  | .add => "add"

/-- The `comparison_direction` of a comparison. -/
def CompareDir.mlir : CompareDir → String
  | .eq => "EQ"

/-- How `stablehlo.compare` compares entries of type `e`. -/
def ElemType.compareType : ElemType → String
  | .float _ => "FLOAT"
  | .i1 => "UNSIGNED"
  | .i32 => "SIGNED"

/-- `[a, a+1, …, a+n-1]`. -/
def dimRange (a n : Nat) : List Nat := (List.range n).map (a + ·)

/-- A list of dimensions as StableHLO writes it, `[0, 1]`. -/
def dimsMlir (ds : List Nat) : String := "[" ++ ", ".intercalate (ds.map toString) ++ "]"

/-- **The StableHLO of an operation** (trusted), applied to the operands named `a`. -/
def Op.mlir {ins : List TensorType} {out : TensorType} (o : Op ins out) (a : List String) : String :=
  let x := a.getD 0 ""
  let y := a.getD 1 ""
  let z := a.getD 2 ""
  let sig := s!"({typesMlir ins}) -> {out.mlir}"
  match o with
  | .constant t c => s!"stablehlo.constant dense<{t.elem.litMlir c}> : {t.mlir}{t.elem.litLoc c}"
  | .iota _ dim => s!"stablehlo.iota dim = {dim.val} : {out.mlir}"
  | .unary f _ _ => s!"stablehlo.{f.mlir} {x} : {out.mlir}"
  | .binary f _ _ => s!"stablehlo.{f.mlir} {x}, {y} : {out.mlir}"
  | .compare d t => s!"stablehlo.compare {d.mlir}, {x}, {y}, {t.elem.compareType} : {sig}"
  | .select t => s!"stablehlo.select {x}, {y}, {z} : {TensorType.mlir ⟨t.shape, .i1⟩}, {t.mlir}"
  | .broadcast _ s t =>
    s!"stablehlo.broadcast_in_dim {x}, dims = {dimsMlir (dimRange s.length t.length)} : {sig}"
  | .dotGeneral _ b m k _ =>
    let batching := if b.isEmpty then ""
      else s!"batching_dims = {dimsMlir (dimRange 0 b.length)} x {dimsMlir (dimRange 0 b.length)}, "
    s!"stablehlo.dot_general {x}, {y}, {batching}contracting_dims = {dimsMlir (dimRange (b.length + m.length) k.length)} x {dimsMlir (dimRange b.length k.length)} : {sig}"
  | .transpose _ b s t =>
    s!"stablehlo.transpose {x}, dims = {dimsMlir (dimRange 0 b.length ++ dimRange (b.length + s.length) t.length ++ dimRange b.length s.length)} : {sig}"
  | .reduce f _ s t =>
    s!"stablehlo.reduce({x} init: {y}) applies stablehlo.{f.mlir} across dimensions = {dimsMlir (dimRange s.length t.length)} : {sig}"
  | .dynamicSlice _ _ s =>
    s!"stablehlo.dynamic_slice {", ".intercalate a}, sizes = {dimsMlir (1 :: s)} : {sig}"
  | .reshape .. => s!"stablehlo.reshape {x} : {sig}"

/-- An operation as StableHLO writes it, with its operands named `%operand0`, `%operand1`, …, in
order: what the axioms about each operation (`Axle/Trusted/Axioms.lean`) are about. -/
def Op.form {ins : List TensorType} {out : TensorType} (o : Op ins out) : String :=
  o.mlir ((List.range ins.length).map fun j => s!"%operand{j}")

/-- The position of a variable in scope. -/
def Var.index : {Γ : Scope} → {t : TensorType} → Var Γ t → Nat
  | _, _, .here => 0
  | _, _, .there v => v.index + 1

/-- The names of operands, from the names of the values in scope (innermost first). -/
def Args.names {Γ : Scope} (names : List String) : {ts : List TensorType} → Args Γ ts → List String
  | [], .nil => []
  | _ :: _, .cons v rest => names.getD v.index "" :: rest.names names

/-- A fresh name. -/
def fresh : StateM Nat String := modifyGet fun n => (s!"%{n}", n + 1)

/-- How `k` results named `v` are bound, and how each is referred to. -/
def resultNames (v : String) (k : Nat) : String × List String :=
  if k == 1 then (v, [v]) else (s!"{v}:{k}", (List.range k).map fun j => s!"{v}#{j}")

/-- Lines indented by two spaces, inside a region. -/
def indent (lines : List String) : List String := lines.map ("  " ++ ·)

/-- The lines of a program and the names of its results, given the names of the values in
scope. -/
def Prog.lines : {Γ : Scope} → {r : List TensorType} → Prog Γ r → List String →
    StateM Nat (List String × List String)
  | _, _, .ret xs, names => pure ([], xs.names names)
  | _, _, .op o xs body, names => do
    let v ← fresh
    let (rest, res) ← body.lines (v :: names)
    pure (s!"{v} = {o.mlir (xs.names names)}" :: rest, res)
  | _, _, @Prog.loop _ ts _ n init step body, names => do
    let z ← fresh
    let (bind, outNames) := resultNames (← fresh) (ts.length + 1)
    let k ← fresh
    let mut states := []
    for _ in ts do states := states ++ [← fresh]
    let bound ← fresh
    let cmp ← fresh
    let (stepLines, stepRes) ← step.lines (k :: states ++ names)
    let one ← fresh
    let next ← fresh
    let (rest, res) ← body.lines (outNames.drop 1 ++ names)
    let binds := ", ".intercalate ((k :: states).zip (z :: init.names names) |>.map
      fun (i, v) => s!"{i} = {v}")
    let types := typesMlir (.scalar .i32 :: ts)
    pure ([s!"{z} = stablehlo.constant dense<0> : tensor<i32>",
        s!"{bind} = stablehlo.while({binds}) : {types}", "cond {"] ++
      indent [s!"{bound} = stablehlo.constant dense<{n}> : tensor<i32>",
        s!"{cmp} = stablehlo.compare LT, {k}, {bound}, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>",
        s!"stablehlo.return {cmp} : tensor<i1>"] ++
      ["} do {"] ++
      indent (stepLines ++ [s!"{one} = stablehlo.constant dense<1> : tensor<i32>",
        s!"{next} = stablehlo.add {k}, {one} : tensor<i32>",
        s!"stablehlo.return {", ".intercalate (next :: stepRes)} : {types}"]) ++
      ["}"] ++ rest, res)

/-- **The StableHLO module** of a program: one function `main` whose arguments are the values in
scope, innermost first. -/
def Prog.toModule {ins r : List TensorType} (p : Prog ins r) : String :=
  let names := (List.range ins.length).map fun j => s!"%arg{j}"
  let params := ", ".intercalate ((names.zip ins).map fun (n, t) => s!"{n}: {t.mlir}")
  let (body, res) := (p.lines names).run' 0
  let ret := if r.isEmpty then "return" else s!"return {", ".intercalate res} : {typesMlir r}"
  s!"func.func @main({params}) -> ({typesMlir r}) \{\n" ++
    "\n".intercalate (indent (body ++ [ret])) ++ "\n}\n"

end Axle.StableHLO
