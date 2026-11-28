import Axle.StableHLO.Syntax

/-! # Trusted: StableHLO programs as text

**Everything in `Axle/Trusted/` is assumed, not proven.** `Prog.toModule` prints a typed StableHLO
program (`Axle/StableHLO/Syntax.lean`) as a module in StableHLO's textual form, which is what XLA
receives. Every value gets a fresh name `%0`, `%1`, …, and the inputs are `%arg0`, `%arg1`, ….

What is trusted: each constructor of `Op` prints as the StableHLO operation its docstring names,
with the operands, attributes and types it describes, and a program prints its operations in order,
each reading the values its variables point to. Float literals print as their exact bits. -/

namespace Axle.StableHLO

/-- The MLIR name of an element type. -/
def ElemType.mlir : ElemType → String
  | .f32 => "f32"
  | .f64 => "f64"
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

/-- A literal. Floats print as their bits, so the printed constant is exactly the literal. -/
def ElemType.litMlir : (e : ElemType) → e.Lit → String
  | .f32, x => hexDigits 8 (Float32.toBits x).toNat
  | .f64, x => hexDigits 16 (Float.toBits x).toNat
  | .i1, b => toString b
  | .i32, n => toString n.toInt

def UnaryFn.mlir : UnaryFn → String
  | .negate => "negate"
  | .abs => "abs"
  | .sqrt => "sqrt"
  | .exponential => "exponential"

def BinaryFn.mlir : BinaryFn → String
  | .add => "add"
  | .subtract => "subtract"
  | .multiply => "multiply"
  | .divide => "divide"

def CompareDir.mlir : CompareDir → String
  | .eq => "EQ"
  | .ne => "NE"
  | .lt => "LT"
  | .le => "LE"
  | .gt => "GT"
  | .ge => "GE"

/-- How `stablehlo.compare` compares entries of type `e`. -/
def ElemType.compareType : ElemType → String
  | .f32 | .f64 => "FLOAT"
  | .i1 => "UNSIGNED"
  | .i32 => "SIGNED"

/-- `[a, a+1, …, a+n-1]`. -/
def dimRange (a n : Nat) : List Nat := (List.range n).map (a + ·)

def dimsMlir (ds : List Nat) : String := "[" ++ ", ".intercalate (ds.map toString) ++ "]"

/-- **The StableHLO of an operation** (trusted), applied to the operands named `a`. -/
def Op.mlir {ins outs : List TensorType} (o : Op ins outs) (a : List String) : String :=
  let x := a.getD 0 ""
  let y := a.getD 1 ""
  let z := a.getD 2 ""
  let sig := s!"({typesMlir ins}) -> {typesMlir outs}"
  match o with
  | .constant t c => s!"stablehlo.constant dense<{t.elem.litMlir c}> : {t.mlir}"
  | .iota s e dim => s!"stablehlo.iota dim = {dim.val} : {TensorType.mlir ⟨s, e⟩}"
  | .unary f t => s!"stablehlo.{f.mlir} {x} : {t.mlir}"
  | .binary f t => s!"stablehlo.{f.mlir} {x}, {y} : {t.mlir}"
  | .compare d t => s!"stablehlo.compare {d.mlir}, {x}, {y}, {t.elem.compareType} : {sig}"
  | .select t => s!"stablehlo.select {x}, {y}, {z} : {TensorType.mlir ⟨t.shape, .i1⟩}, {t.mlir}"
  | .broadcast _ s t =>
    s!"stablehlo.broadcast_in_dim {x}, dims = {dimsMlir (dimRange s.length t.length)} : {sig}"
  | .dotGeneral _ m k _ =>
    s!"stablehlo.dot_general {x}, {y}, contracting_dims = {dimsMlir (dimRange m.length k.length)} x {dimsMlir (dimRange 0 k.length)} : {sig}"
  | .transpose _ s t =>
    s!"stablehlo.transpose {x}, dims = {dimsMlir (dimRange s.length t.length ++ dimRange 0 s.length)} : {sig}"
  | .reduce f _ s t =>
    s!"stablehlo.reduce({x} init: {y}) applies stablehlo.{f.mlir} across dimensions = {dimsMlir (dimRange s.length t.length)} : {sig}"
  | .dynamicSlice _ _ s =>
    s!"stablehlo.dynamic_slice {", ".intercalate a}, sizes = {dimsMlir (1 :: s)} : {sig}"
  | .reshape .. => s!"stablehlo.reshape {x} : {sig}"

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

def indent (lines : List String) : List String := lines.map ("  " ++ ·)

/-- The lines of a program, given the names of the values in scope and the operation that
returns its results (`return` in a function, `stablehlo.return` in a region). -/
def Prog.lines : {Γ : Scope} → {r : List TensorType} → Prog Γ r → List String → String →
    StateM Nat (List String)
  | _, r, .ret xs, names, term =>
    pure [if r.isEmpty then term else s!"{term} {", ".intercalate (xs.names names)} : {typesMlir r}"]
  | _, _, @Prog.op _ _ outs _ o xs body, names, term => do
    let (bind, outNames) := resultNames (← fresh) outs.length
    let rest ← body.lines (outNames ++ names) term
    pure (s!"{bind} = {o.mlir (xs.names names)}" :: rest)
  | _, _, @Prog.whileLoop _ ts _ init cond step body, names, term => do
    let (bind, outNames) := resultNames (← fresh) ts.length
    let mut iters := []
    for _ in ts do iters := iters ++ [← fresh]
    let condLines ← cond.lines (iters ++ names) "stablehlo.return"
    let stepLines ← step.lines (iters ++ names) "stablehlo.return"
    let rest ← body.lines (outNames ++ names) term
    let binds := ", ".intercalate ((iters.zip (init.names names)).map fun (i, v) => s!"{i} = {v}")
    pure ([s!"{bind} = stablehlo.while({binds}) : {typesMlir ts}", "cond {"] ++ indent condLines ++
      ["} do {"] ++ indent stepLines ++ ["}"] ++ rest)

/-- **The StableHLO module** of a program: one function `main` whose arguments are the values in
scope, innermost first. -/
def Prog.toModule {ins r : List TensorType} (p : Prog ins r) : String :=
  let names := (List.range ins.length).map fun j => s!"%arg{j}"
  let params := ", ".intercalate ((names.zip ins).map fun (n, t) => s!"{n}: {t.mlir}")
  let body := (p.lines names "return").run' 0
  s!"func.func @main({params}) -> ({typesMlir r}) \{\n" ++ "\n".intercalate (indent body) ++ "\n}\n"

end Axle.StableHLO
