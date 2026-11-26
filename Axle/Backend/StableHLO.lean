import Axle.Term.Term
import Axle.Float.Model

/-! # Printing programs as StableHLO

**This is the trusted part of the lowering.** Each operation prints the StableHLO that computes
it (`Op.emit`: one op, plus the constants and index arithmetic it needs), and a program prints as
its operations in order, one `let` after another; a loop prints as one `stablehlo.while`. What is
trusted is that each `Op.emit` computes the operation's meaning, with the rounding its
`Op.rounding` allows (or, for XLA's factorizations, anything — those are checked by
certificates). -/

namespace Axle.Backend

/-- The MLIR type of a tensor of shape `s` with elements `elt`. -/
def tensorTypeOf (elt : String) (s : Shape) : String :=
  match s with
  | [] => s!"tensor<{elt}>"
  | _ => "tensor<" ++ "x".intercalate (s.map toString) ++ "x" ++ elt ++ ">"

/-- The MLIR type of a `Float32` tensor. -/
def tensorType (s : Shape) : String := tensorTypeOf "f32" s

/-- The bits of a `Float32`, as an MLIR hex literal. -/
def f32Hex (x : Float32) : String :=
  let digits := Nat.toDigits 16 x.toBits.toNat
  "0x" ++ String.ofList (List.replicate (8 - digits.length) '0' ++ digits)

def dimsList (l : List ℕ) : String := "[" ++ ", ".intercalate (l.map toString) ++ "]"

/-- `a, a+1, …, a+n-1`. -/
def axes (a n : ℕ) : List ℕ := (List.range n).map (a + ·)

/-- Lines setting `{res}` to the lower (or upper) triangles of a batch `x : b ++ [n, n]` of
matrices: entries outside the triangle become `0`. -/
def triangle (res x : String) (b : Shape) (n : ℕ) (lower : Bool) : List String :=
  let s := b ++ [n, n]
  let it := tensorTypeOf "i32" s
  let ty := tensorType s
  [s!"{res}r = stablehlo.iota dim = {b.length} : {it}",
   s!"{res}c = stablehlo.iota dim = {b.length + 1} : {it}",
   s!"{res}m = stablehlo.compare {if lower then "GE" else "LE"}, {res}r, {res}c, SIGNED : ({it}, {it}) -> {tensorTypeOf "i1" s}",
   s!"{res}z = stablehlo.constant dense<0.000000e+00> : {ty}",
   s!"{res} = stablehlo.select {res}m, {x}, {res}z : {tensorTypeOf "i1" s}, {ty}"]

/-- **The StableHLO of an operation** (trusted): lines computing its results from the argument
names `a` and the `i32` offset names `k`, and the names of its results. -/
def emitOp {ins outs : List Shape} (o : Op ins outs) (res : String) (a k : List String) :
    List String × List String :=
  let x := a.getD 0 ""
  let y := a.getD 1 ""
  match o with
  | .constant s c =>
    ([s!"{res} = stablehlo.constant dense<{f32Hex (ratToF32 c)}> : {tensorType s}"], [res])
  | .identity n =>
    let it := s!"tensor<{n}x{n}xi32>"
    let ty := tensorType [n, n]
    ([s!"{res}r = stablehlo.iota dim = 0 : {it}",
      s!"{res}c = stablehlo.iota dim = 1 : {it}",
      s!"{res}e = stablehlo.compare EQ, {res}r, {res}c, SIGNED : ({it}, {it}) -> tensor<{n}x{n}xi1>",
      s!"{res}o = stablehlo.constant dense<1.000000e+00> : {ty}",
      s!"{res}z = stablehlo.constant dense<0.000000e+00> : {ty}",
      s!"{res} = stablehlo.select {res}e, {res}o, {res}z : tensor<{n}x{n}xi1>, {ty}"], [res])
  | .add s => ([s!"{res} = stablehlo.add {x}, {y} : {tensorType s}"], [res])
  | .multiply s => ([s!"{res} = stablehlo.multiply {x}, {y} : {tensorType s}"], [res])
  | .negate s => ([s!"{res} = stablehlo.negate {x} : {tensorType s}"], [res])
  | .divide s => ([s!"{res} = stablehlo.divide {x}, {y} : {tensorType s}"], [res])
  | .sqrt s => ([s!"{res} = stablehlo.sqrt {x} : {tensorType s}"], [res])
  | .abs s => ([s!"{res} = stablehlo.abs {x} : {tensorType s}"], [res])
  | .sign s =>
    -- `sign x + 1 - |sign x|`: `1` where `x ≥ 0` (including `-0`), else `-1`; exact.
    ([s!"{res}s = stablehlo.sign {x} : {tensorType s}",
      s!"{res}a = stablehlo.abs {res}s : {tensorType s}",
      s!"{res}o = stablehlo.constant dense<1.000000e+00> : {tensorType s}",
      s!"{res}p = stablehlo.add {res}s, {res}o : {tensorType s}",
      s!"{res} = stablehlo.subtract {res}p, {res}a : {tensorType s}"], [res])
  | .contract b m k n =>
    let nb := b.length
    let batch := if nb = 0 then "" else s!"batching_dims = {dimsList (axes 0 nb)} x {dimsList (axes 0 nb)}, "
    ([s!"{res} = stablehlo.dot_general {x}, {y}, {batch}contracting_dims = {dimsList (axes (nb + m.length) k.length)} x {dimsList (axes nb k.length)} : ({tensorType (b ++ m ++ k)}, {tensorType (b ++ k ++ n)}) -> {tensorType (b ++ m ++ n)}"],
     [res])
  | .sum s t =>
    ([s!"{res}z = stablehlo.constant dense<0.000000e+00> : tensor<f32>",
      s!"{res} = stablehlo.reduce({x} init: {res}z) applies stablehlo.add across dimensions = {dimsList (axes s.length t.length)} : ({tensorType (s ++ t)}, tensor<f32>) -> {tensorType s}"],
     [res])
  | .swap a xd yd =>
    -- output dimension `i` is input dimension `perm[i]`
    let perm := axes 0 a.length ++ axes (a.length + xd.length) yd.length ++ axes a.length xd.length
    ([s!"{res} = stablehlo.transpose {x}, dims = {dimsList perm} : ({tensorType (a ++ xd ++ yd)}) -> {tensorType (a ++ yd ++ xd)}"],
     [res])
  | .reshape s t _ =>
    ([s!"{res} = stablehlo.reshape {x} : ({tensorType s}) -> {tensorType t}"], [res])
  | .broadcast p s =>
    ([s!"{res} = stablehlo.broadcast_in_dim {x}, dims = {dimsList (axes p.length s.length)} : ({tensorType s}) -> {tensorType (p ++ s)}"],
     [res])
  | .triangle b n lower => (triangle res x b n lower, [res])
  | .concat ad bd s =>
    ([s!"{res} = stablehlo.concatenate {x}, {y}, dim = 0 : ({tensorType (ad :: s)}, {tensorType (bd :: s)}) -> {tensorType ((ad + bd) :: s)}"],
     [res])
  | .slice n w s _ =>
    let zeros := s.map fun _ => s!", {res}z"
    ([s!"{res}z = stablehlo.constant dense<0> : tensor<i32>",
      s!"{res} = stablehlo.dynamic_slice {x}, {k.getD 0 ""}{String.join zeros}, sizes = {dimsList (w :: s)} : ({tensorType (n :: s)}{String.join (s.map fun _ => ", tensor<i32>")}, tensor<i32>) -> {tensorType (w :: s)}"],
     [res])
  | .updateSlice n w s _ =>
    let zeros := s.map fun _ => s!", {res}z"
    ([s!"{res}z = stablehlo.constant dense<0> : tensor<i32>",
      s!"{res} = stablehlo.dynamic_update_slice {x}, {y}, {k.getD 0 ""}{String.join zeros} : ({tensorType (n :: s)}, {tensorType (w :: s)}, tensor<i32>{String.join (s.map fun _ => ", tensor<i32>")}) -> {tensorType (n :: s)}"],
     [res])
  | .cholesky b n =>
    (s!"{res}l = stablehlo.cholesky {x}, lower = true : {tensorType (b ++ [n, n])}" ::
      triangle res s!"{res}l" b n true, [res])
  | .solveLower b n kk =>
    ([s!"{res} = \"stablehlo.triangular_solve\"({x}, {y}) \{left_side = true, lower = true, unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : ({tensorType (b ++ [n, n])}, {tensorType (b ++ [n, kk])}) -> {tensorType (b ++ [n, kk])}"],
     [res])
  | .solveUpper b n kk =>
    ([s!"{res} = \"stablehlo.triangular_solve\"({x}, {y}) \{left_side = true, lower = false, unit_diagonal = false, transpose_a = #stablehlo<transpose NO_TRANSPOSE>} : ({tensorType (b ++ [n, n])}, {tensorType (b ++ [n, kk])}) -> {tensorType (b ++ [n, kk])}"],
     [res])
  | .qr b m n _ =>
    let ranges := ", ".intercalate ((b.map fun d => s!"0:{d}") ++ [s!"0:{n}", s!"0:{n}"])
    ([s!"{res}h:2 = stablehlo.custom_call @Qr({x}) : ({tensorType (b ++ [m, n])}) -> ({tensorType (b ++ [m, n])}, {tensorType (b ++ [n])})",
      s!"{res}q = stablehlo.custom_call @ProductOfElementaryHouseholderReflectors({res}h#0, {res}h#1) : ({tensorType (b ++ [m, n])}, {tensorType (b ++ [n])}) -> {tensorType (b ++ [m, n])}",
      s!"{res}t = stablehlo.slice {res}h#0 [{ranges}] : ({tensorType (b ++ [m, n])}) -> {tensorType (b ++ [n, n])}"] ++
      triangle s!"{res}r" s!"{res}t" b n false, [s!"{res}q", s!"{res}r"])
  | .eigh b n =>
    ([s!"{res}e:2 = stablehlo.custom_call @Eigh({x}) \{backend_config = \"1,1,100,1e-6\"} : ({tensorType (b ++ [n, n])}) -> ({tensorType (b ++ [n, n])}, {tensorType (b ++ [n])})"],
     [s!"{res}e#0", s!"{res}e#1"])

/-! ## Programs -/

/-- The position of a variable in scope. -/
def varIndex : {Γ : Scope} → {k : Kind} → Var Γ k → ℕ
  | _, _, .here => 0
  | _, _, .there v => varIndex v + 1

/-- Lines computing an index expression in `i32`, and its name. Subtraction is truncated at `0`,
as on naturals. -/
def emitIndex {Γ : Scope} (names : List String) (res : String) : IndexExpr Γ → List String × String
  | .lit n => ([s!"{res} = stablehlo.constant dense<{n}> : tensor<i32>"], res)
  | .var v => ([], names.getD (varIndex v) "")
  | .add a b =>
    let (la, na) := emitIndex names (res ++ "a") a
    let (lb, nb) := emitIndex names (res ++ "b") b
    (la ++ lb ++ [s!"{res} = stablehlo.add {na}, {nb} : tensor<i32>"], res)
  | .mul a b =>
    let (la, na) := emitIndex names (res ++ "a") a
    let (lb, nb) := emitIndex names (res ++ "b") b
    (la ++ lb ++ [s!"{res} = stablehlo.multiply {na}, {nb} : tensor<i32>"], res)
  | .sub a b =>
    let (la, na) := emitIndex names (res ++ "a") a
    let (lb, nb) := emitIndex names (res ++ "b") b
    (la ++ lb ++ [s!"{res}d = stablehlo.subtract {na}, {nb} : tensor<i32>",
      s!"{res}z = stablehlo.constant dense<0> : tensor<i32>",
      s!"{res} = stablehlo.maximum {res}d, {res}z : tensor<i32>"], res)

def argNames {Γ : Scope} (names : List String) : {ss : List Shape} → Args Γ ss → List String
  | [], .nil => []
  | _ :: _, .cons v rest => names.getD (varIndex v) "" :: argNames names rest

def typesOf (ss : List Shape) : String := ", ".intercalate (ss.map tensorType)

/-- Lines computing a program, and the names of its results. `names` are the names of the
variables in scope, innermost first; `pfx` keeps names unique. -/
def emitTerm : {Γ : Scope} → {r : List Shape} → Term Γ r → List String → String →
    List String × List String
  | _, _, .ret xs, names, _ => ([], argNames names xs)
  | _, _, .op o ι xs body, names, pfx =>
    let res := pfx ++ "o"
    let idx := (List.finRange o.indices).map fun j => emitIndex names (res ++ "k" ++ toString j.val) (ι j)
    let (lines, outs) := emitOp o res (argNames names xs) (idx.map (·.2))
    let (rest, ret) := emitTerm body (outs ++ names) (pfx ++ "n")
    ((idx.map (·.1)).flatten ++ lines ++ rest, ret)
  | _, _, @Term.loop _ ss _ n down init step body, names, pfx =>
    let w := pfx ++ "w"
    let it := w ++ "i"
    let states := (List.range ss.length).map fun j => w ++ "s" ++ toString j
    let cv := if down then w ++ "v" else it
    let (stepLines, stepRet) := emitTerm step (cv :: states ++ names) (pfx ++ "b")
    let initNames := argNames names init
    let binds := ", ".intercalate ((it ++ " = " ++ w ++ "z") ::
      (states.zip initNames).map fun (s, i) => s ++ " = " ++ i)
    let loopLines :=
      [s!"{w}z = stablehlo.constant dense<0> : tensor<i32>",
       s!"{w}r:{ss.length + 1} = stablehlo.while({binds}) : tensor<i32>{String.join (ss.map fun s => ", " ++ tensorType s)}",
       " cond {",
       s!"  {w}n = stablehlo.constant dense<{n}> : tensor<i32>",
       s!"  {w}c = stablehlo.compare LT, {it}, {w}n, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>",
       s!"  stablehlo.return {w}c : tensor<i1>",
       "} do {"] ++
      (if down then
        [s!"  {w}m = stablehlo.constant dense<{n - 1}> : tensor<i32>",
         s!"  {cv} = stablehlo.subtract {w}m, {it} : tensor<i32>"] else []) ++
      stepLines.map ("  " ++ ·) ++
      [s!"  {w}o = stablehlo.constant dense<1> : tensor<i32>",
       s!"  {w}x = stablehlo.add {it}, {w}o : tensor<i32>",
       s!"  stablehlo.return {", ".intercalate (s!"{w}x" :: stepRet)} : tensor<i32>{String.join (ss.map fun s => ", " ++ tensorType s)}",
       "}"]
    let finals := (List.range ss.length).map fun j => s!"{w}r#{j + 1}"
    let (rest, ret) := emitTerm body (finals ++ names) (pfx ++ "a")
    (loopLines ++ rest, ret)

/-- **The StableHLO module** for a program on named tensor inputs (innermost variable first). -/
def toModule {ins r : List Shape} (t : Term (Shape.kinds ins) r) : String :=
  let names := (List.range ins.length).map fun j => s!"%x{j}"
  let params := ", ".intercalate ((names.zip ins).map fun (n, s) => s!"{n}: {tensorType s}")
  let (lines, ret) := emitTerm t names "%v"
  s!"func.func @main({params}) -> ({typesOf r}) \{\n" ++
    "\n".intercalate (lines.map ("    " ++ ·)) ++
    s!"\n    return {", ".intercalate ret} : {typesOf r}\n}\n"

end Axle.Backend
