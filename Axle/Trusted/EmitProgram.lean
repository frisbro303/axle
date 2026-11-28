import Axle.Term.Term
import Axle.Trusted.EmitOp

/-! # Trusted: a program as a StableHLO module

**Everything in `Axle/Trusted/` is assumed, not proven.** A program (`Term`) prints as its steps in
order, each one `emitOp` with the names of its arguments. A loop of `n` steps prints as one
`stablehlo.while` whose counter `k` runs `0, …, n-1`. At the start of step `k`, entry `k` of each
array the loop goes over is read with `dynamic_slice` and `reshape`.

What is trusted: this module computes the program's steps in order, as `Term.meaning` composes
them, and step `k` of a loop reads entry `k` of its arrays (counters are `i32`, exact below
`2³¹`). -/

namespace Axle.Backend

/-- The position of a variable in scope. -/
def varIndex : {Γ : Scope} → {s : Shape} → Var Γ s → ℕ
  | _, _, .here => 0
  | _, _, .there v => varIndex v + 1

/-- The names of arguments, from the names of the variables in scope (innermost first). -/
def argNames {Γ : Scope} (names : List String) : {ss : List Shape} → Args Γ ss → List String
  | [], .nil => []
  | _ :: _, .cons v rest => names.getD (varIndex v) "" :: argNames names rest

def typesOf (ss : List Shape) : String := ", ".intercalate (ss.map tensorType)

/-- Lines setting `e` to entry `k` (an `i32` name) of the array `arr` of `n` entries of shape `a`. -/
def entryLines (e arr k : String) (n : ℕ) (a : Shape) : List String :=
  let zeros := String.join (a.map fun _ => s!", {e}z")
  let idxTypes := String.join (a.map fun _ => ", tensor<i32>")
  (if a.isEmpty then [] else [s!"{e}z = stablehlo.constant dense<0> : tensor<i32>"]) ++
  [s!"{e}s = stablehlo.dynamic_slice {arr}, {k}{zeros}, sizes = [{", ".intercalate ((1 :: a).map toString)}] : ({tensorType (n :: a)}, tensor<i32>{idxTypes}) -> {tensorType (1 :: a)}",
   s!"{e} = stablehlo.reshape {e}s : ({tensorType (1 :: a)}) -> {tensorType a}"]

/-- Lines computing a program, and the names of its results. `names` are the names of the
variables in scope, innermost first, and `pfx` keeps names unique. -/
def emitTerm : {Γ : Scope} → {r : List Shape} → Term Γ r → List String → String →
    List String × List String
  | _, _, .ret xs, names, _ => ([], argNames names xs)
  | _, _, .op o xs body, names, pfx =>
    let res := pfx ++ "o"
    let (lines, outs) := emitOp o res (argNames names xs)
    let (rest, ret) := emitTerm body (outs ++ names) (pfx ++ "n")
    (lines ++ rest, ret)
  | _, _, @Term.loop _ as ss _ n arrays init step body, names, pfx =>
    let w := pfx ++ "w"
    let k := w ++ "i"
    let states := (List.range ss.length).map fun j => w ++ "s" ++ toString j
    let entries := (List.range as.length).map fun j => w ++ "e" ++ toString j
    let readLines := ((as.zip (argNames names arrays)).zip entries).flatMap fun ((a, arr), e) =>
      entryLines e arr k n a
    let (stepLines, stepRet) := emitTerm step (entries ++ states ++ names) (pfx ++ "b")
    let binds := ", ".intercalate ((k ++ " = " ++ w ++ "z") ::
      (states.zip (argNames names init)).map fun (s, i) => s ++ " = " ++ i)
    let stateTypes := String.join (ss.map fun s => ", " ++ tensorType s)
    let loopLines :=
      [s!"{w}z = stablehlo.constant dense<0> : tensor<i32>",
       s!"{w}r:{ss.length + 1} = stablehlo.while({binds}) : tensor<i32>{stateTypes}",
       " cond {",
       s!"  {w}n = stablehlo.constant dense<{n}> : tensor<i32>",
       s!"  {w}c = stablehlo.compare LT, {k}, {w}n, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>",
       s!"  stablehlo.return {w}c : tensor<i1>",
       "} do {"] ++
      (readLines ++ stepLines).map ("  " ++ ·) ++
      [s!"  {w}o = stablehlo.constant dense<1> : tensor<i32>",
       s!"  {w}x = stablehlo.add {k}, {w}o : tensor<i32>",
       s!"  stablehlo.return {", ".intercalate (s!"{w}x" :: stepRet)} : tensor<i32>{stateTypes}",
       "}"]
    let finals := (List.range ss.length).map fun j => s!"{w}r#{j + 1}"
    let (rest, ret) := emitTerm body (finals ++ names) (pfx ++ "a")
    (loopLines ++ rest, ret)

/-- **The StableHLO module** for a program on named tensor inputs (innermost variable first). -/
def toModule {ins r : List Shape} (t : Term ins r) : String :=
  let names := (List.range ins.length).map fun j => s!"%x{j}"
  let params := ", ".intercalate ((names.zip ins).map fun (n, s) => s!"{n}: {tensorType s}")
  let (lines, ret) := emitTerm t names "%v"
  s!"func.func @main({params}) -> ({typesOf r}) \{\n" ++
    "\n".intercalate (lines.map ("    " ++ ·)) ++
    s!"\n    return {", ".intercalate ret} : {typesOf r}\n}\n"

end Axle.Backend
