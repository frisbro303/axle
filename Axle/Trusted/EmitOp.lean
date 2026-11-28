import Axle.StableHLO.Op

/-! # Trusted: each operation's StableHLO

**Everything in `Axle/Trusted/` is assumed, not proven.** Axle's operations (`Op`,
`Axle/StableHLO/`) model StableHLO's: `emitOp` prints, for each operation, the StableHLO that
computes it. That is one StableHLO op, except for `identity` (`iota`, `compare`, `select`), `scale`
(`broadcast_in_dim`, `multiply`) and `sum` (a `reduce` with `add`), plus the constants these need.

What is trusted: on XLA, the lines `emitOp o` prints compute the meaning `Op.meaning o`, in
`Float32` arithmetic. That is, the results are those of the exact meaning up to the rounding of
each floating-point operation, which Axle does not analyse. This fails where `Float32` has no
counterpart of the meaning: division by zero and square roots of negative numbers (whose meaning
is `0` in Lean, while XLA returns infinity or NaN), and overflow. -/

namespace Axle.Backend

/-- The `Float32` nearest (up to double rounding) to a rational: `num / den` in `Float`, then
rounded to `Float32`. Rational literals are printed this way. -/
def ratToF32 (q : ℚ) : Float32 := (Float.ofInt q.num / Float.ofNat q.den).toFloat32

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

/-- StableHLO's name for an entrywise function of one argument. -/
def UnOp.name : UnOp → String
  | .neg => "negate"
  | .abs => "abs"
  | .sqrt => "sqrt"
  | .exp => "exponential"

/-- StableHLO's name for an entrywise function of two arguments. -/
def BinOp.name : BinOp → String
  | .add => "add"
  | .sub => "subtract"
  | .mul => "multiply"
  | .div => "divide"

/-- **The StableHLO of an operation** (trusted): lines computing its results from the argument
names `a`, and the names of its results. -/
def emitOp {ins outs : List Shape} (o : Op ins outs) (res : String) (a : List String) :
    List String × List String :=
  let x := a.getD 0 ""
  let y := a.getD 1 ""
  match o with
  | .const s c =>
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
  | .unary f s => ([s!"{res} = stablehlo.{UnOp.name f} {x} : {tensorType s}"], [res])
  | .binary f s => ([s!"{res} = stablehlo.{BinOp.name f} {x}, {y} : {tensorType s}"], [res])
  | .scale s =>
    ([s!"{res}b = stablehlo.broadcast_in_dim {x}, dims = [] : ({tensorType []}) -> {tensorType s}",
      s!"{res} = stablehlo.multiply {res}b, {y} : {tensorType s}"], [res])
  | .matmul m k n =>
    ([s!"{res} = stablehlo.dot_general {x}, {y}, contracting_dims = [1] x [0] : ({tensorType [m, k]}, {tensorType [k, n]}) -> {tensorType [m, n]}"],
     [res])
  | .mulVec m n =>
    ([s!"{res} = stablehlo.dot_general {x}, {y}, contracting_dims = [1] x [0] : ({tensorType [m, n]}, {tensorType [n]}) -> {tensorType [m]}"],
     [res])
  | .dot n =>
    ([s!"{res} = stablehlo.dot_general {x}, {y}, contracting_dims = [0] x [0] : ({tensorType [n]}, {tensorType [n]}) -> {tensorType []}"],
     [res])
  | .transpose m n =>
    ([s!"{res} = stablehlo.transpose {x}, dims = [1, 0] : ({tensorType [m, n]}) -> {tensorType [n, m]}"],
     [res])
  | .sum n =>
    ([s!"{res}z = stablehlo.constant dense<0.000000e+00> : {tensorType []}",
      s!"{res} = stablehlo.reduce({x} init: {res}z) applies stablehlo.add across dimensions = [0] : ({tensorType [n]}, {tensorType []}) -> {tensorType []}"],
     [res])

end Axle.Backend
