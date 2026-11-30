import Axle.Trusted.Semantics.Meaning
import Axle.Trusted.Print

/-! # Trusted: Axle's assumptions, as axioms

Everything between a user's function and the StableHLO program it compiles to is proven or checked
by Lean's kernel. What remains, that XLA computes what that program means, is assumed. This file
states it as Lean axioms, in three parts that are checked against different sources:

* **Each operation** (`spec_constant`, …, `spec_reshape`): an operation written as StableHLO,
  `Op.form`, computes what the StableHLO specification says, which is `Op.meaning`. One axiom per
  operation, entrywise function, comparison and reduction, each checked against its section of the
  specification.
* **Programs** (`spec_module`): a module Axle prints, `Prog.toModule`, computes its operations in
  order, its loops step by step, and returns its results, as the specification says modules do.
  Checked against the printer.
* **XLA** (`xla_implements_spec`): XLA computes what the specification says a module Axle prints
  computes. A claim about XLA, not about Axle.

`spec.op`, `spec.module` and `exec` are opaque: Lean knows nothing about them but these axioms. From
the three parts, `xla_computes` proves that XLA computes what a program means, and every theorem
about what runs depends on the axioms, so `#print axioms` shows them.

The axioms are about exact values: real numbers for floats. XLA computes in `f32` or `f64`,
rounding the result of each operation; that, and that the C bridge hands buffers to XLA and back
unchanged (`Axle/Trusted/Runtime/`), are assumed outside Lean.

What is trusted: the axioms of this file. They are consistent as long as two operations, or two
programs, written as the same text compute the same, that is, as long as the text is what it stands
for; that is part of what is assumed. -/

namespace Axle.StableHLO

instance (t : TensorType) : Nonempty t.Val := ⟨fun _ => t.elem.zero⟩

theorem Vals.nonempty : (ts : List TensorType) → Nonempty (Vals ts)
  | [] => ⟨()⟩
  | t :: ts => ⟨(fun _ => t.elem.zero, Classical.choice (Vals.nonempty ts))⟩

instance (ts : List TensorType) : Nonempty (Vals ts) := Vals.nonempty ts

/-- What the StableHLO specification says the operation written `text`, with its operands named
`%operand0`, `%operand1`, …, computes from operands of types `ins`, as a value of type `t`, on exact
values. -/
noncomputable opaque spec.op (text : String) (ins : List TensorType) (t : TensorType) :
    Vals ins → t.Val

/-- What the StableHLO specification says the module `text` computes from inputs of types `ins`, as
results of types `out`, on exact values. -/
noncomputable opaque spec.module (text : String) (ins out : List TensorType) : Vals ins → Vals out

/-- What XLA computes, running the StableHLO module `text` on inputs of types `ins`, as results of
types `out`, on exact values. -/
noncomputable opaque exec (text : String) (ins out : List TensorType) : Vals ins → Vals out

/-! ## Each operation -/

/-- `stablehlo.constant`, as Axle prints it, is a tensor with every entry the literal `c`, read as an
exact value. For a float, that is the fraction its location `loc("num/den")` records: the bits
before it are the nearest float, and rounding to it is outside the axioms, like every other
rounding ([specification](https://openxla.org/stablehlo/spec#constant)). -/
axiom spec_constant (t : TensorType) (c : t.elem.Lit) :
    spec.op (Op.constant t c).form [] t = (Op.constant t c).meaning

/-- `stablehlo.iota` along dimension `dim` is the `i32` tensor whose entry at each position is that
position's coordinate along `dim` ([specification](https://openxla.org/stablehlo/spec#iota)). -/
axiom spec_iota (s : Shape) (dim : Fin s.length) :
    spec.op (Op.iota s dim).form [] ⟨s, .i32⟩ = (Op.iota s dim).meaning

/-- `stablehlo.negate` computes `-x` at each position ([specification](https://openxla.org/stablehlo/spec#negate)). -/
axiom spec_negate (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .negate ft s).form _ _ = (Op.unary .negate ft s).meaning

/-- `stablehlo.abs` computes `|x|` at each position ([specification](https://openxla.org/stablehlo/spec#abs)). -/
axiom spec_abs (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .abs ft s).form _ _ = (Op.unary .abs ft s).meaning

/-- `stablehlo.sqrt` computes `√x` at each position, for `x ≥ 0`. Where `x < 0` the specification
says NaN and the model says `0`, and Axle's theorems say nothing about such inputs
([specification](https://openxla.org/stablehlo/spec#sqrt)). -/
axiom spec_sqrt (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .sqrt ft s).form _ _ = (Op.unary .sqrt ft s).meaning

/-- `stablehlo.exponential` computes `exp x` at each position
([specification](https://openxla.org/stablehlo/spec#exponential)). -/
axiom spec_exponential (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .exponential ft s).form _ _ = (Op.unary .exponential ft s).meaning

/-- `stablehlo.sign` computes `-1`, `0` or `1` at each position, as `x` is negative, zero or positive
([specification](https://openxla.org/stablehlo/spec#sign)). -/
axiom spec_sign (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .sign ft s).form _ _ = (Op.unary .sign ft s).meaning

/-- `stablehlo.add` computes `x + y` at each position ([specification](https://openxla.org/stablehlo/spec#add)). -/
axiom spec_add (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .add ft s).form _ _ = (Op.binary .add ft s).meaning

/-- `stablehlo.subtract` computes `x - y` at each position
([specification](https://openxla.org/stablehlo/spec#subtract)). -/
axiom spec_subtract (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .subtract ft s).form _ _ = (Op.binary .subtract ft s).meaning

/-- `stablehlo.multiply` computes `x · y` at each position
([specification](https://openxla.org/stablehlo/spec#multiply)). -/
axiom spec_multiply (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .multiply ft s).form _ _ = (Op.binary .multiply ft s).meaning

/-- `stablehlo.divide` computes `x / y` at each position, for `y ≠ 0`. Where `y = 0` the
specification says infinity or NaN and the model says `0`, and Axle's theorems say nothing about
such inputs ([specification](https://openxla.org/stablehlo/spec#divide)). -/
axiom spec_divide (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .divide ft s).form _ _ = (Op.binary .divide ft s).meaning

/-- `stablehlo.compare` with `EQ` computes, at each position, whether `x = y`
([specification](https://openxla.org/stablehlo/spec#compare)). -/
axiom spec_compare_eq (t : TensorType) :
    spec.op (Op.compare .eq t).form _ _ = (Op.compare .eq t).meaning

/-- `stablehlo.select` computes, at each position, `y` where the predicate `p` is true and `z` where
it is false ([specification](https://openxla.org/stablehlo/spec#select)). -/
axiom spec_select (t : TensorType) : spec.op (Op.select t).form _ _ = (Op.select t).meaning

/-- `stablehlo.broadcast_in_dim` onto new leading dimensions `s` repeats a tensor of shape `t`: entry
`[i, j]` of the result, for positions `i` of `s` and `j` of `t`, is entry `[j]` of the operand
([specification](https://openxla.org/stablehlo/spec#broadcast_in_dim)). -/
axiom spec_broadcast (e : ElemType) (s t : Shape) :
    spec.op (Op.broadcast e s t).form _ _ = (Op.broadcast e s t).meaning

/-- `stablehlo.dot_general` with batch dimensions `b` and contracting dimensions `k` computes, for each
batch position `p`, position `i` of `m` and position `j` of `n`, the sum over positions `l` of
`k` of `x[p, i, l] · y[p, l, j]` ([specification](https://openxla.org/stablehlo/spec#dot_general)). -/
axiom spec_dotGeneral (ft : FloatType) (b m k n : Shape) :
    spec.op (Op.dotGeneral ft b m k n).form _ _ = (Op.dotGeneral ft b m k n).meaning

/-- `stablehlo.transpose` keeping the leading dimensions `b` and swapping blocks `s` and `t` computes
the tensor whose entry `[p, j, i]`, for positions `p` of `b`, `j` of `t` and `i` of `s`, is entry
`[p, i, j]` of the operand ([specification](https://openxla.org/stablehlo/spec#transpose)). -/
axiom spec_transpose (e : ElemType) (b s t : Shape) :
    spec.op (Op.transpose e b s t).form _ _ = (Op.transpose e b s t).meaning

/-- `stablehlo.reduce` with `stablehlo.add` over the trailing dimensions `t` computes, at each position
`i` of `s`, the initial value plus the sum over positions `j` of `t` of `x[i, j]`
([specification](https://openxla.org/stablehlo/spec#reduce)). -/
axiom spec_reduce_add (ft : FloatType) (s t : Shape) :
    spec.op (Op.reduce .add ft s t).form _ _ = (Op.reduce .add ft s t).meaning

/-- `stablehlo.dynamic_slice` of one entry along the leading dimension, at an `i32` start `k`, computes
the slice `x[c]`, where `c` is `k` clamped to `0, …, n - 1`
([specification](https://openxla.org/stablehlo/spec#dynamic_slice)). -/
axiom spec_dynamicSlice (e : ElemType) (n : Nat) (s : Shape) :
    spec.op (Op.dynamicSlice e n s).form _ _ = (Op.dynamicSlice e n s).meaning

/-- `stablehlo.reshape` computes a tensor of shape `s` with the same entries in row-major order: entry
number `q` of the result, counting in row-major order, is entry number `q` of the operand
([specification](https://openxla.org/stablehlo/spec#reshape)). -/
axiom spec_reshape (t : TensorType) (s : Shape) (h : t.shape.size = s.size) :
    spec.op (Op.reshape t s h).form _ _ = (Op.reshape t s h).meaning

/-! ## Programs -/

/-- A module Axle prints computes what the specification says its `func.func @main` does: each
operation in order, each value named once and used later, each `stablehlo.while` running its body
while its `i32` counter, from `0`, is below its bound, and `return` giving the results. In Lean:
the program's meaning with each operation meaning what the specification says it computes
([specification](https://openxla.org/stablehlo/spec#programs)). -/
axiom spec_module {ins out : List TensorType} (p : Prog ins out) :
    spec.module p.toModule ins out = p.meaningWith fun o => spec.op o.form _ _

/-! ## XLA -/

/-- XLA, running a module Axle prints, computes what the StableHLO specification says it computes,
on exact values. This is the one claim about XLA rather than about Axle: that XLA implements the
specification. That it does so in `f32` or `f64`, rounding each operation, is outside the axioms. -/
axiom xla_implements_spec {ins out : List TensorType} (p : Prog ins out) :
    exec p.toModule ins out = spec.module p.toModule ins out

/-! ## What follows -/

/-- Every operation, written as StableHLO, computes its meaning. -/
theorem spec_op_form : {ins : List TensorType} → {t : TensorType} → (o : Op ins t) →
    spec.op o.form ins t = o.meaning
  | _, _, .constant t c => spec_constant t c
  | _, _, .iota s dim => spec_iota s dim
  | _, _, .unary .negate ft s => spec_negate ft s
  | _, _, .unary .abs ft s => spec_abs ft s
  | _, _, .unary .sqrt ft s => spec_sqrt ft s
  | _, _, .unary .exponential ft s => spec_exponential ft s
  | _, _, .unary .sign ft s => spec_sign ft s
  | _, _, .binary .add ft s => spec_add ft s
  | _, _, .binary .subtract ft s => spec_subtract ft s
  | _, _, .binary .multiply ft s => spec_multiply ft s
  | _, _, .binary .divide ft s => spec_divide ft s
  | _, _, .compare .eq t => spec_compare_eq t
  | _, _, .select t => spec_select t
  | _, _, .broadcast e s t => spec_broadcast e s t
  | _, _, .dotGeneral ft b m k n => spec_dotGeneral ft b m k n
  | _, _, .transpose e b s t => spec_transpose e b s t
  | _, _, .reduce .add ft s t => spec_reduce_add ft s t
  | _, _, .dynamicSlice e n s => spec_dynamicSlice e n s
  | _, _, .reshape t s h => spec_reshape t s h

/-- **XLA computes what a program means**: running the StableHLO Axle prints for a program computes,
on exact values, the program's meaning. -/
theorem xla_computes {ins out : List TensorType} (p : Prog ins out) :
    exec p.toModule ins out = p.meaning := by
  rw [xla_implements_spec, spec_module, ← Prog.meaningWith_meaning]
  congr
  funext _ _ o
  exact spec_op_form o

end Axle.StableHLO
