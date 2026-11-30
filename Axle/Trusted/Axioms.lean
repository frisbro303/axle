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

/-- `stablehlo.constant`: every entry the literal. -/
axiom spec_constant (t : TensorType) (c : t.elem.Lit) :
    spec.op (Op.constant t c).form [] t = (Op.constant t c).meaning

/-- `stablehlo.iota`: each entry its coordinate along `dim`. -/
axiom spec_iota (s : Shape) (dim : Fin s.length) :
    spec.op (Op.iota s dim).form [] ⟨s, .i32⟩ = (Op.iota s dim).meaning

/-- `stablehlo.negate`, entry by entry. -/
axiom spec_negate (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .negate ft s).form _ _ = (Op.unary .negate ft s).meaning

/-- `stablehlo.abs`, entry by entry. -/
axiom spec_abs (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .abs ft s).form _ _ = (Op.unary .abs ft s).meaning

/-- `stablehlo.sqrt`, entry by entry. -/
axiom spec_sqrt (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .sqrt ft s).form _ _ = (Op.unary .sqrt ft s).meaning

/-- `stablehlo.exponential`, entry by entry. -/
axiom spec_exponential (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .exponential ft s).form _ _ = (Op.unary .exponential ft s).meaning

/-- `stablehlo.sign`, entry by entry. -/
axiom spec_sign (ft : FloatType) (s : Shape) :
    spec.op (Op.unary .sign ft s).form _ _ = (Op.unary .sign ft s).meaning

/-- `stablehlo.add`, entry by entry. -/
axiom spec_add (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .add ft s).form _ _ = (Op.binary .add ft s).meaning

/-- `stablehlo.subtract`, entry by entry. -/
axiom spec_subtract (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .subtract ft s).form _ _ = (Op.binary .subtract ft s).meaning

/-- `stablehlo.multiply`, entry by entry. -/
axiom spec_multiply (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .multiply ft s).form _ _ = (Op.binary .multiply ft s).meaning

/-- `stablehlo.divide`, entry by entry. -/
axiom spec_divide (ft : FloatType) (s : Shape) :
    spec.op (Op.binary .divide ft s).form _ _ = (Op.binary .divide ft s).meaning

/-- `stablehlo.compare` with `EQ`, entry by entry. -/
axiom spec_compare_eq (t : TensorType) :
    spec.op (Op.compare .eq t).form _ _ = (Op.compare .eq t).meaning

/-- `stablehlo.select`: each entry from the second operand where the first is true, else from the
third. -/
axiom spec_select (t : TensorType) : spec.op (Op.select t).form _ _ = (Op.select t).meaning

/-- `stablehlo.broadcast_in_dim` onto new leading dimensions. -/
axiom spec_broadcast (e : ElemType) (s t : Shape) :
    spec.op (Op.broadcast e s t).form _ _ = (Op.broadcast e s t).meaning

/-- `stablehlo.dot_general` with batch dimensions, contracting one block of dimensions. -/
axiom spec_dotGeneral (ft : FloatType) (b m k n : Shape) :
    spec.op (Op.dotGeneral ft b m k n).form _ _ = (Op.dotGeneral ft b m k n).meaning

/-- `stablehlo.transpose` swapping two blocks of dimensions after the batch dimensions. -/
axiom spec_transpose (e : ElemType) (b s t : Shape) :
    spec.op (Op.transpose e b s t).form _ _ = (Op.transpose e b s t).meaning

/-- `stablehlo.reduce` with `stablehlo.add`: a sum over the trailing dimensions, from the initial
value. -/
axiom spec_reduce_add (ft : FloatType) (s t : Shape) :
    spec.op (Op.reduce .add ft s t).form _ _ = (Op.reduce .add ft s t).meaning

/-- `stablehlo.dynamic_slice` of one entry along the leading dimension, its start clamped. -/
axiom spec_dynamicSlice (e : ElemType) (n : Nat) (s : Shape) :
    spec.op (Op.dynamicSlice e n s).form _ _ = (Op.dynamicSlice e n s).meaning

/-- `stablehlo.reshape`: the same entries, in row-major order. -/
axiom spec_reshape (t : TensorType) (s : Shape) (h : t.shape.size = s.size) :
    spec.op (Op.reshape t s h).form _ _ = (Op.reshape t s h).meaning

/-! ## Programs -/

/-- A module Axle prints computes, as the specification says, its operations in order, each meaning
what the specification says that operation does, its loops step by step, and returns its
results. -/
axiom spec_module {ins out : List TensorType} (p : Prog ins out) :
    spec.module p.toModule ins out = p.meaningWith fun o => spec.op o.form _ _

/-! ## XLA -/

/-- XLA computes what the StableHLO specification says a module Axle prints computes. -/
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
