import Axle

/-! # Axle's axioms are consistent

Fails the build unless Axle's axioms have a model. `Model.Axioms M` states every axiom of
`Axle/Trusted/Axioms.lean` about a choice `M` of the opaque constants `spec.op`, `spec.module` and
`exec`. `axioms_hold` proves it for Axle's constants from the axioms, which typechecks only if each
clause is exactly its axiom, and its axioms are pinned to be all of them. `consistent` proves it,
from Lean's standard axioms alone, for the model in which each constant is the meaning. So the
axioms cannot prove `False`: replacing the constants by the model turns any proof from them into
one without them. -/

namespace Axle.Tests.Consistency

open StableHLO

/-- A choice of what Axle's opaque constants are. -/
structure Model where
  /-- What each operation computes (`spec.op`). -/
  op : ∀ {ins : List TensorType} {t : TensorType}, Op ins t → Vals ins → t.Val
  /-- What each module computes (`spec.module`). -/
  module : ∀ {ins out : List TensorType}, Prog ins out → Vals ins → Vals out
  /-- What XLA computes (`exec`). -/
  exec : ∀ {ins out : List TensorType}, Prog ins out → Vals ins → Vals out

/-- **Axle's axioms**, about the model `M`, one clause per axiom and in the same order. -/
def Model.Axioms (M : Model) : Prop :=
  (∀ (t : TensorType) (c : t.elem.Lit), M.op (Op.constant t c) = (Op.constant t c).meaning) ∧
  (∀ (s : Shape) (dim : Fin s.length), M.op (Op.iota s dim) = (Op.iota s dim).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.unary .negate ft s) = (Op.unary .negate ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.unary .abs ft s) = (Op.unary .abs ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.unary .sqrt ft s) = (Op.unary .sqrt ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape),
    M.op (Op.unary .exponential ft s) = (Op.unary .exponential ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.unary .sign ft s) = (Op.unary .sign ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.binary .add ft s) = (Op.binary .add ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape),
    M.op (Op.binary .subtract ft s) = (Op.binary .subtract ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape),
    M.op (Op.binary .multiply ft s) = (Op.binary .multiply ft s).meaning) ∧
  (∀ (ft : FloatType) (s : Shape), M.op (Op.binary .divide ft s) = (Op.binary .divide ft s).meaning) ∧
  (∀ (t : TensorType), M.op (Op.compare .eq t) = (Op.compare .eq t).meaning) ∧
  (∀ (t : TensorType), M.op (Op.select t) = (Op.select t).meaning) ∧
  (∀ (e : ElemType) (s t : Shape), M.op (Op.broadcast e s t) = (Op.broadcast e s t).meaning) ∧
  (∀ (ft : FloatType) (b m k n : Shape),
    M.op (Op.dotGeneral ft b m k n) = (Op.dotGeneral ft b m k n).meaning) ∧
  (∀ (e : ElemType) (b s t : Shape), M.op (Op.transpose e b s t) = (Op.transpose e b s t).meaning) ∧
  (∀ (ft : FloatType) (s t : Shape), M.op (Op.reduce .add ft s t) = (Op.reduce .add ft s t).meaning) ∧
  (∀ (e : ElemType) (n : Nat) (s : Shape),
    M.op (Op.dynamicSlice e n s) = (Op.dynamicSlice e n s).meaning) ∧
  (∀ (t : TensorType) (s : Shape) (h : t.shape.size = s.size),
    M.op (Op.reshape t s h) = (Op.reshape t s h).meaning) ∧
  (∀ {ins out : List TensorType} (p : Prog ins out), M.module p = p.meaningWith fun o => M.op o) ∧
  (∀ {ins out : List TensorType} (p : Prog ins out), M.exec p = M.module p)

/-- Axle's constants, as a model. -/
noncomputable def axle : Model := ⟨spec.op, spec.module, exec⟩

/-- Axle's axioms say exactly `Model.Axioms` of Axle's constants. -/
theorem axioms_hold : axle.Axioms :=
  ⟨spec_constant, spec_iota, spec_negate, spec_abs, spec_sqrt, spec_exponential, spec_sign,
    spec_add, spec_subtract, spec_multiply, spec_divide, spec_compare_eq, spec_select,
    spec_broadcast, spec_dotGeneral, spec_transpose, spec_reduce_add, spec_dynamicSlice,
    spec_reshape, spec_module, xla_implements_spec⟩

/-- The model in which every constant is the meaning. -/
noncomputable def meanings : Model := ⟨fun o => o.meaning, fun p => p.meaning, fun p => p.meaning⟩

/-- **Axle's axioms are consistent**: they hold of `meanings`, from Lean's standard axioms alone. -/
theorem consistent : meanings.Axioms :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl,
    fun _ _ => rfl, fun _ => rfl, fun _ => rfl, fun _ _ _ => rfl, fun _ _ _ _ _ => rfl,
    fun _ _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl, fun _ _ _ => rfl,
    fun p => (Prog.meaningWith_meaning p).symm, fun _ => rfl⟩

/--
info: 'Axle.Tests.Consistency.axioms_hold' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 spec_abs,
 spec_add,
 spec_broadcast,
 spec_compare_eq,
 spec_constant,
 spec_divide,
 spec_dotGeneral,
 spec_dynamicSlice,
 spec_exponential,
 spec_iota,
 spec_module,
 spec_multiply,
 spec_negate,
 spec_reduce_add,
 spec_reshape,
 spec_select,
 spec_sign,
 spec_sqrt,
 spec_subtract,
 spec_transpose,
 xla_implements_spec]
-/
#guard_msgs in #print axioms axioms_hold

/-- info: 'Axle.Tests.Consistency.consistent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms consistent

end Axle.Tests.Consistency
