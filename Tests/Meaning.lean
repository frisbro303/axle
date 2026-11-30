import Tests.Jit

/-! # The guarantees rest on Lean's standard axioms only

Fails the build if the theorems that make what runs compute the function depend on anything but
Lean's standard axioms: the compiler's correctness (`Expr.compile_spec`, `Program.compile_meaning`),
the backward pass's (`back_gradient`), and, for one function of each kind, the theorem `@[jit]`
declares and Lean's kernel checked. -/

/-- info: 'Axle.Expr.compile_spec' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.Expr.compile_spec

/-- info: 'Axle.Program.compile_meaning' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.Program.compile_meaning

/-- info: 'Axle.back_gradient' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.back_gradient

/-- info: 'Axle.Tests.Jit.defect.run_computes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.Tests.Jit.defect.run_computes

/-- info: 'Axle.Tests.Jit.step.run_computes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.Tests.Jit.step.run_computes

/-- info: 'Axle.Tests.Jit.euler.run_computes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Axle.Tests.Jit.euler.run_computes

/-! What runs computes a function, `run_spec`, depends in addition on the axioms about the
operations its program has, and the two about modules and XLA, and on no other axiom of Axle's. The
loss `‖X * w - y‖₂²` is a product, a subtraction and a dot product, so its guarantee rests on the
axioms about `dot_general` and `subtract`. -/

/--
info: 'Axle.Tests.Jit.loss.run_spec' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 Axle.StableHLO.spec_dotGeneral,
 Axle.StableHLO.spec_module,
 Axle.StableHLO.spec_subtract,
 Axle.StableHLO.xla_implements_spec]
-/
#guard_msgs in #print axioms Axle.Tests.Jit.loss.run_spec

/-! A long program's guarantee rests on the axioms of its few kinds of operation. -/

/--
info: 'Axle.Tests.Jit.long.run_spec' depends on axioms: [propext,
 Classical.choice,
 Quot.sound,
 Axle.StableHLO.spec_add,
 Axle.StableHLO.spec_dotGeneral,
 Axle.StableHLO.spec_module,
 Axle.StableHLO.spec_multiply,
 Axle.StableHLO.xla_implements_spec]
-/
#guard_msgs in #print axioms Axle.Tests.Jit.long.run_spec
