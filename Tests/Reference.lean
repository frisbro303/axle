import Axle
import Lean.Meta.Instances

/-! # The reference

What the reference (`docs/src/reference.md`) lists, section by section, which
`docs/generate.lean` renders. The build fails if a documented declaration of a module users work
with is missing from it. -/

open Lean Meta

namespace Axle.Docs

/-- An entry: a declaration, and for syntax, how it is written. -/
structure Entry where
  /-- The declaration. -/
  name : Name
  /-- How syntax is written, shown instead of its signature. -/
  form : Option String := none

/-- The reference, section by section. -/
def sections : List (String × String × List Entry) :=
  [ ("Declaring functions",
      "A numerical function is a Mathlib definition marked `@[jit]`.",
      [⟨``Axle.Reify.jitAttr, "@[jit] def f (x : ℝ^[n]) … : … := …"⟩,
       ⟨``Axle.Reify.jitDifferentiable, "@[jit] def f … := … differentiable_by tac"⟩]),
    ("Notation",
      "Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.",
      [⟨``Axle.arrayType, "ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]"⟩, ⟨``Axle.matrixEntry, "A[i, j]"⟩, ⟨``Axle.tensorEntry, "T[i, j, k, …]"⟩,
       ⟨``Axle.build, "⊞ i => e    ⊞ i j => e"⟩, ⟨``Axle.normSqStx, "‖x‖₂²"⟩, ⟨``Axle.normSq, none⟩, ⟨``Axle.normSq_eq, none⟩,
       ⟨``Axle.mulVec_eq, none⟩, ⟨``Axle.nabla, none⟩,
       ⟨``Axle.nabla_vector, none⟩, ⟨``Axle.gradView, none⟩, ⟨``Axle.jvp, none⟩,
       ⟨``Axle.jvp_vector, none⟩, ⟨``Axle.jvp_scalar, none⟩, ⟨``Axle.jvpView, none⟩,
       ⟨``Axle.HasShape, none⟩]),
    ("Tensors",
      "Arrays of floats in memory, which `f.run` takes and returns.",
      [⟨``Axle.Tensor, none⟩, ⟨``Axle.Tensor.ofList, none⟩, ⟨``Axle.Tensor.fill, none⟩,
       ⟨``Axle.Tensor.ofFn, none⟩, ⟨``Axle.Tensor.get, none⟩, ⟨``Axle.Tensor.getFlat, none⟩,
       ⟨``Axle.Tensor.toList, none⟩, ⟨``Axle.Tensor.rows, none⟩,
       ⟨``Axle.StableHLO.FloatType, none⟩, ⟨``Axle.RunsIn, none⟩]),
    ("Programs",
      "What `@[jit]` builds, `f.program`, which `f.run_computes` says computes `f`.",
      [⟨``Axle.Program, none⟩, ⟨``Axle.Program.meaning, none⟩, ⟨``Axle.Program.compile, none⟩,
       ⟨``Axle.Program.compile_meaning, none⟩, ⟨``Axle.Program.Bound, none⟩,
       ⟨``Axle.Program.compile_isSome, none⟩, ⟨``Axle.Program.run, none⟩,
       ⟨``Axle.Program.module, none⟩, ⟨``Axle.Program.runModule, none⟩,
       ⟨``Axle.Program.runModule_modules, none⟩,
       ⟨``Axle.Program.stablehlo, none⟩, ⟨``Axle.Program.xla, none⟩, ⟨``Axle.Program.xla_eq, none⟩]),
    ("Inside programs",
      "Expressions, their operations, and the proofs that compiling and differentiating them are correct.",
      [⟨``Axle.Expr, none⟩, ⟨``Axle.FOp, none⟩, ⟨``Axle.FOp.meaning, none⟩, ⟨``Axle.FOp.emit, none⟩,
       ⟨``Axle.FOp.emit_spec, none⟩, ⟨``Axle.Expr.compile_spec, none⟩, ⟨``Axle.Expr.anf, none⟩,
       ⟨``Axle.Expr.anf_eval, none⟩, ⟨``Axle.Expr.simp, none⟩, ⟨``Axle.Expr.simp_eval, none⟩,
       ⟨``Axle.back, none⟩,
       ⟨``Axle.back_gradient, none⟩, ⟨``Axle.tangent, none⟩, ⟨``Axle.tangent_spec, none⟩,
       ⟨``Axle.gradExpr, none⟩, ⟨``Axle.gradExpr_eval, none⟩, ⟨``Axle.jvpExpr, none⟩, ⟨``Axle.jvpExpr_eval, none⟩,
       ⟨``Axle.SmoothAt, none⟩, ⟨``Axle.diffAt_back, none⟩, ⟨``Axle.diffAt_tangent, none⟩,
       ⟨``Axle.smoothAt_back, none⟩, ⟨``Axle.smoothAt_tangent, none⟩,
       ⟨``Axle.DiffAt, none⟩,
       ⟨``Axle.StableHLO.UnaryFn.differentiableAt_iff, none⟩,
       ⟨``Axle.StableHLO.BinaryFn.differentiableAt_iff, none⟩, ⟨``Axle.StableHLO.Op.meaning, none⟩]),
    ("The assumptions",
      "Axle's axioms, in `Axle/Trusted/Axioms.lean`, and what follows from them.",
      [⟨``Axle.StableHLO.exec, none⟩, ⟨``Axle.StableHLO.spec.op, none⟩,
       ⟨``Axle.StableHLO.spec.module, none⟩] ++
      ([``Axle.StableHLO.spec_constant, ``Axle.StableHLO.spec_iota, ``Axle.StableHLO.spec_negate,
        ``Axle.StableHLO.spec_abs, ``Axle.StableHLO.spec_sqrt, ``Axle.StableHLO.spec_exponential,
        ``Axle.StableHLO.spec_sign, ``Axle.StableHLO.spec_add, ``Axle.StableHLO.spec_subtract,
        ``Axle.StableHLO.spec_multiply, ``Axle.StableHLO.spec_divide,
        ``Axle.StableHLO.spec_compare_eq, ``Axle.StableHLO.spec_select,
        ``Axle.StableHLO.spec_broadcast, ``Axle.StableHLO.spec_dotGeneral,
        ``Axle.StableHLO.spec_transpose,
        ``Axle.StableHLO.spec_dynamicSlice, ``Axle.StableHLO.spec_reshape,
        ``Axle.StableHLO.spec_module, ``Axle.StableHLO.xla_implements_spec,
        ``Axle.StableHLO.xla_computes].map fun n => ⟨n, none⟩)) ]

/-- Declarations of the modules users work with that users do not see. Helpers used in one module
are `private` instead, so that only these, which the runtime's modules share, need listing. -/
def notForUsers : List Name :=
  [``Axle.Buffer, ``Axle.Tensors]

/-- The modules whose declarations users work with. -/
def userModules : List Name :=
  [`Axle.Reify.Notation, `Axle.Reify.Command, `Axle.Trusted.Runtime.PJRT, `Axle.Program.Tensor]

/-- Documented declarations of those modules that users see. -/
def userFacing : CoreM (Array Name) := do
  let env ← getEnv
  let mut out := #[]
  for (n, _) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? n | continue
    unless userModules.contains env.header.moduleNames[idx.toNat]! do continue
    if n.isInternal || isPrivateName n || Meta.isInstanceCore env n then continue
    if (← isProjectionFn n) || (env.find? n).any (·.isCtor) then continue
    if (n.toString.splitOn "«term").length > 1 then continue
    if (`Axle.StableHLO).isPrefixOf n || (`Axle.Internal).isPrefixOf n then continue
    if notForUsers.contains n then continue
    if (← findDocString? env n).isNone then continue
    out := out.push n
  return out.qsort (·.toString < ·.toString)

/-- The documented user-facing declarations the reference does not list. -/
def missing : CoreM (List Name) := do
  let listed := sections.flatMap fun (_, _, es) => es.map (·.name)
  return (← userFacing).toList.filter (!listed.contains ·)

end Axle.Docs

/-- info: [] -/
#guard_msgs in #eval Axle.Docs.missing
