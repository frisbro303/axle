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

/-- The primitives, in the order of `Axle/Trusted/Primitives.lean`, which the page on trust shows
as what Axle assumes. -/
def primitives : List Name :=
  [``Axle.HLO.constant, ``Axle.HLO.eye, ``Axle.HLO.negate, ``Axle.HLO.exponential, ``Axle.HLO.sqrt,
   ``Axle.HLO.abs, ``Axle.HLO.square, ``Axle.HLO.add, ``Axle.HLO.subtract, ``Axle.HLO.multiply,
   ``Axle.HLO.divide, ``Axle.HLO.broadcast, ``Axle.HLO.transpose, ``Axle.HLO.reduce, ``Axle.HLO.dot,
   ``Axle.HLO.mulVec, ``Axle.HLO.matmul]

/-- The reference, section by section. -/
def sections : List (String × String × List Entry) :=
  [ ("Declaring functions",
      "A numerical function is a Mathlib definition marked `@[axle]`.",
      [⟨``Axle.Compile.axleAttr, "@[axle] def f (x : ℝ^[n]) … : … := …"⟩]),
    ("Notation",
      "Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.",
      [⟨``Axle.arrayType, "ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]"⟩, ⟨``Axle.matrixEntry, "A[i, j]"⟩,
       ⟨``Axle.tensorEntry, "T[i, j, k, …]"⟩, ⟨``Axle.build, "⊞ i => e    ⊞ i j => e"⟩,
       ⟨``Axle.normSqStx, "‖x‖₂²"⟩, ⟨``Axle.normSq, none⟩, ⟨``Axle.normSq_eq, none⟩,
       ⟨``Axle.mulVec_eq, none⟩]),
    ("Gradients",
      "What `∇` is, from Mathlib's derivative, and the dot products that determine it.",
      [⟨``Axle.nabla, none⟩, ⟨``Axle.dot_nabla, none⟩, ⟨``Axle.nabla_vector, none⟩,
       ⟨``Axle.Dot, none⟩, ⟨``Axle.dot_real, none⟩, ⟨``Axle.dot_pi, none⟩,
       ⟨``Axle.dot_matrix, none⟩, ⟨``Axle.Dot.dot_add_right, none⟩,
       ⟨``Axle.Dot.dot_smul_right, none⟩, ⟨``Axle.Dot.dot_zero_left, none⟩,
       ⟨``Axle.Dot.dot_zero_right, none⟩, ⟨``Axle.Dot.dot_neg_right, none⟩,
       ⟨``Axle.Dot.dot_sum_right, none⟩]),
    ("How gradients are computed",
      "`@[axle]` computes `∇ f x` as the backward step of `f` from the cotangent `1`, built with one rule per operation, each proven from Mathlib's derivatives.",
      [⟨``Axle.HasRev, none⟩, ⟨``Axle.HasRev.nabla, none⟩, ⟨``Axle.rev_id, none⟩,
       ⟨``Axle.rev_const, none⟩, ⟨``Axle.rev_add, none⟩, ⟨``Axle.rev_sub, none⟩,
       ⟨``Axle.rev_neg, none⟩, ⟨``Axle.rev_smul, none⟩, ⟨``Axle.rev_exp, none⟩,
       ⟨``Axle.rev_sqrt, none⟩, ⟨``Axle.rev_abs, none⟩, ⟨``Axle.rev_sq, none⟩, ⟨``Axle.rev_pow, none⟩,
       ⟨``Axle.rev_div, none⟩, ⟨``Axle.hasFDerivAt_entry, none⟩, ⟨``Axle.rev_apply, none⟩,
       ⟨``Axle.rev_pi, none⟩, ⟨``Axle.rev_sum, none⟩, ⟨``Axle.rev_dot, none⟩,
       ⟨``Axle.rev_mulVec, none⟩, ⟨``Axle.rev_mul, none⟩, ⟨``Axle.rev_transpose, none⟩,
       ⟨``Axle.sum_one_smul, none⟩, ⟨``Axle.sum_mulVec_apply, none⟩, ⟨``Axle.sum_mul_apply, none⟩,
       ⟨``Axle.sum_apply_mul, none⟩, ⟨``Axle.add_apply₂, none⟩, ⟨``Axle.zero_apply₂, none⟩]),
    ("Tensors",
      "Arrays of floats in memory, which `f.run` takes and returns.",
      [⟨``Axle.Tensor, none⟩, ⟨``Axle.Tensor.ofList, none⟩, ⟨``Axle.Tensor.fill, none⟩,
       ⟨``Axle.Tensor.ofFn, none⟩, ⟨``Axle.Tensor.get, none⟩, ⟨``Axle.Tensor.toList, none⟩,
       ⟨``Axle.HLO.FloatType, none⟩, ⟨``Axle.HLO.FloatType.Scalar, none⟩,
       ⟨``Axle.HLO.FloatType.toFloat, none⟩, ⟨``Axle.HLO.FloatType.ofFloat, none⟩,
       ⟨``Axle.RunsIn, none⟩, ⟨``Axle.runModule, none⟩]),
    ("StableHLO's primitives",
      "What `f.hlo` is built from, in `Axle/Trusted/Primitives.lean`: tensors as Mathlib's types, and each StableHLO operation Axle uses as a Mathlib definition. That each lowers to its operation (`Axle/Trusted/Lower.lean`) is what Axle assumes.",
      [⟨``Axle.Shape, none⟩, ⟨``Axle.Shape.size, none⟩, ⟨``Axle.View, none⟩,
       ⟨``Axle.HLO.map, none⟩, ⟨``Axle.HLO.zip, none⟩, ⟨``Axle.HLO.lift1, none⟩,
       ⟨``Axle.HLO.lift2, none⟩, ⟨``Axle.HLO.sumN, none⟩, ⟨``Axle.HLO.fill, none⟩] ++
       primitives.map (⟨·, none⟩) ++ [⟨``Axle.HLO.lowerModule, none⟩]) ]

/-- Declarations of the modules users work with that users do not see. Helpers used in one module
are `private` instead, so that only these, which the runtime's modules share, need listing. -/
def notForUsers : List Name :=
  [``Axle.Buffer, ``Axle.Tensors, ``Axle.HLO.FloatType.bytes, ``Axle.HLO.FloatType.code]

/-- The modules whose declarations users work with. -/
def userModules : List Name :=
  [`Axle.Compile.Notation, `Axle.Compile.Command, `Axle.Compile.Gradient,
   `Axle.Trusted.Runtime.PJRT, `Axle.Tensor, `Axle.Trusted.Primitives]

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
    if (`Axle.Internal).isPrefixOf n then continue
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
