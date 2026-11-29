import Axle
import Lean.Meta.Instances

/-! # The reference is complete

Fails the build if a user-facing definition is missing from the manual's reference
(`docs/AxleManual/Reference.lean`). User-facing means: declared in a module users work with (the
API for programs, running them, and exact values), documented, and not internal, private, an
instance, a structure's field (shown with its structure) or notation (shown with its function).
The reference lists each with `{docstring Name}`. -/

open Lean

namespace Axle.Tests.Docs

/-- The modules whose declarations users work with. -/
def userModules : List Name :=
  [`Axle.Trace.Ops, `Axle.Trace.Value, `Axle.Trace.Jit, `Axle.Trusted.Runtime.PJRT, `Axle.Tensor.Shape]

/-- Namespaces in those modules that are not for users. -/
def internalPrefixes : List Name := [`Axle.Internal, `Axle.StableHLO]

/-- The user-facing declarations. -/
def userFacing : CoreM (Array Name) := do
  let env ← getEnv
  let mut out := #[]
  for (n, _) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? n | continue
    unless userModules.contains env.header.moduleNames[idx.toNat]! do continue
    if n.isInternal || isPrivateName n || Meta.isInstanceCore env n then continue
    if internalPrefixes.any (·.isPrefixOf n) then continue
    if (← isProjectionFn n) || (env.find? n).any (·.isCtor) then continue
    if (n.toString.splitOn "«term").length > 1 then continue
    if (← findDocString? env n).isNone then continue
    out := out.push n
  return out.qsort (·.toString < ·.toString)

/-- The names the reference lists. -/
def listed (text : String) : List String :=
  (text.splitOn "{docstring ").drop 1 |>.map fun s => (s.splitOn "}").headD ""

/-- The user-facing declarations the reference does not list. -/
def missing : CoreM (List Name) := do
  let text ← IO.FS.readFile "docs/AxleManual/Reference.lean"
  let names := listed text
  return (← userFacing).toList.filter fun n => !names.contains n.toString

end Axle.Tests.Docs

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Docs.missing
