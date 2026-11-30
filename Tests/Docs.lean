import Axle
import Lean.Meta.Instances

/-! # Everything is documented

Fails the build if a definition, structure, class or inductive type of Axle has no docstring. Only
what Lean generates is exempt: constructors' and structures' auxiliary functions, instances' own
fields, the parts of a `match`, and the like. Theorems are documented where they matter, but not
required to be. -/

open Lean Meta

namespace Axle.Tests.Docs

/-- Names Lean generates for inductive types, structures and derived instances. -/
def generated : List String :=
  ["ctorIdx", "noConfusionType", "ctorElimType", "ofNat", "go", "repr", "decEq"]

/-- The undocumented declarations of Axle's modules. -/
def undocumented : MetaM (List Name) := do
  let env ← getEnv
  let mut out := #[]
  for (n, ci) in env.constants.map₁.toList do
    let some idx := env.getModuleIdxFor? n | continue
    unless (`Axle).isPrefixOf env.header.moduleNames[idx.toNat]! do continue
    if n.isInternal || isPrivateName n || ci.isTheorem || ci.isCtor then continue
    if ci matches .recInfo _ then continue
    if (← isProjectionFn n) || isAuxRecursor env n || isNoConfusion env n then continue
    if Meta.isInstanceCore env n then continue
    if (n.toString.splitOn "match_").length > 1 || (n.toString.splitOn "proof_").length > 1 then
      continue
    if generated.contains n.getString! || n.getPrefix.getString!.startsWith "inst" then continue
    if (← findDocString? env n).isNone then out := out.push n
  return (out.qsort (·.toString < ·.toString)).toList

end Axle.Tests.Docs

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Docs.undocumented
