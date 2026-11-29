import Axle
import Lean.Meta.Instances

/-! # The reference

Writes `docs/reference.md`, the reference of everything users work with: each declaration's
signature and docstring, in sections. It is regenerated whenever the tests are built, and CI fails
if the committed file differs, so the reference always matches the code. The build also fails if
a documented declaration of a module users work with is missing from it. -/

open Lean Meta

namespace Axle.Tests.Reference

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
      [⟨``Axle.Reify.jitAttr, "@[jit] def f (x : ℝ^[n]) … : … := …"⟩]),
    ("Notation",
      "Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.",
      [⟨``Axle.arrayType, "ℝ^[n]    ℝ^[m, n]"⟩, ⟨``Axle.matrixEntry, "A[i, j]"⟩,
       ⟨``Axle.build, "⊞ i => e    ⊞ i j => e"⟩, ⟨``Axle.normSqStx, "‖x‖₂²"⟩, ⟨``Axle.normSq, none⟩, ⟨``Axle.normSq_eq, none⟩,
       ⟨``Axle.mul_vec_eq, none⟩, ⟨``Axle.nabla, none⟩]),
    ("Tensors",
      "Arrays of floats in memory, which `f.run` takes and returns.",
      [⟨``Axle.Tensor, none⟩, ⟨``Axle.Tensor.ofList, none⟩, ⟨``Axle.Tensor.fill, none⟩,
       ⟨``Axle.Tensor.ofFn, none⟩, ⟨``Axle.Tensor.get, none⟩, ⟨``Axle.Tensor.getFlat, none⟩,
       ⟨``Axle.Tensor.toList, none⟩, ⟨``Axle.Tensor.rows, none⟩,
       ⟨``Axle.StableHLO.FloatType, none⟩, ⟨``Axle.RunsIn, none⟩]),
    ("Programs",
      "What `@[jit]` builds: `f.program`, which `f.run_computes` says computes `f`.",
      [⟨``Axle.Program, none⟩, ⟨``Axle.Program.meaning, none⟩, ⟨``Axle.Program.compile_meaning, none⟩,
       ⟨``Axle.Program.run, none⟩, ⟨``Axle.Program.stablehlo, none⟩]) ]

/-- Declarations of those modules that only Axle itself uses. -/
def notForUsers : List Name := [``Axle.Buffer, ``Axle.Tensors]

/-- The modules whose declarations users work with. -/
def userModules : List Name :=
  [`Axle.Reify.Notation, `Axle.Reify.Command, `Axle.Trusted.Runtime.PJRT]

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
    if n == ``Axle.Reify.elabJitDecl || notForUsers.contains n then continue
    if (← findDocString? env n).isNone then continue
    out := out.push n
  return out.qsort (·.toString < ·.toString)

/-- One entry as Markdown. -/
def entry (e : Entry) : MetaM String := do
  let doc := (← findDocString? (← getEnv) e.name).getD ""
  let sig ← match e.form with
    | some f => pure f
    | none => return s!"### `{e.name}`\n\n```lean\n{(← PrettyPrinter.ppSignature e.name).fmt.pretty 100}\n```\n\n{doc.trimAscii}\n"
  return s!"### `{sig}`\n\n{doc.trimAscii}\n"

/-- The reference as Markdown. -/
def render : MetaM String := do
  let mut out := "# Reference\n\nEverything you use to write and run numerical functions, generated from Axle's\ndocstrings. `@[jit] def f` also declares `f.run`, `f.stablehlo`, `f.run_computes` and\n`f.program`; see [writing functions](functions.md).\n"
  for (title, intro, entries) in sections do
    out := out ++ s!"\n## {title}\n\n{intro}\n"
    for e in entries do
      out := out ++ "\n" ++ (← entry e)
  return out

/-- The documented user-facing declarations the reference does not list. -/
def missing : CoreM (List Name) := do
  let listed := sections.flatMap fun (_, _, es) => es.map (·.name)
  return (← userFacing).toList.filter (!listed.contains ·)

end Axle.Tests.Reference

#eval show MetaM Unit from do
  IO.FS.writeFile "docs/reference.md" (← Axle.Tests.Reference.render)

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Reference.missing
