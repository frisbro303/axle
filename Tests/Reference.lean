import Axle
import Lean.Meta.Instances

/-! # The reference

Writes `docs/reference.typ`, the reference of everything users work with: each declaration's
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
      [⟨``Axle.arrayType, "ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]"⟩, ⟨``Axle.matrixEntry, "A[i, j]"⟩, ⟨``Axle.tensorEntry, "T[i, j, k, …]"⟩,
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

/-- Text outside code, escaped for Typst, with Markdown's `**bold**` as Typst's `*bold*`. -/
def typstText (t : String) : String :=
  let t := t.replace "\\" "\\\\"
  let t := ["#", "$", "@", "<", "_", "~"].foldl (fun t c => t.replace c ("\\" ++ c)) t
  t.replace "**" "*"

/-- A docstring, written in Markdown, as Typst: code is kept as it is, and the text between is
escaped. -/
def typstDoc (doc : String) : String :=
  let blocks := doc.splitOn "```"
  String.intercalate "```" <| blocks.mapIdx fun i b =>
    if i % 2 == 1 then b
    else String.intercalate "`" <| (b.splitOn "`").mapIdx fun j t => if j % 2 == 1 then t else typstText t

/-- One entry as Typst. -/
def entry (e : Entry) : MetaM String := do
  let doc := (typstDoc ((← findDocString? (← getEnv) e.name).getD "")).trimAscii.toString
  match e.form with
  | some f => return s!"== `{f}`\n\n{doc}\n"
  | none =>
    let sig := (← PrettyPrinter.ppSignature e.name).fmt.pretty 100
    return s!"== `{e.name}`\n\n```lean\n{sig}\n```\n\n{doc}\n"

/-- The reference as a page of the documentation. -/
def render : MetaM String := do
  let mut out := "#import \"@local/tdg:0.1.0\": *\n#show: docs.doc.with(\"reference\", title: \"Reference\", order: 11,\n  description: \"Everything you use to write and run numerical functions, from Axle's docstrings.\")\n\nEverything you use to write and run numerical functions, generated from Axle's docstrings.\n`@[jit] def f` also declares `f.run`, `f.stablehlo`, `f.run_computes` and `f.program`; see\n#link(\"/functions/\")[writing functions].\n"
  for (title, intro, entries) in sections do
    out := out ++ s!"\n= {title}\n\n{typstDoc intro}\n"
    for e in entries do
      out := out ++ "\n" ++ (← entry e)
  return out

/-- The documented user-facing declarations the reference does not list. -/
def missing : CoreM (List Name) := do
  let listed := sections.flatMap fun (_, _, es) => es.map (·.name)
  return (← userFacing).toList.filter (!listed.contains ·)

end Axle.Tests.Reference

#eval show MetaM Unit from do
  IO.FS.writeFile "docs/reference.typ" (← Axle.Tests.Reference.render)

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Reference.missing
