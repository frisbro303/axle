import Axle
import Lean.Meta.Instances

/-! # Generating the reference and the list of axioms

`lake env lean docs/generate.lean` writes, in Markdown, `docs/src/reference.md`, the reference of
everything users work with, each declaration's signature and docstring in sections,
`docs/src/axioms.md`, Axle's axioms as the page on trust lists them, and `AGENTS.md`, the guide for
coding agents with the whole documentation. It fails if a documented declaration of a module users
work with is missing from the reference. `docs/build.sh` runs it before building the site with
mdBook, and the Checks workflow runs it to check the reference is complete and `AGENTS.md` up to
date. -/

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
       ⟨``Axle.mul_vec_eq, none⟩, ⟨``Axle.nabla, none⟩,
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
       ⟨``Axle.Program.stablehlo, none⟩, ⟨``Axle.Program.xla, none⟩, ⟨``Axle.Program.xla_eq, none⟩]),
    ("Inside programs",
      "Expressions, their operations, and the proofs that compiling and differentiating them are correct.",
      [⟨``Axle.Expr, none⟩, ⟨``Axle.FOp, none⟩, ⟨``Axle.FOp.meaning, none⟩, ⟨``Axle.FOp.emit, none⟩,
       ⟨``Axle.FOp.emit_spec, none⟩, ⟨``Axle.Expr.compile_spec, none⟩, ⟨``Axle.back, none⟩,
       ⟨``Axle.back_gradient, none⟩, ⟨``Axle.tan, none⟩, ⟨``Axle.tan_spec, none⟩,
       ⟨``Axle.DiffAt2, none⟩, ⟨``Axle.diffAt_back, none⟩, ⟨``Axle.diffAt_tan, none⟩,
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

/-- Declarations of those modules that only Axle itself uses. -/
def notForUsers : List Name :=
  [``Axle.Buffer, ``Axle.Tensors, ``Axle.Reify.kindAxiom, ``Axle.Reify.listKinds,
   ``Axle.Reify.kindsOKProof, ``Axle.Reify.jitDecl, ``Axle.Reify.hasJit,
   ``Axle.Reify.elabJitDifferentiable, ``Axle.Reify.kernelWhnf, ``Axle.Reify.kindsMask]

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
    if n == ``Axle.Reify.elabJitDecl || notForUsers.contains n then continue
    if (← findDocString? env n).isNone then continue
    out := out.push n
  return out.qsort (·.toString < ·.toString)

/-- One entry, in Markdown: its signature, with `Axle` and `Axle.StableHLO` open so that it fits,
and `axiom` or `opaque` in front of what is assumed rather than defined, then its docstring. -/
def entry (e : Entry) : MetaM String := do
  let doc := ((← findDocString? (← getEnv) e.name).getD "").trimAscii.toString
  match e.form with
  | some f => return s!"### `{f}`\n\n{doc}\n"
  | none =>
    let sig ← withTheReader Core.Context (fun ctx => { ctx with
        openDecls := [.simple `Axle [], .simple `Axle.StableHLO []] }) do
      return (← PrettyPrinter.ppSignature e.name).fmt.pretty 80
    let keyword := match (← getEnv).find? e.name with
      | some (.axiomInfo _) => "axiom "
      | some (.opaqueInfo _) => "opaque "
      | _ => ""
    return s!"### `{e.name}`\n\n```lean\n{keyword}{sig}\n```\n\n{doc}\n"

/-- The reference, a page of the documentation. -/
def render : MetaM String := do
  let mut out := "# Reference\n\nEverything you use, generated from Axle's docstrings. What `@[jit] def f` declares is in\n[writing functions](functions.md).\n"
  for (title, intro, entries) in sections do
    out := out ++ s!"\n## {title}\n\n{intro}\n"
    for e in entries do
      out := out ++ "\n" ++ (← entry e)
  return out

/-- Axle's axioms, in three parts, as they are listed on the page on trust. -/
def axiomParts : List (String × List Name) :=
  [ ("Each operation", [``Axle.StableHLO.spec_constant, ``Axle.StableHLO.spec_iota,
      ``Axle.StableHLO.spec_negate, ``Axle.StableHLO.spec_abs, ``Axle.StableHLO.spec_sqrt,
      ``Axle.StableHLO.spec_exponential, ``Axle.StableHLO.spec_sign, ``Axle.StableHLO.spec_add,
      ``Axle.StableHLO.spec_subtract, ``Axle.StableHLO.spec_multiply, ``Axle.StableHLO.spec_divide,
      ``Axle.StableHLO.spec_compare_eq, ``Axle.StableHLO.spec_select,
      ``Axle.StableHLO.spec_broadcast, ``Axle.StableHLO.spec_dotGeneral,
      ``Axle.StableHLO.spec_transpose,
      ``Axle.StableHLO.spec_dynamicSlice, ``Axle.StableHLO.spec_reshape]),
    ("Programs", [``Axle.StableHLO.spec_module]),
    ("XLA", [``Axle.StableHLO.xla_implements_spec]) ]

/-- Axle's axioms, as part of the page on trust. -/
def renderAxioms : MetaM String := do
  let mut out := ""
  for (title, names) in axiomParts do
    out := out ++ s!"### {title}\n"
    for n in names do
      let doc := ((← findDocString? (← getEnv) n).getD "").trimAscii.toString
      let sig ← withTheReader Core.Context (fun ctx => { ctx with
          openDecls := [.simple `Axle [], .simple `Axle.StableHLO []] }) do
        return (← PrettyPrinter.ppSignature n).fmt.pretty 80
      out := out ++ s!"\n{doc}\n\n```lean\naxiom {sig}\n```\n"
    out := out ++ "\n"
  return out

/-- Where the site is published. -/
def siteUrl : String := "https://frisbro303.github.io/axle/"

/-- The pages of the documentation, in the order of its table of contents (`docs/src/SUMMARY.md`). -/
def pages (summary : String) : List String :=
  (summary.splitOn "\n").filterMap fun l =>
    match (l.splitOn "](").drop 1 with
    | rest :: _ => some ((rest.splitOn ")").headD "")
    | [] => none

/-- A page as part of `AGENTS.md`: its headings one level down, the axioms in place of their
include, no images, and links to other pages as links to the site. -/
def forAgents (page axioms : String) (names : List String) : String := Id.run do
  let page := page.replace "{{#include axioms.md}}" axioms
  let page := names.foldl (fun t n =>
    t.replace s!"]({n}" s!"]({siteUrl}{(n.dropEnd 3).toString}.html") page
  let mut out := #[]
  let mut code := false
  for l in page.splitOn "\n" do
    if l.startsWith "```" then code := !code
    if !code && (l.startsWith "<img" || l.startsWith "<p class=\"caption\">") then continue
    out := out.push (if !code && l.startsWith "#" then "#" ++ l else l)
  return "\n".intercalate out.toList

/-- `AGENTS.md`, the guide for coding agents, `docs/agents.md`, then every page of the
documentation and the reference, in Markdown. -/
def agents (axioms reference : String) : IO String := do
  let names := pages (← IO.FS.readFile "docs/src/SUMMARY.md")
  let mut out := (← IO.FS.readFile "docs/agents.md").trimAscii.toString ++
    "\n\n# The documentation\n\nThe documentation, as published at " ++ siteUrl ++ ".\n"
  for n in names do
    let text ← if n == "reference.md" then pure reference else IO.FS.readFile s!"docs/src/{n}"
    out := out ++ "\n" ++ (forAgents text.trimAscii.toString axioms names) ++ "\n"
  return out

/-- The documented user-facing declarations the reference does not list. -/
def missing : CoreM (List Name) := do
  let listed := sections.flatMap fun (_, _, es) => es.map (·.name)
  return (← userFacing).toList.filter (!listed.contains ·)

/-- Whether the generator may write `path`: only the documentation, `docs/`, and `AGENTS.md`,
`CONTRIBUTING.md` and `README.md`. -/
def mayWrite (path : String) : Bool :=
  path.startsWith "docs/" || ["AGENTS.md", "CONTRIBUTING.md", "README.md"].contains path

/-- Write `text` to `path`, which must be one the generator may write. -/
def write (path text : String) : IO Unit := do
  unless mayWrite path do
    throw (IO.userError s!"the documentation's generator may not write {path}")
  IO.FS.writeFile path text

end Axle.Docs

#eval show MetaM Unit from do
  let missing ← Axle.Docs.missing
  unless missing.isEmpty do
    throwError m!"documented declarations missing from the reference: {missing}"
  let reference ← Axle.Docs.render
  let axioms ← Axle.Docs.renderAxioms
  Axle.Docs.write "docs/src/reference.md" reference
  Axle.Docs.write "docs/src/axioms.md" axioms
  Axle.Docs.write "AGENTS.md" (← Axle.Docs.agents axioms reference)
