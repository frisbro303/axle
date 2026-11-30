import Axle
import Lean.Meta.Instances

/-! # Generating the reference and the list of axioms

`lake env lean docs/generate.lean` writes `docs/reference.typ`, the reference of everything users
work with, each declaration's signature and docstring in sections, and `docs/axioms.typ`, Axle's
axioms as the page on trust lists them. It fails if a documented declaration of a module users work
with is missing from the reference. The Documentation workflow runs it before building the site,
and the Checks workflow runs it to check the reference is complete. -/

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
      [⟨``Axle.Reify.jitAttr, "@[jit] def f (x : ℝ^[n]) … : … := …"⟩]),
    ("Notation",
      "Notation for Mathlib's own types and operations. `⟪x, y⟫` is `dotProduct x y`, with `open Axle`.",
      [⟨``Axle.arrayType, "ℝ^[n]    ℝ^[m, n]    ℝ^[a, b, c, …]"⟩, ⟨``Axle.matrixEntry, "A[i, j]"⟩, ⟨``Axle.tensorEntry, "T[i, j, k, …]"⟩,
       ⟨``Axle.build, "⊞ i => e    ⊞ i j => e"⟩, ⟨``Axle.normSqStx, "‖x‖₂²"⟩, ⟨``Axle.normSq, none⟩, ⟨``Axle.normSq_eq, none⟩,
       ⟨``Axle.mul_vec_eq, none⟩, ⟨``Axle.nabla, none⟩,
       ⟨``Axle.nabla_vector, none⟩, ⟨``Axle.gradView, none⟩, ⟨``Axle.HasShape, none⟩]),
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
       ⟨``Axle.back_gradient, none⟩, ⟨``Axle.Gradable, none⟩, ⟨``Axle.StableHLO.Op.meaning, none⟩]),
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
   ``Axle.Reify.kindsOKProof]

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

/-- Plain text escaped for Typst, with Markdown's `**bold**` as Typst's `*bold*`. -/
def typstPlain (t : String) : String :=
  let t := t.replace "\\" "\\\\"
  let t := ["#", "$", "@", "<", "_", "~"].foldl (fun t c => t.replace c ("\\" ++ c)) t
  t.replace "**" "*"

/-- Text outside code as Typst, with Markdown's links `[text](url)` as Typst's links: `done` is
what is converted, `cs` what is left. -/
partial def typstLinks (done : String) (cs : List Char) : String :=
  match cs with
  | [] => done
  | '[' :: rest =>
    let text := rest.takeWhile (· ≠ ']')
    match rest.drop text.length with
    | ']' :: '(' :: more =>
      let url := more.takeWhile (· ≠ ')')
      match more.drop url.length with
      | ')' :: after =>
        typstLinks (done ++ s!"#link(\"{String.ofList url}\")[{typstPlain (String.ofList text)}]") after
      | _ => typstLinks (done ++ "\\[") rest
    | _ => typstLinks (done ++ "\\[") rest
  | c :: rest =>
    let plain := (c :: rest).takeWhile (· ≠ '[')
    let plain := if plain.isEmpty then [c] else plain
    typstLinks (done ++ typstPlain (String.ofList plain)) ((c :: rest).drop plain.length)

/-- Text outside code, as Typst. -/
def typstText (t : String) : String := typstLinks "" t.toList

/-- A docstring, written in Markdown, as Typst: code is kept as it is, the text between is
escaped, and Markdown's list items `* ` are Typst's `- `. -/
def typstDoc (doc : String) : String :=
  let blocks := doc.splitOn "```"
  String.intercalate "```" <| blocks.mapIdx fun i b =>
    if i % 2 == 1 then b
    else
      let b := "\n".intercalate ((b.splitOn "\n").map fun l =>
        if l.startsWith "* " then "- " ++ (l.drop 2).toString else l)
      String.intercalate "`" <| (b.splitOn "`").mapIdx fun j t => if j % 2 == 1 then t else typstText t

/-- One entry as Typst. -/
def entry (e : Entry) : MetaM String := do
  let doc := (typstDoc ((← findDocString? (← getEnv) e.name).getD "")).trimAscii.toString
  match e.form with
  | some f => return s!"== `{f}` <code:{e.name}>\n\n{doc}\n"
  | none =>
    let sig := (← PrettyPrinter.ppSignature e.name).fmt.pretty 100
    return s!"== `{e.name}` <code:{e.name}>\n\n```lean\n{sig}\n```\n\n{doc}\n"

/-- The reference as a page of the documentation. -/
def render : MetaM String := do
  let mut out := "#import \"@local/tdg:0.1.0\": *\n#show: docs.doc.with(\"reference\", title: \"Reference\", order: 9,\n  description: \"Everything you use to write and run numerical functions, from Axle's docstrings.\")\n\nEverything you use, generated from Axle's docstrings. What `@[jit] def f` declares is in\n#link(\"/functions/\")[writing functions].\n"
  for (title, intro, entries) in sections do
    out := out ++ s!"\n= {title}\n\n{typstDoc intro}\n"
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
    out := out ++ s!"== {title}\n"
    for n in names do
      let doc := (typstDoc ((← findDocString? (← getEnv) n).getD "")).trimAscii.toString
      let sig ← withTheReader Core.Context (fun ctx => { ctx with
          openDecls := [.simple `Axle [], .simple `Axle.StableHLO []] }) do
        return (← PrettyPrinter.ppSignature n).fmt.pretty 80
      out := out ++ s!"\n{doc}\n\n```lean\naxiom {sig}\n```\n"
    out := out ++ "\n"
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
  Axle.Docs.write "docs/reference.typ" (← Axle.Docs.render)
  Axle.Docs.write "docs/axioms.typ" (← Axle.Docs.renderAxioms)
