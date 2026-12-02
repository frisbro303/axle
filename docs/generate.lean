import Axle
import Tests.Reference

/-! # Generating the reference and the list of axioms

`lake env lean docs/generate.lean` writes, in Markdown, `docs/src/reference.md`, the reference of
everything users work with, each declaration's signature and docstring in sections,
`docs/src/axioms.md`, Axle's axioms as the page on trust lists them, and `AGENTS.md`, the guide for
coding agents with the whole documentation. What the reference lists is in `Tests/Reference.lean`,
which the build checks is complete, so `lake build Tests.Reference` comes first. `docs/build.sh`
runs it before building the site with mdBook, and the Checks workflow runs it to check that
`AGENTS.md` is up to date. -/

open Lean Meta

namespace Axle.Docs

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
  let reference ← Axle.Docs.render
  let axioms ← Axle.Docs.renderAxioms
  Axle.Docs.write "docs/src/reference.md" reference
  Axle.Docs.write "docs/src/axioms.md" axioms
  Axle.Docs.write "AGENTS.md" (← Axle.Docs.agents axioms reference)
