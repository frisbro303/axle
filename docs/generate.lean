import Axle
import Tests.Reference

/-! # Generating the reference and the assumption

`lake env lean docs/generate.lean` writes, in Markdown, `docs/src/reference.md`, the reference of
everything users work with, each declaration's signature and docstring in sections,
`docs/src/assumption.md`, the definitions of StableHLO's primitives, which the page on trust shows
as what Axle assumes, and `AGENTS.md`, the guide for
coding agents with the whole documentation. What the reference lists is in `Tests/Reference.lean`,
which the build checks is complete, so `lake build Tests.Reference` comes first. `docs/build.sh`
runs it before building the site with mdBook, and the Checks workflow runs it to check that
`AGENTS.md` is up to date. -/

open Lean Meta

namespace Axle.Docs

/-- One entry, in Markdown: its signature, with `Axle` and `Axle.HLO` open so that it fits, and
`axiom` or `opaque` in front of what is assumed rather than defined, then its docstring. -/
def entry (e : Entry) : MetaM String := do
  let doc := ((← findDocString? (← getEnv) e.name).getD "").trimAscii.toString
  match e.form with
  | some f => return s!"### `{f}`\n\n{doc}\n"
  | none =>
    let sig ← withTheReader Core.Context (fun ctx => { ctx with
        openDecls := [.simple `Axle [], .simple `Axle.HLO []] }) do
      return (← PrettyPrinter.ppSignature e.name).fmt.pretty 80
    let keyword := match (← getEnv).find? e.name with
      | some (.axiomInfo _) => "axiom "
      | some (.opaqueInfo _) => "opaque "
      | _ => ""
    return s!"### `{e.name}`\n\n```lean\n{keyword}{sig}\n```\n\n{doc}\n"

/-- The reference, a page of the documentation. -/
def render : MetaM String := do
  let mut out := "# Reference\n\nEverything you use, generated from Axle's docstrings. What `@[axle] def f` declares is in\n[writing functions](functions.md).\n"
  for (title, intro, entries) in sections do
    out := out ++ s!"\n## {title}\n\n{intro}\n"
    for e in entries do
      out := out ++ "\n" ++ (← entry e)
  return out

/-- What Axle assumes, as part of the page on trust: each primitive as written in
`Axle/Trusted/Primitives.lean`, its docstring naming the StableHLO operation it lowers to, then the
definitions it is built from. -/
def renderAssumption : MetaM String := do
  let lines := (← IO.FS.readFile "Axle/Trusted/Primitives.lean").splitOn "\n"
  let helpers := [``Axle.View, ``Axle.HLO.map, ``Axle.HLO.zip, ``Axle.HLO.lift1, ``Axle.HLO.lift2,
    ``Axle.HLO.sumN, ``Axle.HLO.fill]
  let mut out := ""
  for n in primitives ++ helpers do
    if n == ``Axle.View then out := out ++ "\nThey are built from these definitions.\n"
    let some r ← findDeclarationRanges? n | throwError "{n} has no source"
    let src := (lines.drop (r.range.pos.line - 1)).take (r.range.endPos.line - r.range.pos.line + 1)
    let src := src.dropWhile fun l => !(l.startsWith "def" || l.startsWith "noncomputable" ||
      l.startsWith "@[" || l.startsWith "abbrev")
    let doc := ((← findDocString? (← getEnv) n).getD "").trimAscii.toString
    out := out ++ s!"\n{doc}\n\n```lean\n{"\n".intercalate src}\n```\n"
  return out

/-- Where the site is published. -/
def siteUrl : String := "https://frisbro303.github.io/axle/"

/-- The pages of the documentation, in the order of its table of contents (`docs/src/SUMMARY.md`). -/
def pages (summary : String) : List String :=
  (summary.splitOn "\n").filterMap fun l =>
    match (l.splitOn "](").drop 1 with
    | rest :: _ => some ((rest.splitOn ")").headD "")
    | [] => none

/-- A page as part of `AGENTS.md`: its headings one level down, the assumption in place of its
include, no images, and links to other pages as links to the site. -/
def forAgents (page assumption : String) (names : List String) : String := Id.run do
  let page := page.replace "{{#include assumption.md}}" assumption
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
def agents (assumption reference : String) : IO String := do
  let names := pages (← IO.FS.readFile "docs/src/SUMMARY.md")
  let mut out := (← IO.FS.readFile "docs/agents.md").trimAscii.toString ++
    "\n\n# The documentation\n\nThe documentation, as published at " ++ siteUrl ++ ".\n"
  for n in names do
    let text ← if n == "reference.md" then pure reference else IO.FS.readFile s!"docs/src/{n}"
    out := out ++ "\n" ++ (forAgents text.trimAscii.toString assumption names) ++ "\n"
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
  let assumption ← Axle.Docs.renderAssumption
  Axle.Docs.write "docs/src/reference.md" reference
  Axle.Docs.write "docs/src/assumption.md" assumption
  Axle.Docs.write "AGENTS.md" (← Axle.Docs.agents assumption reference)
