import Tests.Source

/-! # No way around Lean's checks in the source

The trust checks (`Tests/Trust.lean`) read what Lean elaborated. This check reads the source, so it
also sees what leaves no trace in the environment: options that weaken or skip checking
(`set_option debug.skipKernelTC`, `maxHeartbeats 0`, turning a linter off), `#exit`, and
`@[nolint]`. It finds writes to the file system, since the library and the tests have no side
effects: only the build (`lakefile.lean`) and the documentation's generator write files. It also finds the escape
hatches the trust checks look for, `sorry`, `axiom`,
`native_decide`, `unsafe`, `opaque`, `@[extern]` and `@[implemented_by]`, wherever they are written,
including in tests and benchmarks.

Each word is allowed only where it belongs: Axle's axioms, and the opaque constants they are about,
in `Axle/Trusted/Axioms.lean`; the escape hatches in the runtime, which calls into C; and both in
`Tests/Trust.lean`, which checks that the trust checks catch them. Only code is read:
strings, comments and docstrings, where the words are described, are skipped. `lake build Tests`
runs this check, and so does the pre-commit hook. -/

namespace Axle.Tests.Hygiene

open Source

/-- A word that may appear in code only under the paths `allowed`, and why. A word without a dot
also matches as a component of a qualified name; a word with one, such as `IO.FS.rename`, only as
itself. -/
structure Rule where
  /-- The word. -/
  word : String
  /-- The paths it may appear under. -/
  allowed : List String
  /-- What it does. -/
  why : String

/-- Where the escape hatches may be written. -/
def hatches : List String := ["Axle/Trusted/Runtime/", "Tests/Trust.lean"]

/-- What may write to the file system: the build, which fetches and checks XLA's plugin, and the
documentation's generator. Not the library, and not the tests. -/
def writers : List String := ["lakefile.lean", "docs/generate.lean"]

/-- The rules. -/
def rules : List Rule :=
  [ ⟨"sorry", ["Tests/Trust.lean"], "an unproven claim"⟩,
    ⟨"admit", [], "an unproven claim"⟩,
    ⟨"axiom", ["Axle/Trusted/Axioms.lean", "Tests/Trust.lean"], "an assumption Lean does not check"⟩,
    ⟨"native_decide", ["Tests/Trust.lean"], "a proof by the compiler, not the kernel"⟩,
    ⟨"ofReduceBool", [], "a proof by the compiler, not the kernel"⟩,
    ⟨"ofReduceNat", [], "a proof by the compiler, not the kernel"⟩,
    ⟨"unsafe", hatches, "code Lean does not check"⟩,
    ⟨"opaque", "Axle/Trusted/Axioms.lean" :: hatches, "a constant Lean cannot see into"⟩,
    ⟨"extern", hatches, "an implementation Lean does not check"⟩,
    ⟨"implemented_by", hatches, "an implementation Lean does not check"⟩,
    ⟨"skipKernelTC", [], "declarations the kernel does not check"⟩,
    ⟨"maxHeartbeats", [], "a raised or removed limit on elaboration"⟩,
    ⟨"linter", ["Tests/Hygiene.lean"], "a linter turned off"⟩,
    ⟨"nolint", [], "a linter turned off"⟩,
    ⟨"#exit", [], "the rest of a file skipped"⟩,
    ⟨"writeFile", writers, "a file written: tests have no side effects"⟩,
    ⟨"createDirAll", writers, "a directory created: tests have no side effects"⟩,
    ⟨"removeFile", writers, "a file removed: tests have no side effects"⟩,
    ⟨"removeDirAll", writers, "a directory removed: tests have no side effects"⟩,
    ⟨"IO.FS.rename", writers, "a file moved: tests have no side effects"⟩,
    ⟨"IO.FS.Handle.mk", writers, "a file opened: tests have no side effects"⟩ ]

/-- Whether `c` can be part of a word. -/
def wordChar (c : Char) : Bool := c.isAlphanum || c == '_' || c == '#' || c == '.' || c == '\''

/-- The text with everything but code (strings, character literals, comments and docstrings)
replaced by spaces, keeping lines where they are. -/
partial def code (s : Src) (i : Nat := 0) (out : Array Char := #[]) : Array Char :=
  if i ≥ s.size then out
  else
    let c := at? s i
    let d := at? s (i + 1)
    let blank (j : Nat) (out : Array Char) : Array Char :=
      (s.extract i j).foldl (fun o ch => o.push (if ch == '\n' then '\n' else ' ')) out
    if c == '-' && d == '-' then
      let rec toEol (j : Nat) : Nat := if j ≥ s.size || at? s j == '\n' then j else toEol (j + 1)
      let j := toEol i
      code s j (blank j out)
    else if c == '/' && d == '-' then
      let j := skipBlock s i
      code s j (blank j out)
    else if c == '"' then
      let rec toQuote (j : Nat) : Nat :=
        if j ≥ s.size then j
        else if at? s j == '\\' then toQuote (j + 2)
        else if at? s j == '"' then j + 1
        else toQuote (j + 1)
      let j := toQuote (i + 1)
      code s j (blank j out)
    else if c == '\'' && (at? s (i + 1) == '\\' || at? s (i + 2) == '\'') then
      let rec toTick (j : Nat) : Nat :=
        if j ≥ s.size then j
        else if at? s j == '\\' then toTick (j + 2)
        else if at? s j == '\'' then j + 1
        else toTick (j + 1)
      let j := toTick (i + 1)
      code s j (blank j out)
    else code s (i + 1) (out.push c)

/-- The words of a line of code. -/
def words (line : String) : List String :=
  let (ws, w) := line.foldl (fun (ws, w) c => if wordChar c then (ws, w.push c) else (ws.push w, ""))
    (#[], "")
  (ws.push w).toList.filter (· ≠ "")

/-- Every use of a word where its rule does not allow it, as `file:line: word (why)`. -/
def violations (root : System.FilePath := ".") : IO (List String) := do
  let mut out := []
  for f in (← sourceFiles root).qsort (·.toString < ·.toString) do
    unless f.extension == some "lean" do continue
    let rel := (f.toString.drop (root.toString.length + 1)).toString
    let text := String.ofList (code (← IO.FS.readFile f).toList.toArray).toList
    for (line, n) in (text.splitOn "\n").zipIdx do
      for w in words line do
        for r in rules do
          let hit := w == r.word || (!r.word.contains '.' && (w.splitOn ".").contains r.word)
          if hit && !r.allowed.any (rel.startsWith ·) then
            out := out ++ [s!"{rel}:{n + 1}: {r.word} ({r.why})"]
  return out

end Axle.Tests.Hygiene

/-- `lean --run Tests/Hygiene.lean [dir]`: the words out of place under `dir`, failing if any. -/
def main (args : List String) : IO UInt32 := do
  let found ← Axle.Tests.Hygiene.violations (args.headD ".")
  if found.isEmpty then return 0
  IO.eprintln "Not allowed here:"
  for f in found do IO.eprintln s!"  {f}"
  return 1
