import Tests.Source

/-! # Finding plain comments

The repository has no plain comments: none in Lean files (`--` and `/- -/`) and none in C files
(`//` and `/* */`). Docstrings (`/-- -/`) and module docs (`/-! -/`) are documentation and are
allowed. `Tests/NoComments.lean` runs this check as part of
`lake build Tests`, and the pre-commit hook in `.githooks/` runs it on the staged files with
`lean --run Tests/Comments.lean <dir>`.

The scan reads Lean's lexical structure: text inside strings, character literals and docstrings is
skipped, and so is the expression inside `{ }` of an interpolated string (`s!"…"`). In a Verso
manual page only the Lean header before `#doc` is scanned, since the rest is prose. In C, text
inside string and character literals is skipped. -/

namespace Axle.Tests.Comments

open Source

mutual

/-- Scan code from `i`, recording the positions of plain comments. With `inBraces`, stop after the
`}` that closes an interpolation. Returns the position where scanning stopped. -/
partial def scanCode (s : Src) (i : Nat) (inBraces : Bool) (depth : Nat) (found : Array Nat) :
    Nat × Array Nat :=
  if i ≥ s.size then (i, found)
  else
    let c := at? s i
    let d := at? s (i + 1)
    if c == '-' && d == '-' then
      let rec toEol (j : Nat) : Nat :=
        if j ≥ s.size || at? s j == '\n' then j else toEol (j + 1)
      scanCode s (toEol i) inBraces depth (found.push i)
    else if c == '/' && d == '-' then
      let e := at? s (i + 2)
      let found := if e == '-' || e == '!' then found else found.push i
      scanCode s (skipBlock s i) inBraces depth found
    else if c == '"' then
      let (j, found) := scanString s (i + 1) (i > 0 && at? s (i - 1) == '!') found
      scanCode s j inBraces depth found
    else if c == '\'' && (at? s (i + 1) == '\\' || at? s (i + 2) == '\'') then
      let rec toQuote (j : Nat) : Nat :=
        if j ≥ s.size then j
        else if at? s j == '\\' then toQuote (j + 2)
        else if at? s j == '\'' then j + 1
        else toQuote (j + 1)
      scanCode s (toQuote (i + 1)) inBraces depth found
    else if c == '{' then scanCode s (i + 1) inBraces (depth + 1) found
    else if c == '}' then
      if inBraces && depth == 0 then (i + 1, found)
      else scanCode s (i + 1) inBraces (depth - 1) found
    else scanCode s (i + 1) inBraces depth found

/-- Scan a string literal from just after its opening quote. In an interpolated string, the code in
`{ }` is scanned too. Returns the position after the closing quote. -/
partial def scanString (s : Src) (i : Nat) (interpolated : Bool) (found : Array Nat) :
    Nat × Array Nat :=
  if i ≥ s.size then (i, found)
  else
    let c := at? s i
    if c == '\\' then scanString s (i + 2) interpolated found
    else if c == '"' then (i + 1, found)
    else if interpolated && c == '{' then
      let (j, found) := scanCode s (i + 1) true 0 found
      scanString s j interpolated found
    else scanString s (i + 1) interpolated found

end

/-- The Lean part of a file: everything before a Verso `#doc`, which starts prose. -/
def leanPart (text : String) : String :=
  match text.splitOn "\n#doc " with
  | first :: _ :: _ => first
  | _ => text

/-- The line numbers of the plain comments in a file's text. -/
def commentLines (text : String) : List Nat :=
  let s := (leanPart text).toList.toArray
  let (_, found) := scanCode s 0 false 0 #[]
  found.toList.map fun p => (s.extract 0 p).foldl (fun n c => if c == '\n' then n + 1 else n) 1

/-- Scan C code from `i`: the positions where comments (`//`, `/* */`) start, skipping string and
character literals. -/
partial def scanC (s : Src) (i : Nat) (found : Array Nat) : Array Nat :=
  if i ≥ s.size then found
  else
    let c := at? s i
    if c == '"' || c == '\'' then scanC s (skipLiteral s (i + 1) c) found
    else if c == '/' && (at? s (i + 1) == '/' || at? s (i + 1) == '*') then
      scanC s (i + 2) (found.push i)
    else scanC s (i + 1) found
where
  /-- The position just after the literal closed by `q`, from just after its opening. -/
  skipLiteral (s : Src) (i : Nat) (q : Char) : Nat :=
    if i ≥ s.size then i
    else if at? s i == '\\' then skipLiteral s (i + 2) q
    else if at? s i == q then i + 1
    else skipLiteral s (i + 1) q

/-- The line numbers of the comments in a C file's text. -/
def cCommentLines (text : String) : List Nat :=
  let s := text.toList.toArray
  (scanC s 0 #[]).toList.map fun p =>
    (s.extract 0 p).foldl (fun n c => if c == '\n' then n + 1 else n) 1

/-- Every plain comment under `root`, as `file:line`. -/
def findComments (root : System.FilePath) : IO (List String) := do
  let mut out := []
  for f in (← sourceFiles root).qsort (·.toString < ·.toString) do
    let text ← IO.FS.readFile f
    let lines := if f.extension == some "c" then cCommentLines text else commentLines text
    for l in lines do
      out := out ++ [s!"{f}:{l}"]
  return out

end Axle.Tests.Comments

/-- `lean --run Tests/Comments.lean [dir]`: list the plain comments under `dir` (default `.`), and
fail if there are any. -/
def main (args : List String) : IO UInt32 := do
  let found ← Axle.Tests.Comments.findComments (args.headD ".")
  if found.isEmpty then return 0
  IO.eprintln "Plain comments are not allowed. Use a docstring, or remove them:"
  for f in found do IO.eprintln s!"  {f}"
  return 1
