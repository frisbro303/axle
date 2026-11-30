/-! # Reading the repository's sources

What the source checks (`Tests/Comments.lean`, `Tests/Hygiene.lean`) share: the repository's `.lean`
and `.c` files, and reading text by position. -/

namespace Axle.Tests.Source

/-- The text, as an array for indexing. -/
abbrev Src := Array Char

/-- The character at `i`, or a space past the end. -/
def at? (s : Src) (i : Nat) : Char := s.getD i ' '

/-- The position just after the doc or block comment that starts at `i`, allowing nested
block comments, as Lean does. -/
partial def skipBlock (s : Src) (i : Nat) (depth : Nat := 0) : Nat :=
  if i ≥ s.size then i
  else if at? s i == '/' && at? s (i + 1) == '-' then skipBlock s (i + 2) (depth + 1)
  else if at? s i == '-' && at? s (i + 1) == '/' then
    if depth ≤ 1 then i + 2 else skipBlock s (i + 2) (depth - 1)
  else skipBlock s (i + 1) depth

/-- Directories that hold dependencies or generated files. -/
def skipped : List String := [".lake", ".git", "_out"]

/-- The `.lean` and `.c` files under `dir`, recursively. -/
partial def sourceFiles (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut out := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then
      unless skipped.contains e.fileName do out := out ++ (← sourceFiles e.path)
    else if e.path.extension == some "lean" || e.path.extension == some "c" then
      out := out.push e.path
  return out

end Axle.Tests.Source
