import Axle

/-! # The trust checks

Checks that fail the build if Axle's trust story changes (`lake build Tests.Trust`, no PJRT
plugin needed). During the redesign (`DESIGN.md`) there is one:

* **Only `Axle/Trusted/` may escape Lean's logic.** No other source file may contain `axiom`,
  `sorry`, `opaque`, `unsafe`, `@[extern]`, `implemented_by` or `native_decide`.

Once the reader exists, a second check returns: the theorems it generates for a set of test
functions depend only on Lean's standard axioms. -/

open Axle


namespace Axle.Tests

/-- Words that let a Lean file step outside what Lean checks. -/
def escapeHatches : List String :=
  ["axiom ", "sorry", "opaque ", "unsafe ", "@[extern", "implemented_by", "native_decide"]

/-- The `.lean` files under `dir`, recursively. -/
partial def leanFiles (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut out := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then out := out ++ (← leanFiles e.path)
    else if e.path.extension == some "lean" then out := out.push e.path
  return out

/-- Every file outside `Axle/Trusted/` is free of escape hatches. -/
def checkTrustBoundary : IO String := do
  let mut bad := #[]
  for f in ← leanFiles "Axle" do
    if (f.toString.splitOn "Axle/Trusted/").length > 1 then continue
    let src ← IO.FS.readFile f
    for w in escapeHatches do
      if (src.splitOn w).length > 1 then bad := bad.push s!"{f}: {w}"
  unless bad.isEmpty do
    throw (IO.userError s!"escape hatches outside Axle/Trusted/: {bad.toList}")
  return "only Axle/Trusted/ escapes Lean's logic"

end Axle.Tests

/-- info: "only Axle/Trusted/ escapes Lean's logic" -/
#guard_msgs in #eval Axle.Tests.checkTrustBoundary
