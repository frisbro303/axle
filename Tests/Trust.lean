import Axle
import Lean.Meta.Constructions.CtorIdx

/-! # The trust checks

Fails the build if anything outside `Axle/Trusted/Runtime/` steps outside what Lean checks
(`lake build Tests.Trust`, no PJRT plugin needed). The checks read Lean's environment, not the
source text, so they see exactly what Lean elaborated:

* **Axioms.** Every declaration of a module of `Axle` outside `Axle.Trusted.Runtime` depends only
  on Lean's standard axioms, `propext`, `Classical.choice` and `Quot.sound`. A `sorry` (`sorryAx`)
  or a `native_decide` (which adds an axiom of its own) anywhere underneath would show up here.
* **Escape hatches.** No such declaration is an `axiom`, an `opaque` constant (which `partial`
  definitions are), `unsafe`, `@[extern]` or `@[implemented_by]`. These are the ways to give Lean a
  value or an implementation it does not check, and only the runtime, `Axle/Trusted/Runtime/`, may
  use them. The model of StableHLO, its meaning and the printer are trusted to match StableHLO, but
  they are ordinary Lean definitions and are checked like the rest. The one exception is the
  `ctorIdx` function Lean itself generates for every inductive type.

That Lean's kernel accepted every declaration, and nothing was added to the environment without
it, is checked by replaying them through the kernel: `lake env leanchecker Axle`. -/

open Lean

namespace Axle.Tests

/-- The `.lean` files under `dir`, recursively. -/
partial def leanFiles (dir : System.FilePath) : IO (Array System.FilePath) := do
  let mut out := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then out := out ++ (← leanFiles e.path)
    else if e.path.extension == some "lean" then out := out.push e.path
  return out

/-- Lean's standard axioms. -/
def standardAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-- The module a declaration comes from. -/
def moduleOf? (env : Environment) (n : Name) : Option Name :=
  (env.getModuleIdxFor? n).map fun i => env.header.moduleNames[i.toNat]!

/-- Declarations of `Axle`'s modules outside `Axle.Trusted.Runtime`. -/
def checkedDecls (env : Environment) : Array Name :=
  env.constants.map₁.fold (init := #[]) fun acc n _ =>
    match moduleOf? env n with
    | some m =>
      if (`Axle).isPrefixOf m && !(`Axle.Trusted.Runtime).isPrefixOf m then acc.push n else acc
    | none => acc

/-- Whether `n` is the `ctorIdx` function Lean generates for an inductive type, or its runtime
implementation `ctorIdx._impl` (the only declarations Lean itself marks `@[implemented_by]` and
`unsafe` in Axle). -/
def isGeneratedCtorIdx (env : Environment) (n : Name) : Bool :=
  match n with
  | .str ctorIdx "_impl" => (isCtorIdxCore? env ctorIdx).isSome
  | _ => (isCtorIdxCore? env n).isSome &&
      Compiler.getImplementedBy? env n == some (.str n "_impl")

/-- The ways declaration `n` itself escapes Lean's checking, if any. -/
def escapes (env : Environment) (n : Name) : List String :=
  if isGeneratedCtorIdx env n then [] else
  let kind := match env.find? n with
    | some (.axiomInfo _) => ["is an axiom"]
    | some (.opaqueInfo _) => ["is opaque"]
    | _ => []
  let unsafeFlag := if (env.find? n).any (·.isUnsafe) then ["is unsafe"] else []
  let extern := if isExtern env n then ["is @[extern]"] else []
  let implBy := if (Compiler.getImplementedBy? env n).isSome then ["is @[implemented_by]"] else []
  kind ++ unsafeFlag ++ extern ++ implBy

/-- The violations among `names`: declarations that escape Lean's checking or depend on more than
the standard axioms. -/
def violationsOf (names : Array Name) : CoreM (Array String) := do
  let env ← getEnv
  let mut bad := #[]
  for n in names do
    for e in escapes env n do
      bad := bad.push s!"{n} {e}"
    for ax in ← collectAxioms n do
      unless standardAxioms.contains ax do
        bad := bad.push s!"{n} depends on the axiom {ax}"
  return bad

/-- The check: how many declarations were checked, or the violations. -/
def checkTrust : CoreM String := do
  let bad ← violationsOf (checkedDecls (← getEnv))
  unless bad.isEmpty do
    throwError m!"outside Axle/Trusted/Runtime/:\n{"\n".intercalate bad.toList}"
  return s!"{(checkedDecls (← getEnv)).size} declarations outside Axle/Trusted/Runtime/ use only Lean's \
    standard axioms and no escape hatch"

/-! The checker catches each way out of Lean's logic. -/

namespace Bad

theorem usesSorry : 1 = 2 := sorry

axiom anAxiom : 1 = 2

theorem usesAxiom : 1 = 2 := anAxiom

theorem usesNativeDecide : 2 + 2 = 4 := by native_decide

@[extern "axle_bad"] opaque anExtern : Nat → Nat

unsafe def anUnsafe : Nat := 0

@[implemented_by anUnsafe] def anImplementedBy : Nat := 0

def fine : Nat := 0

end Bad

/--
info: Axle.Tests.Bad.usesSorry depends on the axiom sorryAx
Axle.Tests.Bad.anAxiom is an axiom
Axle.Tests.Bad.anAxiom depends on the axiom Axle.Tests.Bad.anAxiom
Axle.Tests.Bad.usesAxiom depends on the axiom Axle.Tests.Bad.anAxiom
Axle.Tests.Bad.usesNativeDecide depends on the axiom Axle.Tests.Bad.usesNativeDecide._native.native_decide.ax_1_1
Axle.Tests.Bad.anExtern is opaque
Axle.Tests.Bad.anExtern is @[extern]
Axle.Tests.Bad.anUnsafe is unsafe
Axle.Tests.Bad.anImplementedBy is @[implemented_by]
-/
#guard_msgs in #eval do
  let names := #[``Bad.usesSorry, ``Bad.anAxiom, ``Bad.usesAxiom, ``Bad.usesNativeDecide,
    ``Bad.anExtern, ``Bad.anUnsafe, ``Bad.anImplementedBy, ``Bad.fine]
  IO.println ("\n".intercalate (← violationsOf names).toList)

end Axle.Tests

/-! The check, on Axle. -/

#eval Axle.Tests.checkTrust

/-! ## The trusted base states what it assumes, and stays small

Every Lean file of `Axle/Trusted/` says, in its module doc, what is trusted about it (the C bridge,
which may have no comments, is described by `Axle/Trusted/Runtime/PJRT.lean`). And the trusted base
has a budget, in lines: it may shrink freely, but growing it means raising `trustedBudget`, in a
commit that says why. -/

namespace Axle.Tests

/-- The most lines `Axle/Trusted/` may have. -/
def trustedBudget : Nat := 1070

/-- The `.lean` and `.c` files of the trusted base. -/
partial def trustedFiles (dir : System.FilePath := "Axle/Trusted") : IO (Array System.FilePath) := do
  let mut out := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then out := out ++ (← trustedFiles e.path)
    else if e.path.extension == some "lean" || e.path.extension == some "c" then out := out.push e.path
  return out.qsort (·.toString < ·.toString)

/-- The trusted Lean files that do not say what is trusted. -/
def unstated : IO (List String) := do
  let mut out := []
  for f in ← trustedFiles do
    if f.extension == some "lean" then
      let text ← IO.FS.readFile f
      unless (text.splitOn "What is trusted:").length > 1 do out := out ++ [f.toString]
  return out

/-- The size of the trusted base, or a failure if it is over budget. -/
def trustedSize : IO String := do
  let mut lines := 0
  for f in ← trustedFiles do
    lines := lines + ((← IO.FS.readFile f).splitOn "\n").length - 1
  if lines > trustedBudget then
    throw (IO.userError s!"Axle/Trusted/ has {lines} lines, over its budget of {trustedBudget}")
  return s!"Axle/Trusted/ has {lines} lines, within its budget of {trustedBudget}"

end Axle.Tests

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.unstated

#eval Axle.Tests.trustedSize
