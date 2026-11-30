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

/-- The module of Axle's axioms, `Axle/Trusted/Axioms.lean`. -/
def axiomsModule : Name := `Axle.Trusted.Axioms

/-- Declarations of `Axle`'s modules outside `Axle.Trusted.Runtime` and the axioms module. -/
def checkedDecls (env : Environment) : Array Name :=
  env.constants.map₁.fold (init := #[]) fun acc n _ =>
    match moduleOf? env n with
    | some m =>
      if (`Axle).isPrefixOf m && !(`Axle.Trusted.Runtime).isPrefixOf m && m != axiomsModule then
        acc.push n
      else acc
    | none => acc

/-- Axle's axioms: the axioms of `Axle/Trusted/Axioms.lean`. -/
def axleAxioms (env : Environment) : Array Name :=
  env.constants.map₁.fold (init := #[]) fun acc n c =>
    if moduleOf? env n == some axiomsModule && c matches .axiomInfo _ then acc.push n else acc

/-- The declarations of Axle, outside the axioms module, that may depend on Axle's axioms: the
theorems that what runs computes the program. Everything else, including the compiler and its
proof, depends only on Lean's standard axioms. -/
def assumptionUsers : List Name :=
  [``Axle.StableHLO.spec_op_meaning, ``Axle.StableHLO.xla_computes, ``Axle.Program.xla_eq,
    ``Axle.StableHLO.xla_computes_of, ``Axle.Program.xla_eq_kinds]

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
    let allowed := if assumptionUsers.contains n then (axleAxioms env).toList else []
    for ax in ← collectAxioms n do
      unless standardAxioms.contains ax || allowed.contains ax do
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

/-! ## Axle's axioms

Only `Axle/Trusted/Axioms.lean` declares axioms, and they are exactly these: one per operation, one
for programs, one for XLA. The list fails to match if an axiom is added, removed or renamed. The
module declares nothing else outside Lean's checking: no `unsafe`, `@[extern]` or
`@[implemented_by]`, only its axioms and the opaque constants they are about. -/

/--
info: Axle.StableHLO.spec_abs
Axle.StableHLO.spec_add
Axle.StableHLO.spec_broadcast
Axle.StableHLO.spec_compare_eq
Axle.StableHLO.spec_constant
Axle.StableHLO.spec_divide
Axle.StableHLO.spec_dotGeneral
Axle.StableHLO.spec_dynamicSlice
Axle.StableHLO.spec_exponential
Axle.StableHLO.spec_iota
Axle.StableHLO.spec_module
Axle.StableHLO.spec_multiply
Axle.StableHLO.spec_negate
Axle.StableHLO.spec_reshape
Axle.StableHLO.spec_select
Axle.StableHLO.spec_sign
Axle.StableHLO.spec_sqrt
Axle.StableHLO.spec_subtract
Axle.StableHLO.spec_transpose
Axle.StableHLO.xla_implements_spec
-/
#guard_msgs in #eval show CoreM Unit from do
  let names := (Axle.Tests.axleAxioms (← getEnv)).qsort (·.toString < ·.toString)
  IO.println ("\n".intercalate (names.toList.map toString))

/-- info: [] -/
#guard_msgs in #eval show CoreM Unit from do
  let env ← getEnv
  let mut bad := #[]
  for (n, _) in env.constants.map₁.toList do
    if Axle.Tests.moduleOf? env n == some Axle.Tests.axiomsModule then
      for e in Axle.Tests.escapes env n do
        unless e == "is an axiom" || e == "is opaque" do bad := bad.push s!"{n} {e}"
  IO.println (repr bad.toList)

/-! ## The trusted base states what it assumes

Every Lean file of `Axle/Trusted/` says, in its module doc, what is trusted about it (the C bridge,
which may have no comments, is described by `Axle/Trusted/Runtime/PJRT.lean`). -/

namespace Axle.Tests

/-- The `.lean` files of the trusted base. -/
partial def trustedFiles (dir : System.FilePath := "Axle/Trusted") : IO (Array System.FilePath) := do
  let mut out := #[]
  for e in ← dir.readDir do
    if ← e.path.isDir then out := out ++ (← trustedFiles e.path)
    else if e.path.extension == some "lean" then out := out.push e.path
  return out.qsort (·.toString < ·.toString)

/-- The trusted Lean files that do not say what is trusted. -/
def unstated : IO (List String) := do
  let mut out := []
  for f in ← trustedFiles do
    let text ← IO.FS.readFile f
    unless (text.splitOn "What is trusted:").length > 1 do out := out ++ [f.toString]
  return out

end Axle.Tests

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.unstated
