import Tests.Trust
import Lean.Elab.Import

/-! # The architecture check

Fails the build if a module imports across Axle's layers the wrong way
(`lake build Tests.Architecture`, no PJRT plugin needed).

`layers` below is the architecture, written down once. Each layer is a module prefix and the layers
it may import. For each file under `Axle/`, its imports are read with Lean's own header parser and
checked against the table:

* every file belongs to a declared layer (a new directory must be added to `layers`);
* every import of an `Axle` or `Tests` module is of the same layer or of one the layer may import.

Imports outside Axle (`Mathlib`, `Lean`, …) are not restricted. Lean rejects import cycles itself,
so checking direct imports is enough: if every edge goes the allowed way, so does every path. -/

open Lean

namespace Axle.Tests.Architecture

/-- A layer: the modules under `pre`, the layers they may import besides their own, and whether
they may import anything outside Axle besides Lean's core library (`Init`, `Std`, `Lean`). -/
structure Layer where
  pre : Name
  mayImport : List Name
  external : Bool

/-- The layers, from the foundation up. The most specific prefix wins, so a
subdirectory can be given its own rules by adding it here.

`Axle.Trusted` is everything that must match the world outside Lean, reviewed against the StableHLO
specification. Its foundation, `Axle.Trusted.StableHLO`, the typed model of StableHLO, imports
nothing, not even Mathlib, and neither does the printer, `Axle.Trusted.Print`, so that both can be
reviewed on their own. `Axle.Trusted.Semantics` gives the model its meaning, and
`Axle.Trusted.Runtime` runs it on XLA. No trusted layer may depend on `Axle.Program`, the programs,
the compiler and its proof, so that what is trusted stays small. `Axle.Reify`, which turns Mathlib
functions into programs, builds on `Axle.Program`. -/
def layers : List Layer :=
  [ ⟨`Axle.Trusted.StableHLO, [], false⟩,
    ⟨`Axle.Tensor, [`Axle.Trusted.StableHLO], true⟩,
    ⟨`Axle.Trusted.Semantics, [`Axle.Trusted.StableHLO, `Axle.Tensor], true⟩,
    ⟨`Axle.Trusted.Print, [`Axle.Trusted.StableHLO], false⟩,
    ⟨`Axle.Trusted.Runtime, [`Axle.Trusted.StableHLO, `Axle.Tensor, `Axle.Trusted.Print], true⟩,
    ⟨`Axle.Trusted.Axioms, [`Axle.Trusted.StableHLO, `Axle.Tensor, `Axle.Trusted.Semantics,
      `Axle.Trusted.Print], true⟩,
    ⟨`Axle.Program, [`Axle.Trusted.StableHLO, `Axle.Tensor, `Axle.Trusted.Semantics,
      `Axle.Trusted.Print, `Axle.Trusted.Runtime, `Axle.Trusted.Axioms], true⟩,
    ⟨`Axle.Reify, [`Axle.Trusted.StableHLO, `Axle.Tensor, `Axle.Trusted.Semantics,
      `Axle.Trusted.Print, `Axle.Trusted.Runtime, `Axle.Trusted.Axioms, `Axle.Program], true⟩ ]

/-- The layer of module `m`: the declared layer with the longest prefix of `m`. -/
def layerOf (m : Name) : Option Layer :=
  layers.foldl (init := none) fun best l =>
    if !l.pre.isPrefixOf m then best
    else match best with
      | some b => if b.pre.getNumParts ≥ l.pre.getNumParts then some b else some l
      | none => some l

/-- Modules of this repository, as opposed to dependencies. -/
def isInternal (m : Name) : Bool :=
  (`Axle).isPrefixOf m || (`Tests).isPrefixOf m

/-- Modules of Lean's core library. -/
def isCore (m : Name) : Bool :=
  [`Init, `Std, `Lean].any (·.isPrefixOf m)

/-- The violations among `mods`, each a module with its imports. -/
def violations (mods : List (Name × Array Name)) : List String := Id.run do
  let mut out := []
  for (m, imps) in mods do
    let some l := layerOf m
      | out := out ++ [s!"{m} is in no layer (declare its directory in `layers`)"]
    for i in imps do
      unless isInternal i do
        unless l.external || isCore i do
          out := out ++ [s!"{m} ({l.pre}) imports {i}; {l.pre} may import only Lean's core library besides Axle"]
        continue
      match layerOf i with
      | none => out := out ++ [s!"{m} imports {i}, which is in no layer"]
      | some li =>
        unless li.pre == l.pre || l.mayImport.contains li.pre do
          out := out ++ [s!"{m} ({l.pre}) imports {i} ({li.pre}); {l.pre} may import {l.mayImport}"]
  return out

/-- The module name of a file path such as `Axle/Term/Term.lean`. -/
def moduleOf (f : System.FilePath) : Name :=
  (f.withExtension "").components.foldl Name.str .anonymous

/-- Each file under `Axle/`, with the modules it imports. -/
def readModules : IO (List (Name × Array Name)) := do
  let files := (← leanFiles "Axle").qsort (·.toString < ·.toString)
  files.toList.mapM fun f => do
    let (imps, _, msgs) ← Lean.Elab.parseImports (← IO.FS.readFile f) f.toString
    if msgs.hasErrors then throw (IO.userError s!"{f}: cannot parse its imports")
    return (moduleOf f, imps.map (·.module))

def checkArchitecture : IO String := do
  let mods ← readModules
  let bad := violations mods
  unless bad.isEmpty do
    throw (IO.userError ("imports against the layers in Tests/Architecture.lean:\n" ++ "\n".intercalate bad))
  return s!"{mods.length} modules respect the layers"

/-! The checker itself catches what it should. -/

/--
info: Axle.Trusted.Print (Axle.Trusted.Print) imports Axle.Program.Api (Axle.Program); Axle.Trusted.Print may import [Axle.Trusted.StableHLO]
Axle.Trusted.Semantics.Meaning (Axle.Trusted.Semantics) imports Axle.Program.Expr (Axle.Program); Axle.Trusted.Semantics may import [Axle.Trusted.StableHLO, Axle.Tensor]
Axle.Trusted.StableHLO.Syntax (Axle.Trusted.StableHLO) imports Mathlib; Axle.Trusted.StableHLO may import only Lean's core library besides Axle
Axle.Trusted.StableHLO.Type (Axle.Trusted.StableHLO) imports Axle.Tensor.Shape (Axle.Tensor); Axle.Trusted.StableHLO may import []
Axle.Tensor.Shape imports Tests.Check, which is in no layer
Axle.Misc.Foo is in no layer (declare its directory in `layers`)
-/
#guard_msgs in #eval IO.println <| "\n".intercalate <| violations
  [ (`Axle.Trusted.Print, #[`Axle.Trusted.StableHLO.Syntax, `Axle.Program.Api]),
    (`Axle.Trusted.Semantics.Meaning, #[`Axle.Trusted.StableHLO.Syntax, `Axle.Program.Expr]),
    (`Axle.Trusted.StableHLO.Syntax, #[`Init.Core, `Mathlib]),
    (`Axle.Trusted.StableHLO.Type, #[`Axle.Tensor.Shape]),
    (`Axle.Tensor.Shape, #[`Mathlib, `Tests.Check]),
    (`Axle.Misc.Foo, #[]) ]

end Axle.Tests.Architecture

/-! The check, on the actual sources. -/

/-- info: "21 modules respect the layers" -/
#guard_msgs in #eval Axle.Tests.Architecture.checkArchitecture
