import Tests.Trust
import Lean.Elab.Import

/-! # The architecture check

Fails the build if a module imports across the layers of `DESIGN.md` the wrong way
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

/-- A layer: the modules under `pre`, and the layers they may import besides their own. -/
structure Layer where
  pre : Name
  mayImport : List Name

/-- The layers, from the foundation up (`DESIGN.md`, "Layers"). The most specific prefix wins, so a
subdirectory can be given its own rules by adding it here.

`Axle.Trusted` prints and runs programs, and must never depend on the untrusted reader. `Axle.Front`
is the reader (planned): untrusted, since its output is proof-checked. -/
def layers : List Layer :=
  [ ⟨`Axle.Tensor,    []⟩,
    ⟨`Axle.StableHLO, [`Axle.Tensor]⟩,
    ⟨`Axle.Term,      [`Axle.Tensor, `Axle.StableHLO]⟩,
    ⟨`Axle.Trusted,   [`Axle.Tensor, `Axle.StableHLO, `Axle.Term]⟩,
    ⟨`Axle.Front,     [`Axle.Tensor, `Axle.StableHLO, `Axle.Term, `Axle.Trusted]⟩ ]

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

/-- The violations among `mods`, each a module with its imports. -/
def violations (mods : List (Name × Array Name)) : List String := Id.run do
  let mut out := []
  for (m, imps) in mods do
    let some l := layerOf m
      | out := out ++ [s!"{m} is in no layer (declare its directory in `layers`)"]
    for i in imps do
      unless isInternal i do continue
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
    throw (IO.userError ("imports against the layers of DESIGN.md:\n" ++ "\n".intercalate bad))
  return s!"{mods.length} modules respect the layers"

/-! The checker itself catches what it should. -/

/--
info: Axle.Term.Term (Axle.Term) imports Axle.Trusted.PJRT (Axle.Trusted); Axle.Term may import [Axle.Tensor, Axle.StableHLO]
Axle.Trusted.EmitOp (Axle.Trusted) imports Axle.Front.Reader (Axle.Front); Axle.Trusted may import [Axle.Tensor, Axle.StableHLO, Axle.Term]
Axle.Tensor.Shape imports Tests.Check, which is in no layer
Axle.Misc.Foo is in no layer (declare its directory in `layers`)
-/
#guard_msgs in #eval IO.println <| "\n".intercalate <| violations
  [ (`Axle.Term.Term, #[`Axle.StableHLO.Meaning, `Axle.Trusted.PJRT]),
    (`Axle.Trusted.EmitOp, #[`Axle.Term.Term, `Axle.Front.Reader]),
    (`Axle.Tensor.Shape, #[`Mathlib, `Tests.Check]),
    (`Axle.Misc.Foo, #[]) ]

end Axle.Tests.Architecture

/-! The check, on the actual sources. -/

/-- info: "8 modules respect the layers" -/
#guard_msgs in #eval Axle.Tests.Architecture.checkArchitecture
