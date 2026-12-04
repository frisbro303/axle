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
specification. Its foundation, `Axle.Trusted.Primitives`, StableHLO's primitives as Mathlib
definitions, imports nothing of Axle. `Axle.Trusted.Lower` prints terms of them as StableHLO, and
`Axle.Trusted.Runtime` runs that on XLA. `Axle.Tensor` makes and reads tensors on top of the
runtime. No trusted layer may depend on `Axle.Compile`, which reads functions as terms of the
primitives and is checked by Lean's kernel, so that what is trusted stays small. -/
def layers : List Layer :=
  [ ⟨`Axle.Trusted.Primitives, [], true⟩,
    ⟨`Axle.Trusted.Lower, [`Axle.Trusted.Primitives], true⟩,
    ⟨`Axle.Trusted.Runtime, [`Axle.Trusted.Primitives, `Axle.Trusted.Lower], true⟩,
    ⟨`Axle.Tensor, [`Axle.Trusted.Primitives, `Axle.Trusted.Lower, `Axle.Trusted.Runtime], true⟩,
    ⟨`Axle.Compile, [`Axle.Trusted.Primitives, `Axle.Trusted.Lower, `Axle.Trusted.Runtime,
      `Axle.Tensor], true⟩ ]

/-- The most specific layer `m` is in. -/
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
info: Axle.Trusted.Lower (Axle.Trusted.Lower) imports Axle.Compile.Read (Axle.Compile); Axle.Trusted.Lower may import [Axle.Trusted.Primitives]
Axle.Trusted.Primitives (Axle.Trusted.Primitives) imports Axle.Tensor (Axle.Tensor); Axle.Trusted.Primitives may import []
Axle.Tensor imports Tests.Run, which is in no layer
Axle.Misc.Foo is in no layer (declare its directory in `layers`)
-/
#guard_msgs in #eval IO.println <| "\n".intercalate <| violations
  [ (`Axle.Trusted.Lower, #[`Axle.Trusted.Primitives, `Axle.Compile.Read]),
    (`Axle.Trusted.Primitives, #[`Mathlib, `Axle.Tensor]),
    (`Axle.Tensor, #[`Axle.Trusted.Runtime.PJRT, `Tests.Run]),
    (`Axle.Misc.Foo, #[]) ]

end Axle.Tests.Architecture

/-! The check, on the actual sources. -/

/-- info: "10 modules respect the layers" -/
#guard_msgs in #eval Axle.Tests.Architecture.checkArchitecture
