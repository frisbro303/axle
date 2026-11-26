import Lake
open Lake DSL

package axle where
  leanOptions := #[⟨`autoImplicit, false⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "4cf60f1d6ade733526e1322acd03a057c662d204"

/-! Axle is one library in layers (see `README.md`): `Tensor`, `Rounding`, `Operation`, `Term`,
`Derivative`, `Backend`, `Program`, `LinearAlgebra`.

It is one library (not one per layer) because the backend must be precompiled so that `#eval`
can call into PJRT, and Lake cannot precompile one library whose modules a second one re-exports. -/

target axle_pjrt.o pkg : System.FilePath := do
  let oFile := pkg.buildDir / "c" / "axle_pjrt.o"
  let srcJob ← inputTextFile <| pkg.dir / "c" / "axle_pjrt.c"
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", (pkg.dir / "c").toString]
  buildO oFile srcJob weakArgs #["-fPIC"] "cc"

extern_lib libaxle_pjrt pkg := do
  let o ← axle_pjrt.o.fetch
  buildStaticLib (pkg.staticLibDir / nameToStaticLib "axle_pjrt") #[o]

/-- The library: `import Axle` for the user-facing API. -/
@[default_target]
lean_lib Axle where
  globs := #[.andSubmodules `Axle]
  precompileModules := true

/-- Examples of using Axle (`lake build Examples`; running them needs `AXLE_PJRT_PLUGIN`). -/
lean_lib Examples where
  globs := #[.submodules `Examples]

/-- Checks against the backend that fail the build when wrong (`lake build Tests`; needs
`AXLE_PJRT_PLUGIN`). -/
lean_lib Tests where
  globs := #[.submodules `Tests]

/-- Certified results at larger sizes, with timings (`lake build Bench`; needs `AXLE_PJRT_PLUGIN`). -/
lean_lib Bench where
  globs := #[.submodules `Bench]
