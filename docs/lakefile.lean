import Lake
open Lake DSL

/-! Axle's documentation: a Verso manual (`lake exe axle-manual`) whose Lean examples are
checked against Axle, and doc-gen4 API pages (`lake build Axle:docs`). Kept separate so the
library itself has no documentation dependencies. -/

package «axle-docs» where
  leanOptions := #[⟨`autoImplicit, false⟩]
  packagesDir := "../.lake/packages"

require axle from ".."

require verso from git "https://github.com/leanprover/verso.git" @ "v4.36.0-rc2"

require «doc-gen4» from git "https://github.com/leanprover/doc-gen4" @ "v4.36.0-rc2"

lean_lib AxleManual where

@[default_target]
lean_exe «axle-manual» where
  root := `Main
