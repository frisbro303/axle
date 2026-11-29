import Lake
open Lake DSL

/-! The Axle book (`lake exe axle-book`), a Verso book on using Axle whose Lean examples are
checked against Axle, and doc-gen4 API pages (`lake build Axle:docs`). Kept separate so the
library itself has no documentation dependencies. -/

package «axle-book» where
  leanOptions := #[⟨`autoImplicit, false⟩]
  packagesDir := "../.lake/packages"

require axle from ".."

require verso from git "https://github.com/leanprover/verso.git" @ "v4.36.0-rc2"

require «doc-gen4» from git "https://github.com/leanprover/doc-gen4" @ "v4.36.0-rc2"

lean_lib AxleBook where

@[default_target]
lean_exe «axle-book» where
  root := `Main
