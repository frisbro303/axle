import Tests.Comments

/-! # The no-comments check

Fails `lake build Tests` if any Lean file in the repository has a plain comment (`--` or
`/- -/`). Docstrings and module docs are allowed. The pre-commit hook in `.githooks/` runs the same
check on the staged files. -/

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Comments.findComments "."
