import Tests.Hygiene

/-! # The hygiene check

Fails `lake build Tests` if a word that gets around Lean's checks is written where it may not be
(`Tests/Hygiene.lean`). -/

/-- info: [] -/
#guard_msgs in #eval Axle.Tests.Hygiene.violations "."
