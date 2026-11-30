# Notes for coding agents

- Documentation belongs in docstrings and in the documentation (`docs/*.typ`, Typst pages built
  with tdg). Do not create or edit Markdown (`.md`) files unless explicitly asked to.
- Lean files have no plain comments (`--`, `/- -/`); see `CONTRIBUTING.md`.
- Do not add any agent attribution to commits. This is not a place for advertisement.

## Building and testing

- `lake build` builds the library; `lake build Tests` also runs every check. Run it before
  committing.
- `lake build Tests.Trust`, `Tests.Architecture`, `Tests.Ops` run single checks quickly; they need no
  PJRT plugin. `Tests.Run` runs programs on XLA.
- CI compiles the Lean examples in `docs/`. `lake build Tests` regenerates `docs/reference.typ`;
  commit it. `docs/invariants.typ` lists every invariant the build and CI enforce, and how each may
  be changed.
- `lake env leanchecker <Module>` replays a module through Lean's kernel. CI runs it per module.
- Scratch files: `lake env lean /tmp/foo.lean`. Running functions (`f.run`) only works inside the
  built library or tests, not from a scratch file.

## Layout and rules

- Layers and their allowed imports are the table `layers` in `Tests/Architecture.lean`. A new
  directory must be added there.
- `Axle/Trusted/` is everything that must match the world outside Lean: the StableHLO model, its
  meaning, the printer, and the runtime. Changes there need human review against the StableHLO
  specification; say so explicitly when you change it, and keep it small.
- Only `Axle/Trusted/Runtime/` may use `@[extern]`, `opaque`, `unsafe` or `@[implemented_by]`.
  Nothing may use `sorry`, `axiom` or `native_decide`. `Tests.Trust` enforces this.
- Golden texts in `Tests/Ops.lean` are reviewed by hand. Never update one just to make a test pass:
  explain the change in the printed StableHLO.
- When a check fails, fix the code, not the check. Never weaken a statement pinned in
  `Tests/Statements.lean`, update a golden text to match new output, raise `trustedBudget`, or add
  an exception to a check without being asked to, and then declare it.
- Commits that change the trusted base need a `Trusted:` line in their message, and commits that
  change the checks a `Checks:` line; see `CONTRIBUTING.md`. CI rejects commits without them.
- Users write Mathlib functions marked `@[jit]`; the reifier (`Axle/Reify/`) turns them into programs
  (`Axle/Program/`) with a proof. A new construct is a reifier rule and a lemma; see `CONTRIBUTING.md`.

See `CONTRIBUTING.md`, and the documentation's page
[Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants/), for the project's
stance on AI-assisted contributions and how its invariants guard against agents' typical mistakes.
