# Notes for coding agents

- Documentation belongs in docstrings, in the documentation (`docs/*.typ`, Typst pages built with
  tdg) and in the book (`book/`, Verso). Do not create or edit Markdown (`.md`) files unless
  explicitly asked to.
- Lean files have no plain comments (`--`, `/- -/`); see `CONTRIBUTING.md`.
- Do not add any agent attribution to commits. This is not a place for advertisement.

## Building and testing

- `lake build` builds the library; `lake build Tests` also runs every check. Run it before
  committing.
- `lake build Tests.Trust`, `Tests.Architecture`, `Tests.Ops` run single checks quickly; they need no
  PJRT plugin. `Tests.Run` runs programs on XLA.
- `python3 scripts/check_docs.py` compiles the Lean examples in `docs/`, and
  `cd book && lake exe axle-book` builds the book, whose examples are checked; run both after
  changing the API or the docs. `lake build Tests` regenerates `docs/reference.typ`; commit it.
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
- Users write Mathlib functions marked `@[jit]`; the reifier (`Axle/Reify/`) turns them into programs
  (`Axle/Program/`) with a proof. A new construct is a reifier rule and a lemma; see `CONTRIBUTING.md`.

See `CONTRIBUTING.md` for the project's stance on LLM-assisted contributions.
