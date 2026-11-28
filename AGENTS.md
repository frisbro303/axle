# Notes for coding agents

- Do not create or edit Markdown (`.md`) files unless explicitly asked to. Documentation belongs
  in the manual (`docs/`) and in docstrings.
- Lean files have no plain comments (`--`, `/- -/`); see `README.md`.
- Do not add any agent attribution to commits. This is not a place for advertisement.

## Building and testing

- `lake build` builds the library; `lake build Tests` also runs every check. Run it before
  committing.
- `lake build Tests.Trust`, `Tests.Architecture`, `Tests.Ops` run single checks quickly; they need no
  PJRT plugin. `Tests.Run` runs programs on XLA.
- `cd docs && lake exe axle-manual` builds the manual; its Lean examples are checked, so run it
  after changing the API or the docs.
- `lake env leanchecker <Module>` replays a module through Lean's kernel. CI runs it per module.
- Scratch files: `lake env lean /tmp/foo.lean`. Running programs (`jit`) only works inside the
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
- Programs are generic in `ArrayOps`. A new operation needs its meaning in the `Value` instance
  written exactly like `FOp.meaning`, so that tracing still means the program by `rfl`; see the
  manual's guide on adding an operation.

See the manual's Contributing chapter for the project's stance on LLM-assisted contributions.
