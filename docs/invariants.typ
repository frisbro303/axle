#import "@local/tdg:0.1.0": *
#show: docs.doc.with("invariants", title: "Invariants and AI-assisted work", order: 9,
  description: "What must always hold in Axle's code, what checks it, and how Axle is worked on with AI.")

Contributions written with LLMs or coding agents are welcome, under the same rules as any other. The
contributor is responsible for the change and must understand it. Lean checks proofs whoever wrote
them. Changes to the trusted base and the golden texts need human review against the StableHLO
specification. No commit or pull request credits an agent.

An agent pressed to make the build pass fails in recognisable ways, each leaving the proofs checking
while the guarantee weakens. Each is caught:

#table(
  columns: 2,
  [*An agent might*], [*and then*],
  [prove an easier statement], [it no longer matches the one pinned in `Tests/Statements.lean`],
  [edit a check until it passes], [the commit needs a `Checks:` line saying why],
  [update a golden text to match new output], [the commit needs a `Trusted:` line saying why],
  [add an axiom, `sorry`, `native_decide`, `unsafe` or `@[extern]`], [the trust checks and the source scan find it],
  [skip checking with `debug.skipKernelTC`, `maxHeartbeats 0`, a disabled linter or `#exit`], [the source scan finds it],
  [add an operation nothing tests], [golden coverage fails],
  [break the layering, or leave a definition undocumented], [the architecture or documentation check fails],
  [write a test with side effects], [the source scan, or CI's check of the working tree, fails],
)

A check is never edited to make it pass. A change to one is declared with `Checks:`
(#link("/invariants/#declared-changes")[declared changes]). Agents read the same rules in
#link("https://github.com/frisbro303/axle/blob/main/AGENTS.md")[`AGENTS.md`].

_Build_ marks checks `lake build Tests` runs. _CI_ marks those only the Checks workflow runs.

= Soundness

- *Only Lean's standard axioms, and Axle's.* Every declaration of Axle depends only on `propext`,
  `Classical.choice` and `Quot.sound`, except `Program.xla_eq`, which also depends on Axle's axioms.
  _Build:_ `Tests/Trust.lean`.
- *Axioms only in one file.* Only `Axle/Trusted/Axioms.lean` declares axioms and opaque constants.
  Its axioms are pinned as a list. _Build:_ `Tests/Trust.lean`.
- *No escape hatches outside the runtime.* No `unsafe`, `opaque` (so no `partial`), `@[extern]` or
  `@[implemented_by]` outside `Axle/Trusted/Runtime/`. _Build:_ `Tests/Trust.lean` and
  `Tests/Hygiene.lean`.
- *Nothing skips checking.* No `debug.skipKernelTC`, `maxHeartbeats`, disabled linter, `@[nolint]` or
  `#exit`. _Build:_ `Tests/Hygiene.lean`, which reads the source, since none of these leaves a trace
  in the environment.
- *The kernel accepted everything.* _CI:_ `leanchecker` replays every module.

= The guarantee

- *Statements are pinned.* `Tests/Statements.lean` holds the exact statements of `Expr.compile_spec`,
  `Program.compile_meaning`, `back_gradient`, `view_gradientOf`, `grad_view`, `meaning_eq`, every
  axiom and `Program.xla_eq`, the definitions of `Program.meaning`, `Program.run` and `Program.xla`,
  and the theorems `@[jit]` declares. A failing proof is fixed, not its statement weakened.
- *The guarantees use only the axioms they should.* _Build:_ `Tests/Meaning.lean`.

= The trusted base

- *It is exactly `Axle/Trusted/`*, and no trusted layer depends on the rest. _Build:_
  `Tests/Architecture.lean`.
- *Each file says what is trusted about it.* _Build:_ `Tests/Trust.lean`.
- *Everything it prints is reviewed.* Every operation, entrywise function, comparison and reduction
  of the model, and every operation of programs, is printed by a golden test in `Tests/Ops.lean`.
  An operation nothing uses is removed. _Build._
- *The plugin is the pinned one*, by SHA-256 and attestation, and the runtime refuses a plugin with an
  older or different PJRT C API.

= Declared changes

- A commit that changes `Axle/Trusted/` or a golden text has a line `Trusted: <what, and why it
  still matches StableHLO>`.
- A commit that changes a check, the workflows, the hooks, the toolchain, `CONTRIBUTING.md` or
  `AGENTS.md` has a line `Checks: <what, and why>`.
- No commit credits a coding agent.

_CI:_ `scripts/check_commits.py`, also run by the `commit-msg` hook. `git log --grep '^Trusted:'` is
the history of the trusted base. `CODEOWNERS` asks for review of these paths.

= Structure

- *Layers.* _Build:_ `Tests/Architecture.lean`.
- *No plain comments* in Lean or C. _Build:_ `Tests/NoComments.lean`, and the pre-commit hook.
- *Every definition has a docstring.* _Build:_ `Tests/Docs.lean`.
- *Tests have no side effects.* No test writes, moves or removes a file. _Build:_
  `Tests/Hygiene.lean`, which finds file-system writes outside the build and the documentation's
  generator. _CI:_ the working tree is unchanged after `lake build Tests`.
- *The reference is complete.* `docs/generate.lean` generates it from the docstrings and fails on a
  missing entry. _CI._
- *The documentation's generator writes only documentation*: `docs/`, `AGENTS.md`, `CONTRIBUTING.md`
  and `README.md`. It refuses any other path, and _CI_ checks that nothing else changed when it ran.
- *The documentation's examples compile.* _CI._
