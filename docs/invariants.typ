#import "@local/tdg:0.1.0": *
#show: docs.doc.with("invariants", title: "Invariants", order: 9,
  description: "What must always hold in Axle's code, what checks it, and how to change it on purpose.")

Axle's guarantee rests on a few things being true of the code at every commit: nothing escapes
Lean's checks, the theorems say what users rely on, the trusted base is small and reviewed, and the
code keeps its structure. Each invariant below is checked by the build, by CI, or both, so that a
mistake, by a person or by a coding agent, fails loudly instead of weakening the guarantee
silently. Each says how to change it on purpose: never by editing the check to make it pass, but
in a commit that says why (#link("/invariants/#declared-changes")[declared changes]).

`lake build Tests` runs the checks marked _build_; the Checks workflow runs them and those marked
_CI_ on every push and pull request.

= Soundness

- *Only Lean's standard axioms.* Every declaration of Axle outside `Axle/Trusted/Runtime/` depends
  only on `propext`, `Classical.choice` and `Quot.sound`; a `sorry` or a `native_decide` shows up as
  another axiom. _Build:_ `Tests/Trust.lean`, which reads what Lean elaborated, and checks that it
  catches each way out.
- *No escape hatches outside the runtime.* No `axiom`, `opaque` (so no `partial`), `unsafe`,
  `@[extern]` or `@[implemented_by]` outside `Axle/Trusted/Runtime/`, which calls into C.
  _Build:_ `Tests/Trust.lean`, and `Tests/Hygiene.lean` in the source.
- *Nothing skips or weakens checking.* No `set_option debug.skipKernelTC`, no raised or removed
  `maxHeartbeats`, no linter turned off, no `@[nolint]` and no `#exit`, anywhere. _Build:_
  `Tests/Hygiene.lean`, which reads the code itself, since none of these leaves a trace in the
  environment.
- *The kernel accepted everything.* Every module of Axle is replayed through Lean's kernel, so
  nothing reached the environment without the kernel's check. _CI:_ `leanchecker`.

= The guarantee

- *The statements are pinned.* The exact statements of the theorems that make what runs compute
  the function (`Expr.compile_spec`, `Program.compile_meaning`, `back_gradient`,
  `view_gradientOf`, `grad_view`, `meaning_eq`), the theorem `@[jit]` declares for a function, and
  the definitions of `Program.meaning` and `Program.run`. _Build:_ `Tests/Statements.lean`. When a
  proof no longer goes through, the proof is fixed; a statement changes only on purpose, with
  `Checks:`.
- *The guarantees use only the standard axioms.* _Build:_ `Tests/Meaning.lean`, for the compiler,
  the backward pass, and functions declared with `@[jit]`.

= The trusted base

- *It is exactly `Axle/Trusted/`*, and no trusted layer depends on programs, the compiler, the
  reifier or user code. _Build:_ `Tests/Architecture.lean`.
- *It says what it assumes.* Every trusted Lean file has a "What is trusted:" statement. _Build:_
  `Tests/Trust.lean`.
- *It stays small.* The trusted base has a budget in lines, `trustedBudget` in `Tests/Trust.lean`.
  It may shrink freely; growing it means raising the budget, with `Checks:`.
- *Everything it can print is reviewed.* Every operation of the model of StableHLO, with each
  entrywise function, comparison and reduction, and every operation of programs, is printed by a
  golden test whose exact text is in `Tests/Ops.lean`. _Build:_ `Tests/Ops.lean`. An operation
  nothing uses is removed from the trusted base, not kept untested. A golden text changes only with
  `Trusted:`, never to make a test pass.
- *The plugin is the pinned one.* The XLA commit, the PJRT header and the plugin for each platform
  are pinned by SHA-256 in `lakefile.lean`; the plugin is built by the Plugins workflow with a
  build-provenance attestation; and the runtime refuses a plugin whose PJRT C API is older, or of
  another major version, than the header Axle was built against.

= Declared changes

- *Changes to the trusted base are declared.* A commit that changes `Axle/Trusted/` or a golden
  text has a line `Trusted: <what changed, and why it still matches StableHLO>`.
- *Changes to the checks are declared.* A commit that changes the checks (the workflows, the hooks,
  the tests that enforce these invariants, the toolchain and dependencies, `CONTRIBUTING.md` and
  `AGENTS.md`) has a line `Checks: <what changed, and why>`.
- *No commit credits a coding agent*, with a `Co-Authored-By:` trailer or a "Generated with" line.

_CI:_ `scripts/check_commits.py`, on every new commit; the `commit-msg` hook runs it before each
commit. `git log --grep '^Trusted:'` is the history of the trusted base. On GitHub, `CODEOWNERS`
asks for the maintainer's review of these paths.

= Structure and documentation

- *The layers are kept.* Each module imports only the layers below it, and the model of StableHLO
  and the printer import only Lean's core library. _Build:_ `Tests/Architecture.lean`.
- *No plain comments.* Lean and C files have docstrings, and no `--`, `/- -/`, `//` or `/* */`.
  _Build:_ `Tests/NoComments.lean`, and the pre-commit hook.
- *Everything is documented.* Every definition, structure, class and inductive type has a
  docstring. _Build:_ `Tests/Docs.lean`.
- *The reference is complete and current.* Every documented declaration users work with is in the
  #link("/reference/")[reference], which is generated from the docstrings. _Build:_
  `Tests/Reference.lean`; _CI:_ the committed reference is the generated one.
- *The documentation's examples compile.* Every ```` ```lean ```` block of these pages compiles
  against Axle. _CI._
