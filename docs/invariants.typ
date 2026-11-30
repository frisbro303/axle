#import "@local/tdg:0.1.0": *
#show: docs.doc.with("invariants", title: "Invariants and AI-assisted work", order: 9,
  description: "How Axle is worked on with AI, what must always hold in its code, what checks it, and how to change it on purpose.")

Axle is developed with the help of LLMs and coding agents, and contributions written that way are
welcome, under the same rules as any other:

- The contributor is responsible for the change and must understand it.
- Proofs are checked by Lean, so it does not matter who or what wrote them.
- Changes to the trusted base (`Axle/Trusted/`) and to the golden texts of the StableHLO Axle prints
  need careful human review against the StableHLO specification, because there Lean cannot catch
  mistakes.
- No commit or pull request credits an agent. This is not a place for advertisement.

Lean makes this safer than in most code: a proof an agent writes is checked like any other. But
an agent under pressure to make the build pass fails in recognisable ways, and each leaves the
proofs checking while the guarantee quietly weakens. Axle's invariants are chosen so that each of
these fails loudly instead:

#table(
  columns: 2,
  [*An agent might…*], [*and then*],
  [prove an easier statement when a proof does not go through], [the statement no longer matches the one pinned in `Tests/Statements.lean`],
  [edit a check until it passes], [the commit changes the checks, and must say why with `Checks:`],
  [update a golden text to match new output], [the commit changes a golden text, and must say why with `Trusted:`],
  [write `sorry`, an axiom, `native_decide`, or an `unsafe` or `@[extern]` declaration], [the trust checks find it, in what Lean elaborated and in the source],
  [skip or weaken checking: `set_option debug.skipKernelTC`, `maxHeartbeats 0`, a linter turned off, `#exit`], [the source scan finds it],
  [grow the trusted base, or add an operation nothing tests], [the trusted budget, or golden coverage, fails the build],
  [break the layering, or leave a definition undocumented], [the architecture check, or the documentation check, fails],
  [credit itself in a commit], [the commit-message check rejects it],
)

Each invariant below is checked by the build, by CI, or both. Each says how to change it on
purpose: never by editing the check to make it pass, but in a commit that says why
(#link("/invariants/#declared-changes")[declared changes]). Agents working on Axle read the same
rules in #link("https://github.com/frisbro303/axle/blob/main/AGENTS.md")[`AGENTS.md`].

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
