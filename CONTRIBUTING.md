# Contributing to Axle

Axle is developed at [github.com/frisbro303/axle](https://github.com/frisbro303/axle). This file
describes what a change must satisfy, how changes to the trusted base are reviewed, and how to add
a construct to `@[jit]`. Coding agents should also read [`AGENTS.md`](AGENTS.md), and
[`llms.md`](llms.md) indexes the documentation and this repository for LLMs.

## Before you open a pull request

`lake build Tests` must pass. It runs the golden tests of the printed StableHLO, runs functions on
XLA, checks the proofs, the layers and the trust boundary, checks that no Lean or C file has a plain
comment, and regenerates `docs/reference.typ`, which you commit with your change. If you changed
the API or the documentation, note that CI also compiles the Lean examples of the documentation.
[Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants/) lists everything
the build and CI check, and how to change each on purpose.

Lean files have no plain comments, only docstrings, and no way around Lean's checks outside the
places allowed for it (`Tests/Hygiene.lean`). Run `git config core.hooksPath .githooks` once to
have hooks check both, and your commit messages, before each commit; CI checks them again.
Documentation belongs in docstrings and in the documentation (`docs/`, [Typst](https://typst.app)
pages built with [tdg](https://github.com/frisbro303/tdg)). Diagrams are Typst too, in
`docs/diagrams`, drawn with the fletcher package when the pages are built.

## Declaring changes

Some changes cannot be checked by Lean, so they must be visible. CI checks every commit's message:

- A commit that changes the trusted base (`Axle/Trusted/`) or a golden text of the StableHLO Axle
  prints (`Tests/Ops.lean`) has a line `Trusted: <what changed, and why it still matches
  StableHLO>`.
- A commit that changes the checks themselves has a line `Checks: <what changed, and why>`: the
  workflows, the hooks, `scripts/check_*.py`, the tests that enforce the rules (`Tests/Trust.lean`,
  `Tests/Architecture.lean`, `Tests/Hygiene.lean`, `Tests/Statements.lean` and the others listed in
  `scripts/check_commits.py`), the toolchain and dependencies, and this file and `AGENTS.md`.
- No commit credits a coding agent, with a `Co-Authored-By:` trailer or a "Generated with" line.

`git log --grep '^Trusted:'` is then the history of the trusted base, and
`git log --grep '^Checks:'` of the checks. A check that fails is fixed by fixing the code, not the
check: a weaker theorem statement, a golden text updated to match new output, or a raised budget
each needs a declared reason.

## Changing the trusted base

Lean cannot check that `Axle/Trusted/` matches StableHLO and XLA, so people do. A change there needs
careful review against the StableHLO specification, and the pull request should say what changed
and why it is right. The same holds for the golden texts in `Tests/Ops.lean`, which show the exact
StableHLO Axle prints: never update one only to make a test pass.

Keep the trusted base small. Most new functionality is a construct compiled to existing operations,
and touches neither the trusted base nor the compiler. The build enforces this: every trusted file
says what is trusted about it, the trusted base has a budget in lines (`trustedBudget`, in
`Tests/Trust.lean`), and every operation the model can print must be printed by a golden test, so an
operation nothing uses is removed rather than kept.

## Adding a construct to `@[jit]`

`@[jit]` compiles a Mathlib term by one rule per construct, in `Axle/Reify/Reify.lean`. A rule
builds a piece of a program from the pieces for the construct's arguments, and applies a lemma,
in `Axle/Reify/Rules.lean`, saying that the piece means the construct. To add a construct
that existing operations can compute, such as `Real.cosh x` as `(exp x + exp (-x)) / 2`:

1. State and prove the lemma: the expression you build, viewed as Mathlib's types, is the
   construct, given that the pieces for its arguments are its arguments.
2. Add the rule to the reifier, recognising the construct's term, reifying its arguments, building
   the expression and applying the lemma. Each rule must be decided by the shape of the term,
   without search.
3. Add a function using it to `Tests/Jit.lean`, run on XLA, and a row to the table in
   `docs/functions.typ`.

Lean's kernel checks the proof the reifier assembles, so a wrong rule makes `@[jit]` fail rather
than compile the wrong program.

## Adding an operation

When StableHLO has something existing operations cannot express, or that is much faster as one
operation, add an operation of programs:

1. Add the constructor to `FOp`, in `Axle/Program/Expr.lean`, with its input and result shapes in
   its type and a docstring, and give its exact meaning in `FOp.meaning`, stated with Mathlib's
   operations.
2. Give its StableHLO in `FOp.emit` and prove the case of `FOp.emit_spec`. Keep the StableHLO to
   one operation when possible: the proof is then usually `op1_spec`. If the model of StableHLO
   lacks an operation it needs, add a constructor to `StableHLO.Op`, with the types of its operands
   and result in its type, its meaning in `Op.meaning`, and its text in `Op.mlir`. This part is
   trusted; check it against the StableHLO specification.
3. Give its backward pass in `back` and prove its case of `back_spec`, or leave it out of
   `Supported` so that `∇` does not differentiate through it.
4. Add a golden test to `Tests/Ops.lean` with the exact text it prints, and a construct for it to
   `@[jit]`, as above.

Each `match` involved is total, so the build fails until every part is given.

## LLMs and other tools

Contributions written with the help of LLMs or coding agents are welcome, under the same rules as
any other: the contributor is responsible for the change and must understand it, changes to the
trusted base and the golden texts need careful human review, and no commit or pull request credits
an agent. [Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants/) explains
how Axle's invariants keep agents' typical mistakes from weakening its guarantee, and lists every
invariant with what checks it.
