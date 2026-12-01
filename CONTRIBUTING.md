# Contributing to Axle

Coding agents also read [`AGENTS.md`](AGENTS.md).
[Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants.html) lists every check
and how to change each on purpose.

## Before a pull request

- `lake build Tests` passes.
- Run `git config core.hooksPath .githooks` once. The hooks check for plain comments, ways around
  Lean's checks, and commit messages. CI checks them again, compiles the documentation's examples,
  and checks the reference is complete.
- `main` is protected. A pull request merges once every check passes and a code owner approves.
- Documentation is docstrings and the Typst pages in `docs/`, built with
  [tdg](https://github.com/frisbro303/tdg). Diagrams are Typst too, in `docs/diagrams`.

## Declaring changes

CI checks every commit's message.

- A commit that changes `Axle/Trusted/` or a golden text in `Tests/Ops.lean` has a line
  `Trusted: <what changed, and why it still matches StableHLO>`.
- A commit that changes a check has a line `Checks: <what changed, and why>`. The checks are the
  workflows, the hooks, `scripts/check_commits.py`, `docs/generate.lean`, the tests listed in
  `scripts/check_commits.py`, the toolchain and dependencies, this file and `docs/agents.md`, the rules of `AGENTS.md`.
- No commit credits a coding agent.

A failing check is fixed in the code. A weaker statement or a golden text updated to match new
output needs a declared reason.

## The trusted base

`Axle/Trusted/` is reviewed against the
[StableHLO specification](https://openxla.org/stablehlo/spec), not proven. It holds the typed model
of StableHLO, its meaning, the printer, Axle's axioms and the runtime. Keep it small. Most new
functionality compiles to existing operations and touches neither the trusted base nor the compiler.

## Adding a construct to `@[jit]`

`@[jit]` compiles a term by one rule per construct (`Axle/Reify/Structural.lean` for whole tensors,
`Axle/Reify/Indexed.lean` under index variables), each with a lemma (`Axle/Reify/Rules.lean`). For a construct existing operations compute, such as `Real.cosh x`, follow these steps.

1. Prove the lemma that the expression the rule builds, viewed as Mathlib's types, is the construct.
2. Add the rule, a function given the reifier's recursive calls (`Rec`), and call it from
   `Axle/Reify/Reify.lean`. It must be decided by the shape of the term, without search.
3. Add a function using it to `Tests/Jit.lean`, run on XLA, and a row to `docs/src/functions.md`.

The kernel checks what the reifier assembles, so a wrong rule fails rather than miscompiles.

## Adding an operation

When StableHLO has something existing operations cannot express, or express fast, follow these steps.

1. Add the constructor to `FOp` (`Axle/Program/Expr.lean`), with its meaning in `FOp.meaning`.
2. Give its StableHLO in `FOp.emit` and prove its case of `FOp.emit_spec`, usually `op1_spec`.
3. If the model lacks the StableHLO operation, add it to `StableHLO.Op` with its meaning and its
   text, and its axiom to `Axle/Trusted/Axioms.lean`. This is a `Trusted:` change.
4. Give its backward pass in `back` and prove its case, or leave it out of `Supported`.
5. Add a golden test to `Tests/Ops.lean`, pin the new axiom in `Tests/Statements.lean`, add it to
   `Model.Axioms` in `Tests/Consistency.lean`, which proves the axioms have a model, run the
   operation on XLA in `Tests/Run.lean`, with its result checked and the axiom in `evidence`, and
   add its clause to `opF` and generated cases to `Tests/Differential.lean`.

Each `match` is total, so the build fails until every part is given.

## LLMs and coding agents

Welcome, under the same rules. The contributor is responsible for the change and understands it.
Proofs are checked by Lean whoever wrote them. Trusted changes and golden texts need human review.
No commit or pull request credits an agent.
