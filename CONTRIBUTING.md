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
- Documentation is docstrings and the pages in `docs/src/`, built with mdBook by `docs/build.sh`.
  Diagrams are Typst, in `docs/diagrams`.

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
[StableHLO specification](https://openxla.org/stablehlo/spec), not proven. It holds the primitives,
StableHLO's operations as Mathlib definitions, the printer, and the runtime. Keep it small. Most new
functionality is written with existing primitives and touches neither the trusted base nor the
printer.

## Adding a construct to `@[axle]`

`@[axle]` reads a function as a term of primitives that is equal to it by definition, one case of
`readT` per construct (`Axle/Compile/Read.lean`). For a construct existing primitives compute, such
as `Real.cosh x`, follow these steps.

1. Add its case to `readT`, building the primitives that compute it. It must be decided by the shape
   of the term, without search.
2. For `∇`, add a rule `rev_…` to `Axle/Compile/Gradient.lean`, proven from Mathlib's derivatives,
   and its case to `rev` (`Axle/Compile/Derive.lean`).
3. Add a function using it to `Tests/Run.lean`, run on XLA with its result checked, and a row to
   `docs/src/functions.md`.

The kernel checks that the term read is the function, so a wrong case fails rather than
miscompiles.

## Adding a primitive

When StableHLO has something existing primitives cannot express, or express fast, follow these
steps. Each is a `Trusted:` change.

1. Define it in `Axle/Trusted/Primitives.lean`, on `View s`, as the specification describes the
   operation over the real numbers, with a docstring naming the operation.
2. Give its StableHLO in `lower` (`Axle/Trusted/Lower.lean`).
3. Run it on XLA in `Tests/Run.lean`, with its result checked, and add the golden text of its
   function to `Tests/Ops.lean`. The build fails until every primitive is run.

## LLMs and coding agents

Welcome, under the same rules. The contributor is responsible for the change and understands it.
Proofs are checked by Lean whoever wrote them. Trusted changes and golden texts need human review.
No commit or pull request credits an agent.
