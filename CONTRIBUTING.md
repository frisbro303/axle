# Contributing to Axle

Axle is developed at [github.com/frisbro303/axle](https://github.com/frisbro303/axle). This file
describes what a change must satisfy, how changes to the trusted base are reviewed, and how to add
a construct to `@[jit]`.

## Before you open a pull request

`lake build Tests` must pass. It runs the golden tests of the printed StableHLO, runs functions on
XLA, checks the proofs, the layers and the trust boundary, checks that no Lean or C file has a plain
comment, and regenerates `docs/reference.md`, which you commit with your change. If you changed
the API or the documentation, also run `python3 scripts/check_docs.py`, which compiles the Lean
examples of the documentation, and build the book (`cd book && lake exe axle-book`), whose
examples are checked too.

Lean files have no plain comments, only docstrings; run `git config core.hooksPath .githooks`
once to have a hook check this before each commit. Documentation belongs in docstrings, in the
documentation (`docs/`, Markdown) and in the book (`book/`, Verso). The diagrams in
`docs/diagrams` are [Typst](https://typst.app) files using the fletcher package, with the SVGs
they compile to checked in beside them; after changing one, run
`typst compile --format svg docs/diagrams/<name>.typ`.

## Changing the trusted base

Lean cannot check that `Axle/Trusted/` matches StableHLO and XLA, so people do. A change there needs
careful review against the StableHLO specification, and the pull request should say what changed
and why it is right. The same holds for the golden texts in `Tests/Ops.lean`, which show the exact
StableHLO Axle prints: never update one only to make a test pass.

Keep the trusted base small. Most new functionality is a construct compiled to existing operations,
and touches neither the trusted base nor the compiler.

## Adding a construct to `@[jit]`

`@[jit]` compiles a Mathlib term by one rule per construct, in `Axle/Reify/Reify.lean`. A rule
builds a piece of a traced program from the pieces for the construct's arguments, and applies a
lemma, in `Axle/Reify/View.lean`, saying that the piece means the construct. To add a construct
that existing operations can compute, such as `Real.cosh x` as `(exp x + exp (-x)) / 2`:

1. State and prove the lemma: the traced program you build, viewed as Mathlib's types, is the
   construct, given that the pieces for its arguments are its arguments.
2. Add the rule to the reifier, recognising the construct's term, reifying its arguments, building
   the traced program and applying the lemma. Each rule must be decided by the shape of the term,
   without search.
3. Add a function using it to `Tests/Reify.lean`, run on XLA, and a row to the table in
   `docs/functions.md`.

Lean's kernel checks the proof the reifier assembles, so a wrong rule makes `@[jit]` fail rather
than compile the wrong program.

## Adding an operation

When StableHLO has something existing operations cannot express, or that is much faster as one
operation, add an operation of traced programs:

1. Add the constructor to `FOp`, in `Axle/Trace/Expr.lean`, with its input and result shapes in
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

Contributions written with the help of LLMs or other tools are welcome, under the same rules as any
other:

- The contributor is responsible for the change and must understand it.
- Proofs are checked by Lean, so it does not matter who or what wrote them.
- Changes to `Axle/Trusted/` and to the golden texts need careful human review against the
  StableHLO specification, because there Lean cannot catch mistakes.
- Do not add any agent attribution to commits or pull requests. This is not a place for
  advertisement.
