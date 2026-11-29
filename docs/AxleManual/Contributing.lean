import VersoManual
import AxleManual.Extending

open Verso.Genre Manual

#doc (Manual) "Contributing" =>

%%%
tag := "contributing"
number := false
%%%

Axle is developed at [github.com/frisbro303/axle](https://github.com/frisbro303/axle). This page
describes what a change must satisfy and how changes to the trusted base are reviewed.

# Before you open a pull request

`lake build Tests` must pass. It runs the golden tests of the printed StableHLO, runs programs on
XLA, checks the proofs, the layers and the trust boundary, and checks that no Lean or C file has a
plain comment. If you changed the API or the documentation, also build this manual
(`cd docs && lake exe axle-manual`): its Lean examples are checked, so they cannot drift from the
code.

Documentation belongs in docstrings and in this manual, not in comments. The manual's diagrams are
[Typst](https://typst.app) files using the fletcher package, in `docs/diagrams`, with the SVGs they
compile to checked in beside them; after changing one, run
`typst compile --format svg docs/diagrams/<name>.typ`. A pre-commit hook checks
for comments before each commit; enable it once with `git config core.hooksPath .githooks`.

# Changing the trusted base

Lean cannot check that `Axle/Trusted/` matches StableHLO and XLA, so people do. A change there needs
careful review against the StableHLO specification, and the pull request should say what changed
and why it is right. The same holds for the golden texts in `Tests/Ops.lean`, which show the exact
StableHLO Axle prints: never update one only to make a test pass.

Keep the trusted base small. Most new functionality is a program built from existing operations,
or an operation whose StableHLO is one existing operation of the model, and neither touches it.

# LLMs and other tools

Contributions written with the help of LLMs or other tools are welcome, under the same rules as any
other:

* The contributor is responsible for the change and must understand it.
* Proofs are checked by Lean, so it does not matter who or what wrote them.
* Changes to `Axle/Trusted/` and to the golden texts need careful human review against the
  StableHLO specification, because there Lean cannot catch mistakes.
* Do not add any agent attribution to commits or pull requests. This is not a place for
  advertisement.

{include AxleManual.Extending}
