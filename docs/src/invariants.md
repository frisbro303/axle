# Invariants and AI-assisted work

Axle welcomes code written with AI. The contributor is responsible for it and must understand it.
The codebase's correctness is helped by the invariants below, which the build and CI enforce. A
check is never edited to make it pass. A change to one is declared with `Checks:`.

| Invariant | Checked by | When |
|---|---|---|
| Every declaration depends only on `propext`, `Classical.choice` and `Quot.sound`, and so does every theorem `@[axle]` declares in the tests. Axle declares no axioms. | `Tests/Trust.lean`, `Tests/Statements.lean` | build |
| No `unsafe`, `opaque` (so no `partial`), `@[extern]` or `@[implemented_by]` outside `Axle/Trusted/Runtime/`. | `Tests/Trust.lean`, `Tests/Hygiene.lean` | build |
| Every primitive is run. Functions that together use every primitive run on XLA with their results checked, and the build fails if a primitive is in none of them. | `Tests/Run.lean` | build |
| Nothing skips checking. There is no `debug.skipKernelTC`, `maxHeartbeats`, disabled linter, `@[nolint]` or `#exit`. These leave no trace in the environment, so the source is read. | `Tests/Hygiene.lean` | build |
| Lean's kernel accepts every module, replayed from scratch. | `leanchecker` | CI |
| The statements of the guarantees are pinned. They are the theorem `@[axle]` declares, `f.hlo_eq : f.hlo = f`, and what `∇` is: `dot_nabla`, with the dot products `dot_real`, `dot_pi` and `dot_matrix` that determine it, and `nabla_vector`. A failing proof is fixed, never its statement weakened. | `Tests/Statements.lean` | build |
| The trusted base is exactly `Axle/Trusted/`, and no trusted layer depends on the rest. | `Tests/Architecture.lean` | build |
| Each trusted file says what is trusted about it. | `Tests/Trust.lean` | build |
| The StableHLO printed for every primitive is shown in a golden test, and is the lowering of the term `f.hlo_eq` is about. | `Tests/Ops.lean` | build |
| The plugin is the pinned one, by SHA-256 and attestation, and has the PJRT C API the runtime expects. | the build, and the runtime | build, run |
| A commit that changes `Axle/Trusted/` or a golden text says what and why, in a line `Trusted:`. | `scripts/check_commits.py` | commit, CI |
| A commit that changes a check, a workflow, a hook, the toolchain, `docs/generate.lean`, `CONTRIBUTING.md` or the rules for agents (`docs/agents.md`) says what and why, in a line `Checks:`. | `scripts/check_commits.py` | commit, CI |
| No commit credits a coding agent. | `scripts/check_commits.py` | commit, CI |
| Each layer imports only the layers below it. | `Tests/Architecture.lean` | build |
| Lean and C files have no plain comments. | `Tests/NoComments.lean`, the pre-commit hook | build, commit |
| Every definition has a docstring. | `Tests/Docs.lean` | build |
| Tests have no side effects. No test writes, moves or removes a file. | `Tests/Hygiene.lean`, and a check that the working tree is unchanged after the tests | build, CI |
| The reference lists every declaration users see. | `Tests/Reference.lean` | build |
| `AGENTS.md` is the documentation as generated, never edited by hand. | a check that generating it again changes nothing | CI |
| The documentation's generator writes only `docs/`, `AGENTS.md`, `CONTRIBUTING.md` and `README.md`. | `docs/generate.lean`, and a check of what changed when it ran | CI |
| The documentation's examples compile. | the Checks workflow | CI |

_Build_ is `lake build Tests`, _CI_ the Checks workflow on every push, and _commit_ the
`commit-msg` and `pre-commit` hooks. `git log --grep '^Trusted:'` is the history of the trusted
base, and `CODEOWNERS` asks for review of the trusted base and the checks. `main` is protected.
A pull request needs every check to pass and a code owner's review before it merges, and no one
can force-push to `main` or delete it.

## How the invariants guard AI-assisted work

An agent pressed to make the build pass fails in recognisable ways, each leaving the proofs checking
while the guarantee weakens. Each is caught.

| An agent might | and then |
|---|---|
| prove an easier statement | it no longer matches the one pinned in `Tests/Statements.lean` |
| edit a check until it passes | the commit needs a `Checks:` line saying why |
| update a golden text to match new output | the commit needs a `Trusted:` line saying why |
| add an axiom, `sorry`, `native_decide`, `unsafe` or `@[extern]` | the trust checks and the source scan find it |
| skip checking with `debug.skipKernelTC`, `maxHeartbeats 0`, a disabled linter or `#exit` | the source scan finds it |
| add a primitive nothing runs | the coverage check of `Tests/Run.lean` fails |
| break the layering, or leave a definition undocumented | the architecture or documentation check fails |
| write a test with side effects | the source scan, or CI's check of the working tree, fails |

Agents read the same rules in
[`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md).
