"""Check commit messages.

Every commit that changes the trusted base, or a golden text of the StableHLO Axle prints, must say
so, with a line `Trusted: <what changed, and why it still matches StableHLO>`. Every commit that
changes the checks themselves (the workflows, the hooks, these scripts, the tests that enforce the
rules, the pinned statements, the toolchain and dependencies, and the rules for contributors and
agents) must say so with a line `Checks: <what changed, and why>`. And no commit may credit a coding
agent: no `Co-Authored-By:` trailer naming one, and no "Generated with" line naming one.

    python3 scripts/check_commits.py <base>..<head>          # every commit in a range (CI)
    python3 scripts/check_commits.py --message-file <file>   # the staged commit (commit-msg hook)
"""

import re
import subprocess
import sys

TRUSTED = ("Axle/Trusted/", "Tests/Ops.lean")
CHECKS = (".github/", ".githooks/", "scripts/check_commits.py",
          "Tests/Trust.lean", "Tests/Architecture.lean", "Tests/Comments.lean",
          "Tests/NoComments.lean", "Tests/Source.lean", "Tests/Hygiene.lean",
          "Tests/NoHygieneViolations.lean", "Tests/Docs.lean", "Tests/Statements.lean",
          "Tests/Meaning.lean", "docs/generate.lean", "lakefile.lean", "lake-manifest.json",
          "lean-toolchain", "docs/agents.md", "CONTRIBUTING.md")
AGENTS = re.compile(r"claude|anthropic|copilot|openai|chatgpt|\bgpt|gemini|cursor|codex|aider|"
                    r"devin|windsurf|\bagent\b|\bbot\b", re.I)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout


def declared(message, word):
    return any(re.match(rf"{word}:\s*\S", line) for line in message.splitlines())


def problems(message, files):
    out = []
    trusted = [f for f in files if f.startswith(TRUSTED)]
    checks = [f for f in files if f.startswith(CHECKS)]
    if trusted and not declared(message, "Trusted"):
        out.append("changes the trusted base without a `Trusted:` line: " + ", ".join(trusted))
    if checks and not declared(message, "Checks"):
        out.append("changes the checks without a `Checks:` line: " + ", ".join(checks))
    for line in message.splitlines():
        if re.match(r"co-authored-by:", line, re.I) and AGENTS.search(line):
            out.append(f"credits a coding agent: {line.strip()}")
        if re.search(r"generated (with|by)", line, re.I) and AGENTS.search(line):
            out.append(f"credits a coding agent: {line.strip()}")
    return out


def main():
    if sys.argv[1:2] == ["--message-file"]:
        message = open(sys.argv[2]).read()
        message = "\n".join(l for l in message.splitlines() if not l.startswith("#"))
        files = git("diff", "--cached", "--name-only").split()
        found = [("this commit", p) for p in problems(message, files)]
    else:
        found = []
        for sha in git("rev-list", "--no-merges", sys.argv[1]).split():
            message = git("log", "-1", "--format=%B", sha)
            files = git("diff-tree", "--no-commit-id", "--name-only", "-r", "--root", sha).split()
            found += [(sha[:12], p) for p in problems(message, files)]
    for where, problem in found:
        print(f"{where}: {problem}")
    if found:
        print("See CONTRIBUTING.md, on declaring changes.")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
