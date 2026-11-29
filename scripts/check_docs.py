"""Check the Lean examples in the documentation.

Every ```lean block of a page in docs/ (a Typst file) is compiled against Axle, the blocks of a page together and
in order, after `import Axle`, `open Axle` and `open scoped Matrix`. Plain ``` blocks, such as
calls of `f.run`, which need the native runtime, are not checked, nor is the generated reference,
whose blocks are signatures. Run from the repository root
after `lake build Axle`: python3 scripts/check_docs.py
"""

import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / ".lake" / "doc-examples"
HEADER = "import Axle\nopen Axle\nopen scoped Matrix\n\n"
BLOCK = re.compile(r"^```lean\n(.*?)^```", re.M | re.S)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    failed = False
    for page in sorted((ROOT / "docs").glob("*.typ")):
        if page.name in ("reference.typ", "site.typ"):
            continue
        blocks = BLOCK.findall(page.read_text())
        if not blocks:
            continue
        name = page.relative_to(ROOT / "docs").with_suffix("").as_posix().replace("/", "_")
        source = OUT / f"{name}.lean"
        source.write_text(HEADER + "\n".join(blocks))
        result = subprocess.run(["lake", "env", "lean", str(source)], cwd=ROOT,
                                capture_output=True, text=True)
        rel = page.relative_to(ROOT)
        if result.returncode != 0 or "error" in result.stdout:
            failed = True
            print(f"{rel}: the examples do not compile\n{result.stdout}{result.stderr}")
        else:
            print(f"{rel}: {len(blocks)} examples compile")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
