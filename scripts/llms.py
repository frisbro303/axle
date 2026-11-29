"""Write the documentation for language models into the built site.

After the site is built (typst compile ... docs/site.typ site), writes site/llms.txt, an index of
the documentation in the llms.txt format, with each page's title and description, and
site/llms-full.txt, every page's text in order. The pages are Typst markup, which reads much like
Markdown. Run from the repository root: python3 scripts/llms.py
"""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SITE = ROOT / "site"
URL = "https://frisbro303.github.io/axle/"
SUMMARY = (
    "Axle is a Lean 4 library for numerical computing. A numerical function is an ordinary "
    "Mathlib definition of real numbers, vectors and matrices, marked `@[jit]`; Axle compiles it "
    "for OpenXLA, the compiler behind JAX, and Lean's kernel checks a proof that the compiled "
    "program computes the function. Theorems about the function are plain Mathlib theorems and "
    "hold for what XLA runs, up to floating-point rounding."
)
TEMPLATE = re.compile(r'#show: docs\.doc\.with\("([^"]*)", title: "([^"]*)",.*?description: "([^"]*)"\)',
                      re.S)


def main():
    pages = re.findall(r'#include "([^"]+)"', (DOCS / "site.typ").read_text())
    index = [f"# Axle\n\n> {SUMMARY}\n\nThe book, which teaches Axle by example, is at {URL}book/.\n"
             "The full text of this documentation, in Typst markup, is at "
             f"{URL}llms-full.txt.\n", "## Documentation\n"]
    full = [f"# Axle\n\n> {SUMMARY}\n"]
    for page in pages:
        text = (DOCS / page).read_text()
        m = TEMPLATE.search(text)
        slug, title, description = m.groups()
        url = URL if slug == "index" else f"{URL}{slug}/"
        index.append(f"- [{title}]({url}): {description}")
        body = text[m.end():].strip()
        full.append(f"= {title}\n\n{body}\n")
    (SITE / "llms.txt").write_text("\n".join(index) + "\n")
    (SITE / "llms-full.txt").write_text("\n\n".join(full))


if __name__ == "__main__":
    main()
