"""Write the documentation for language models into the built site.

After `mkdocs build`, writes site/llms.txt, an index of the documentation in the llms.txt format,
site/llms-full.txt, every page as one Markdown file, and a Markdown copy of each page next to its
HTML (site/quickstart.md for site/quickstart/), so that tools can read the source of any page.
Run from the repository root: python3 scripts/llms.py
"""

import pathlib

import yaml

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


def pages(nav):
    for item in nav:
        value = item if isinstance(item, str) else next(iter(item.values()))
        if isinstance(value, list):
            yield from pages(value)
        elif value.endswith(".md"):
            yield value


def title(text):
    return next(line[2:].strip() for line in text.splitlines() if line.startswith("# "))


def main():
    nav = yaml.safe_load((ROOT / "mkdocs.yml").read_text())["nav"]
    index = [f"# Axle\n\n> {SUMMARY}\n\nThe book, which teaches Axle by example, is at {URL}book/.\n",
             "## Documentation\n"]
    full = [f"# Axle\n\n> {SUMMARY}\n"]
    for page in pages(nav):
        text = (DOCS / page).read_text()
        (SITE / page).parent.mkdir(parents=True, exist_ok=True)
        (SITE / page).write_text(text)
        index.append(f"- [{title(text)}]({URL}{page})")
        full.append(text)
    (SITE / "llms.txt").write_text("\n".join(index) + "\n")
    (SITE / "llms-full.txt").write_text("\n\n---\n\n".join(full))


if __name__ == "__main__":
    main()
