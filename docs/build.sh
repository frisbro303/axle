#!/bin/sh
# Build the documentation into site/: render the diagrams with Typst, generate the reference, the
# axioms and AGENTS.md from the built library, and build the pages with mdBook.
set -eu
cd "$(dirname "$0")/.."
mkdir -p docs/src/diagrams
for diagram in lowering layers; do
  for palette in light dark; do
    typst compile --input diagram="$diagram" --input palette="$palette" \
      docs/diagrams/render.typ "docs/src/diagrams/$diagram-$palette.svg"
  done
done
lake build Tests.Reference
lake env lean docs/generate.lean
mdbook build docs
