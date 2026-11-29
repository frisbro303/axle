#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 6pt, fill: none)
#set text(font: "Helvetica Neue", size: 10pt, fill: rgb(40, 40, 40))

#let ink = rgb(40, 40, 40)
#let trusted = rgb(252, 232, 196)
#let user = rgb(214, 230, 250)
#let external = rgb(220, 228, 238)

#let stage(pos, name, what, fill) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 8pt, width: 40mm)

#let step(from, to, what) = edge(from, to, "-|>",
  label: text(size: 8.5pt, fill: rgb(90, 90, 90))[#what], label-side: left)

#diagram(
  spacing: 27mm,
  edge-stroke: 0.7pt + ink,
  stage((0, 0), [Your program], [generic in `ArrayOps`], user),
  stage((1, 0), [Traced program], [`Expr`, with a meaning], user),
  stage((2, 0), [StableHLO program], [typed, with a meaning], trusted),
  stage((3, 0), [StableHLO text], [what XLA runs], external),
  step((0, 0), (1, 0), [trace]),
  step((1, 0), (2, 0), [compile, proven]),
  step((2, 0), (3, 0), [print, trusted]),
)
