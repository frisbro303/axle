#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 10pt, fill: white)
#set text(font: "Helvetica Neue", size: 10pt, fill: rgb(40, 40, 40))

#let ink = rgb(40, 40, 40)
#let trusted = rgb(252, 232, 196)
#let user = rgb(214, 230, 250)
#let external = rgb(220, 228, 238)

#let stage(pos, name, what, fill) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 8pt, width: 48mm)

#let step(from, to, what) = edge(from, to, "-|>",
  label: text(size: 8.5pt, fill: rgb(90, 90, 90))[#what], label-side: right)

#diagram(
  spacing: 11mm,
  edge-stroke: 0.7pt + ink,
  stage((0, 0), [Your program], [generic in `ArrayOps`], user),
  stage((0, 1), [Traced program], [`Expr`, with a meaning], user),
  stage((0, 2), [StableHLO program], [typed, with a meaning], trusted),
  stage((0, 3), [StableHLO text], [what XLA runs], external),
  step((0, 0), (0, 1), [trace]),
  step((0, 1), (0, 2), [compile, proven]),
  step((0, 2), (0, 3), [print, trusted]),
)
