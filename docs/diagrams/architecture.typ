#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 10pt, fill: white)
#set text(font: "Helvetica Neue", size: 10pt, fill: rgb(40, 40, 40))

#let ink = rgb(40, 40, 40)
#let trusted = rgb(252, 232, 196)
#let user = rgb(214, 230, 250)
#let math = rgb(234, 224, 246)

#let layer(pos, name, what, fill, width: 50mm) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 8pt, width: width)

#let key(fill, what) = box[#box(width: 7pt, height: 7pt, fill: fill, stroke: 0.5pt + ink,
  radius: 1.5pt, baseline: 0.5pt) #h(3pt) #text(size: 8.5pt)[#what]]

#align(center, stack(spacing: 10pt,
  diagram(
    spacing: (10mm, 9mm),
    edge-stroke: 0.7pt + ink,
    layer((0.5, 0), [Trace], [your programs, the proven compiler, `jit`], user, width: 72mm),
    layer((0, 1), [Semantics], [what StableHLO computes], trusted),
    layer((1, 1), [Runtime], [runs programs on XLA], trusted),
    layer((0, 2), [Tensor], [positions and exact values], math),
    layer((1, 2), [Print], [StableHLO as text], trusted),
    layer((0.5, 3), [StableHLO], [typed model of StableHLO programs], trusted, width: 72mm),
    edge((0.5, 0), (0, 1), "-|>"),
    edge((0.5, 0), (1, 1), "-|>"),
    edge((0, 1), (0, 2), "-|>"),
    edge((1, 1), (1, 2), "-|>"),
    edge((1, 1), (0, 2), "-|>"),
    edge((0, 2), (0.5, 3), "-|>"),
    edge((1, 2), (0.5, 3), "-|>"),
  ),
  [#key(trusted)[trusted] #h(14pt) #key(user)[what you write, and the proven compiler]
   #h(14pt) #key(math)[mathematics]],
))
