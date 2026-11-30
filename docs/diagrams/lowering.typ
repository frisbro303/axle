/// The diagram on the page on trust: the forms a program takes on its way to XLA, and
/// the function each computes.
#import "style.typ": *

#let lowering = card(p => stack(spacing: 12pt,
  diagram(
    spacing: (52mm, 9mm),
    edge-stroke: 0.7pt + p.ink,
    rep(p, (0, 0), [Your function], [a Mathlib definition], p.user),
    rep(p, (0, 1), [Program], [built by `@[jit]`], p.user),
    rep(p, (0, 2), [StableHLO program], [Axle's typed model], p.trusted),
    rep(p, (0, 3), [XLA], [compiles and runs it], p.external),
    node((1, 1.5), align(center)[*The function it computes* \
      #text(size: 8.5pt)[on exact real tensors]],
      fill: p.math, stroke: 0.6pt + p.ink, corner-radius: 4pt, inset: 9pt, width: 56mm),

    edge((0, 0), (0, 1), "-|>", label: lbl(p)[reify], label-side: right),
    edge((0, 1), (0, 2), "-|>", label: lbl(p)[compile], label-side: right),
    edge((0, 2), (0, 3), "-|>", label: lbl(p)[print and run], label-side: right),

    edge((0, 0), (1, 1.5), "--|>", label: lbl(p)[is], label-pos: 0.4, label-side: left),
    edge((0, 1), (1, 1.5), "--|>", label: lbl(p)[proven per function], label-pos: 0.5, label-side: left),
    edge((0, 2), (1, 1.5), "--|>", label: lbl(p)[proven for all programs], label-pos: 0.5, label-side: right),
    edge((0, 3), (1, 1.5), "--|>"),
    node((0.6, 2.5), lbl(p)[up to rounding, by the axioms]),
  ),
  [#key(p, p.user)[checked by Lean] #h(12pt) #key(p, p.trusted)[trusted] #h(12pt)
   #key(p, p.math)[mathematics] #h(12pt) #key(p, p.external)[outside Lean]],
))
