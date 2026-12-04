/// The diagram on the page on trust: the forms a function takes on its way to XLA, and
/// the function each computes.
#import "style.typ": *

#let lowering = card(p => stack(spacing: 12pt,
  diagram(
    spacing: (52mm, 9mm),
    edge-stroke: 0.7pt + p.ink,
    rep(p, (0, 0), [Your function], [a Mathlib definition], p.user),
    rep(p, (0, 1), [`f.hlo`], [written with the primitives], p.user),
    rep(p, (0, 2), [XLA], [runs it as StableHLO], p.external),
    node((1, 1), align(center)[*The function it computes* \
      #text(size: 8.5pt)[on exact real tensors]],
      fill: p.math, stroke: 0.6pt + p.ink, corner-radius: 4pt, inset: 9pt, width: 56mm),

    edge((0, 0), (0, 1), "-|>", label: lbl(p)[read], label-side: right),
    edge((0, 1), (0, 2), "-|>", label: lbl(p)[print and run], label-side: right),

    edge((0, 0), (1, 1), "--|>", label: lbl(p)[is], label-pos: 0.4, label-side: left),
    edge((0, 1), (1, 1), "--|>", label: lbl(p)[`f.hlo_eq`, checked by Lean], label-pos: 0.5, label-side: left),
    edge((0, 2), (1, 1), "--|>"),
    node((0.6, 1.7), lbl(p)[up to rounding, assumed]),
  ),
  [#key(p, p.user)[checked by Lean] #h(12pt) #key(p, p.trusted)[trusted] #h(12pt)
   #key(p, p.math)[mathematics] #h(12pt) #key(p, p.external)[outside Lean]],
))
