/// The diagram of `How Axle keeps its promise`: the forms a program takes on its way to XLA, and
/// the function each computes.
#import "style.typ": *

#let lowering = card(stack(spacing: 12pt,
  diagram(
    spacing: (30mm, 9mm),
    edge-stroke: 0.7pt + ink,
    rep((0, 0), [Your function], [a Mathlib definition], user),
    rep((0, 1), [Program], [built by `@[jit]`], user),
    rep((0, 2), [StableHLO program], [Axle's typed model], trusted),
    rep((0, 3), [XLA], [compiles and runs it], external),
    node((1, 1.5), align(center)[*The function it computes* \
      #text(size: 8.5pt)[on exact real tensors]],
      fill: math, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 9pt, width: 56mm),

    edge((0, 0), (0, 1), "-|>", label: lbl[reify], label-side: right),
    edge((0, 1), (0, 2), "-|>", label: lbl[compile], label-side: right),
    edge((0, 2), (0, 3), "-|>", label: lbl[print and run], label-side: right),

    edge((0, 0), (1, 1.5), "--|>", label: lbl[is], label-pos: 0.4, label-side: left),
    edge((0, 1), (1, 1.5), "--|>", label: lbl[same, proven per function], label-pos: 0.5, label-side: left),
    edge((0, 2), (1, 1.5), "--|>", label: lbl[same, proven for all programs], label-pos: 0.5, label-side: right),
    edge((0, 3), (1, 1.5), "--|>", label: lbl[same up to rounding, by the axioms],
      label-pos: 0.5, label-side: right),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted] #h(12pt)
   #key(math)[mathematics] #h(12pt) #key(external)[outside Lean]],
))
