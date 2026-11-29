/// The diagram of `How Axle keeps its promise`, drawn when the page is built.
#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#let ink = rgb(40, 40, 40)
#let faint = rgb(95, 95, 95)
#let trusted = rgb(252, 232, 196)
#let user = rgb(214, 230, 250)
#let math = rgb(234, 224, 246)
#let external = rgb(222, 226, 232)

#let rep(pos, name, what, fill) = node(pos,
  align(center)[*#name* \ #text(size: 8.5pt)[#what]],
  fill: fill, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 7pt, width: 44mm)

#let lbl(body) = text(size: 8.5pt, fill: faint)[#body]

#let key(fill, what) = box[#box(width: 7pt, height: 7pt, fill: fill, stroke: 0.5pt + ink,
  radius: 1.5pt, baseline: 0.5pt) #h(3pt) #text(size: 8.5pt)[#what]]

/// The forms a program takes on its way to XLA, and the function each computes.
#let lowering = box(fill: white, inset: 10pt, radius: 4pt, {
  set text(font: ("Helvetica Neue", "Libertinus Serif"), size: 10pt, fill: rgb(40, 40, 40))
  stack(spacing: 12pt,
  diagram(
    spacing: (30mm, 9mm),
    edge-stroke: 0.7pt + ink,
    rep((0, 0), [Your function], [a Mathlib definition], user),
    rep((0, 1), [Program], [built by `@[jit]`], user),
    rep((0, 2), [StableHLO program], [Axle's typed model], trusted),
    rep((0, 3), [StableHLO text], [what XLA receives], trusted),
    rep((0, 4), [XLA], [compiles and runs it], external),
    node((1, 2), align(center)[*The function it computes* \
      #text(size: 8.5pt)[on exact real tensors]],
      fill: math, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 9pt, width: 56mm),

    edge((0, 0), (0, 1), "-|>", label: lbl[reify], label-side: right),
    edge((0, 1), (0, 2), "-|>", label: lbl[compile], label-side: right),
    edge((0, 2), (0, 3), "-|>", label: lbl[print], label-side: right),
    edge((0, 3), (0, 4), "-|>", label: lbl[run], label-side: right),

    edge((0, 0), (1, 2), "--|>", label: lbl[is], label-pos: 0.4, label-side: left),
    edge((0, 1), (1, 2), "--|>", label: lbl[same, checked], label-pos: 0.45, label-side: left),
    edge((0, 2), (1, 2), "--|>", label: lbl[same, proven], label-pos: 0.5),
    edge((0, 4), (1, 2), "--|>", label: lbl[same up to rounding, trusted],
      label-pos: 0.5, label-side: right),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted] #h(12pt)
   #key(math)[mathematics] #h(12pt) #key(external)[outside Lean]],
)
})
