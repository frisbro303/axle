#import "@preview/fletcher:0.5.8" as fletcher: diagram, node, edge

#set page(width: auto, height: auto, margin: 10pt, fill: white)
#set text(font: "Helvetica Neue", size: 10pt, fill: rgb(40, 40, 40))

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

#align(center, stack(spacing: 12pt,
  diagram(
    spacing: (30mm, 9mm),
    edge-stroke: 0.7pt + ink,
    rep((0, 0), [Your program], [a Lean definition], user),
    rep((0, 1), [Traced program], [the operations it performs], user),
    rep((0, 2), [StableHLO program], [Axle's typed model], trusted),
    rep((0, 3), [StableHLO text], [what XLA receives], trusted),
    rep((0, 4), [XLA], [compiles and runs it], external),
    node((1, 2), align(center)[*The function it computes* \
      #text(size: 8.5pt)[on exact real tensors]],
      fill: math, stroke: 0.6pt + ink, corner-radius: 4pt, inset: 9pt, width: 56mm),

    edge((0, 0), (0, 1), "-|>", label: lbl[trace], label-side: right),
    edge((0, 1), (0, 2), "-|>", label: lbl[compile], label-side: right),
    edge((0, 2), (0, 3), "-|>", label: lbl[print], label-side: right),
    edge((0, 3), (0, 4), "-|>", label: lbl[run], label-side: right),

    edge((0, 0), (1, 2), "--|>", label: lbl[is], label-pos: 0.4, label-side: left),
    edge((0, 1), (1, 2), "--|>", label: lbl[same, by `rfl`], label-pos: 0.45, label-side: left),
    edge((0, 2), (1, 2), "--|>", label: lbl[same, proven], label-pos: 0.5),
    edge((0, 4), (1, 2), "--|>", label: lbl[same up to rounding, trusted],
      label-pos: 0.5, label-side: right),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted] #h(12pt)
   #key(math)[mathematics] #h(12pt) #key(external)[outside Lean]],
))
