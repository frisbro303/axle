/// The diagram of `Architecture`: Axle's layers, each building on the ones below it.
#import "style.typ": *

#let layers = card(p => stack(spacing: 12pt,
  diagram(
    spacing: (10mm, 9mm),
    edge-stroke: 0.7pt + p.ink,
    rep(p, (0.5, 0), [Compile], [your function as primitives, `∇`, `@[axle]`], p.user, width: 110mm),
    rep(p, (0, 1), [Trusted], [the primitives, printing, XLA], p.trusted, width: 50mm),
    rep(p, (1, 1), [Tensor], [making and reading tensors], p.user, width: 50mm),
    edge((0, 0), (0, 1), "-|>"),
    edge((1, 0), (1, 1), "-|>"),
    edge((1, 1), (0, 1), "-|>"),
  ),
  [#key(p, p.user)[checked by Lean] #h(12pt) #key(p, p.trusted)[trusted]],
))
