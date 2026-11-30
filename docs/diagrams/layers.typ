/// The diagram of `Architecture`: Axle's layers, each building on the ones below it.
#import "style.typ": *

#let layers = card(p => stack(spacing: 12pt,
  diagram(
    spacing: (10mm, 9mm),
    edge-stroke: 0.7pt + p.ink,
    rep(p, (0.5, 0), [Reify], [your function becomes a program, `@[jit]`], p.user, width: 110mm),
    rep(p, (0.5, 1), [Program], [the compiler and its proofs, `∇`], p.user, width: 110mm),
    rep(p, (0, 2), [Trusted], [StableHLO, the axioms, XLA], p.trusted, width: 50mm),
    rep(p, (1, 2), [Tensor], [exact values of tensors], p.user, width: 50mm),
    edge((0.5, 0), (0.5, 1), "-|>"),
    edge((0, 1), (0, 2), "-|>"),
    edge((1, 1), (1, 2), "-|>"),
  ),
  [#key(p, p.user)[checked by Lean] #h(12pt) #key(p, p.trusted)[trusted]],
))
