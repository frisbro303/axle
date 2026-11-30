/// The diagram of `Architecture`: Axle's layers, each building on the ones below it.
#import "style.typ": *

#let layers = card(stack(spacing: 12pt,
  diagram(
    spacing: (10mm, 10mm),
    edge-stroke: 0.7pt + ink,
    rep((0.5, 0), [Reify], [your function becomes a program, `@[jit]`], user, width: 70mm),
    rep((0.5, 1), [Program], [the compiler and its proofs, `∇`], user, width: 70mm),
    rep((0, 2), [Trusted], [StableHLO, its meaning and text, the axioms, running on XLA], trusted, width: 52mm),
    rep((1, 2), [Tensor], [exact values of tensors], user, width: 40mm),
    edge((0.5, 0), (0.5, 1), "-|>"),
    edge((0.5, 1), (0, 2), "-|>"),
    edge((0.5, 1), (1, 2), "-|>"),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted]],
))
