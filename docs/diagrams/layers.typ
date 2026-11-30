/// The diagram of `Architecture`: Axle's layers, each building on the ones below it.
#import "style.typ": *

#let layers = card(stack(spacing: 12pt,
  diagram(
    spacing: (10mm, 9mm),
    edge-stroke: 0.7pt + ink,
    rep((0.5, 0), [Reify], [your function becomes a program, `@[jit]`], user, width: 110mm),
    rep((0.5, 1), [Program], [the compiler and its proofs, `∇`], user, width: 110mm),
    rep((0, 2), [Trusted], [StableHLO, the axioms, XLA], trusted, width: 50mm),
    rep((1, 2), [Tensor], [exact values of tensors], user, width: 50mm),
    edge((0.5, 0), (0.5, 1), "-|>"),
    edge((0, 1), (0, 2), "-|>"),
    edge((1, 1), (1, 2), "-|>"),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted]],
))
