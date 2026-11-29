/// The diagram of `Architecture`: Axle's layers, each above the layers it imports.
#import "style.typ": *

#let layers = card(stack(spacing: 12pt,
  diagram(
    spacing: (10mm, 9mm),
    edge-stroke: 0.7pt + ink,
    rep((0.5, 0), [Reify], [notation, the reifier, `@[jit]`], user, width: 60mm),
    rep((0.5, 1), [Program], [programs, the compiler and its proof, `∇`], user, width: 60mm),
    rep((0, 2), [Semantics], [what StableHLO means], trusted),
    rep((1, 2), [Runtime], [running on XLA, through PJRT], trusted),
    rep((0, 3), [Tensor], [exact values of tensors], user),
    rep((1, 3), [Print], [StableHLO as text], trusted),
    rep((0.5, 4), [StableHLO], [a typed model of StableHLO], trusted, width: 60mm),

    edge((0.5, 0), (0.5, 1), "-|>"),
    edge((0.5, 1), (0, 2), "-|>"),
    edge((0.5, 1), (1, 2), "-|>"),
    edge((0, 2), (0, 3), "-|>"),
    edge((1, 2), (1, 3), "-|>"),
    edge((1, 2), (0, 3), "-|>"),
    edge((0, 3), (0.5, 4), "-|>"),
    edge((1, 3), (0.5, 4), "-|>"),
  ),
  [#key(user)[checked by Lean] #h(12pt) #key(trusted)[trusted] #h(12pt)
   #text(size: 8.5pt, fill: faint)[arrows: imports]],
))
