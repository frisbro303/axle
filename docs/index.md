# Axle: Fast Verified Numerics

Axle is a Lean 4 library for numerical computing. You write a numerical function once, as an
ordinary Mathlib definition, and Axle compiles it for [OpenXLA](https://openxla.org), the compiler
behind JAX, and proves that what runs is what you wrote.

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`descend.run` runs a step of gradient descent on XLA. `loss_nonneg` is a Mathlib theorem about the
function as written, and it holds for what XLA runs, up to floating-point rounding: Axle's compiler
is proven correct, and for each function Lean's kernel checks that the program it compiled is that
function. No proofs are needed to run anything.

## Where to go

- **New to Axle?** [Install it](install.md) and follow the [quickstart](quickstart.md). Then read
  [the Axle book](https://frisbro303.github.io/axle/book/), which teaches Axle by example.
- **Writing functions?** [Writing functions](functions.md) lists every construct `@[jit]`
  compiles, and [floats and other sharp bits](sharp-bits.md) where results can surprise you.
- **Why believe it?** [How Axle keeps its promise](concepts/promise.md) explains how a function
  becomes an XLA program that provably computes it, and [Trust](concepts/trust.md) exactly what is
  assumed.
- **Looking something up?** The [reference](reference.md) documents every definition you use.
- **Using an AI assistant?** [llms.txt](https://frisbro303.github.io/axle/llms.txt) indexes this documentation, and
  [llms-full.txt](https://frisbro303.github.io/axle/llms-full.txt) is all of it as one plain-text file.

Axle is under development. Its source is at
[github.com/frisbro303/axle](https://github.com/frisbro303/axle), and contributions are welcome:
see [CONTRIBUTING.md](https://github.com/frisbro303/axle/blob/main/CONTRIBUTING.md).

## Acknowledgements

Axle stands on the shoulders of [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's
library for scientific computing in Lean 4, which showed that numerical code can be written as
ordinary Lean definitions and that Lean's own machinery can work with it. Axle runs on OpenXLA and,
like [JAX](https://github.com/jax-ml/jax), reaches hardware through PJRT.
