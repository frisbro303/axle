#import "@local/tdg:0.1.0": *
#show: docs.doc.with("index", title: "Overview", order: 1,
  description: "Axle: Fast Verified Numerics. Numerical functions in Lean, compiled for XLA with a proof that what runs is what you wrote.")

Axle is a Lean 4 library for numerical computing. You write a numerical function once, as an
ordinary Mathlib definition, and Axle compiles it for #link("https://openxla.org")[OpenXLA], the compiler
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

= Where to go

- *New to Axle?* #link("/install/")[Install it] and follow the #link("/quickstart/")[quickstart]. Then read
  #link("https://frisbro303.github.io/axle/book/")[the Axle book], which teaches Axle by example.
- *Writing functions?* #link("/functions/")[Writing functions] lists every construct `@[jit]`
  compiles, and #link("/sharp-bits/")[floats and other sharp bits] where results can surprise you.
- *Why believe it?* #link("/promise/")[How Axle keeps its promise] explains how a function
  becomes an XLA program that provably computes it, and #link("/trust/")[Trust] exactly what is
  assumed.
- *Looking something up?* The #link("/reference/")[reference] documents every definition you use.
- *Using an AI assistant?* #link("https://frisbro303.github.io/axle/llms.txt")[llms.txt] indexes this documentation, and
  #link("https://frisbro303.github.io/axle/llms-full.txt")[llms-full.txt] is all of it as one plain-text file.

Axle is under development. Its source is at
#link("https://github.com/frisbro303/axle")[github.com/frisbro303/axle], and contributions are welcome:
see #link("https://github.com/frisbro303/axle/blob/main/CONTRIBUTING.md")[CONTRIBUTING.md].

= Acknowledgements

Axle stands on the shoulders of #link("https://github.com/lecopivo/SciLean")[SciLean], Tomáš Skřivan's
library for scientific computing in Lean 4, which showed that numerical code can be written as
ordinary Lean definitions and that Lean's own machinery can work with it. Axle runs on OpenXLA and,
like #link("https://github.com/jax-ml/jax")[JAX], reaches hardware through PJRT.
