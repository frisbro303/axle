#import "@local/tdg:0.1.0": *
#show: docs.doc.with("index", title: "Overview", order: 1,
  description: "Axle: numerical functions in Lean, compiled for XLA with a proof that what runs is what you wrote.")

Axle compiles ordinary Mathlib functions for #link("https://openxla.org")[OpenXLA], the compiler
behind JAX, and proves that what runs computes them.

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`descend.run` runs on XLA. `loss_nonneg` is a Mathlib theorem about `loss` as written, and holds for
what XLA computes, up to rounding. Running needs no proofs.

- #link("/install/")[Installation] and the #link("/quickstart/")[quickstart] get you started.
- #link("/functions/")[Writing functions] lists everything `@[jit]` compiles.
- #link("/sharp-bits/")[Floats and other sharp bits] lists where results surprise.
- #link("/promise/")[How Axle keeps its promise] and #link("/trust/")[Trust] explain why what runs
  is what you wrote, and exactly what is assumed.
- #link("/invariants/")[Invariants and AI-assisted work] lists what the build checks.
- The #link("/reference/")[reference] documents every definition you use.

Coding agents: #link("https://frisbro303.github.io/axle/llms.txt")[llms.txt] is
#link("https://github.com/frisbro303/axle/blob/main/AGENTS.md")[`AGENTS.md`], the guide for agents.

Axle builds on #link("https://github.com/lecopivo/SciLean")[SciLean], Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions. Like
#link("https://github.com/jax-ml/jax")[JAX], it reaches hardware through PJRT.
