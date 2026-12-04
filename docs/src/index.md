# Overview

Axle compiles ordinary Mathlib functions for [OpenXLA](https://openxla.org), the compiler
behind JAX, and Lean's kernel checks that what runs is the function you wrote.

```lean
@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[axle] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`descend.run` runs on XLA. `loss_nonneg` is a Mathlib theorem about `loss` as written, and holds for
what XLA computes, up to rounding. Running needs no proofs.

How it works fits in a sentence. Each StableHLO operation Axle uses is a Mathlib definition, such as
`matmul`, Mathlib's matrix product. `@[axle]` writes your function in terms of them, and Lean's
kernel checks that the result is your function. That each of these definitions runs on XLA as the
operation it names is the one thing Axle assumes.

- [Installation](install.md) and the [quickstart](quickstart.md) get you started.
- [Writing functions](functions.md) lists everything `@[axle]` compiles.
- [Trust](trust.md) explains why what runs is what you wrote, exactly what is assumed, and
  where floats differ from real numbers.
- [Invariants and AI-assisted work](invariants.md) lists what the build checks.
- The [reference](reference.md) documents every definition you use.

For coding agents, [`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md) is the
complete guide for agents.

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions, and
that gradients can be computed by rewriting them. Like [JAX](https://github.com/jax-ml/jax), it
reaches hardware through PJRT.
