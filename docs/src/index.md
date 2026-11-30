# Overview

Axle compiles ordinary Mathlib functions for [OpenXLA](https://openxla.org), the compiler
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

- [Installation](install.md) and the [quickstart](quickstart.md) get you started.
- [Writing functions](functions.md) lists everything `@[jit]` compiles.
- [Trust](trust.md) explains why what runs is what you wrote, exactly what is assumed, and
  where floats differ from real numbers.
- [Invariants and AI-assisted work](invariants.md) lists what the build checks.
- The [reference](reference.md) documents every definition you use.

For coding agents, [`AGENTS.md`](https://github.com/frisbro303/axle/blob/main/AGENTS.md) is the
complete guide for agents.

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions. Like
[JAX](https://github.com/jax-ml/jax), it reaches hardware through PJRT.
