<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/axle-logo-dark.svg">
    <img alt="Axle" src="docs/logo/axle-logo.svg" height="80">
  </picture>
</h1>

**Fast Verified Numerics.** Axle compiles ordinary Mathlib functions for OpenXLA, the compiler
behind JAX, and proves that what runs computes them.

**[Documentation](https://frisbro303.github.io/axle/)** -
**[Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants/)**

```lean
@[jit] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[jit] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

#eval descend.run X w y

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`loss` is a Mathlib function, so theorems about it are Mathlib theorems. `@[jit]` compiles it to
`loss.run` and proves `loss.run_spec`: what `loss.run` returns is `loss`, from Axle's axioms. `∇` is
reverse-mode differentiation, proven to compute Mathlib's gradient. Running needs no proofs.

## Performance

<!-- performance: written by Bench/render.py -->
Median milliseconds per call over 5 rounds, in `f32` on the CPU, measured on GitHub whenever
Axle changes: on INTEL(R) XEON(R) PLATINUM 8573C, at commit `e8aebb3b6535` (2026-11-30), with NumPy 2.5.5 and JAX 0.12.1.
[The documentation](https://frisbro303.github.io/axle/performance/) also has the first call.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
| 512 × 512 matrix product | 0.944 | 1.14 | 0.979 |
| 2048 × 2048 matrix times a vector | 0.294 | 1.65 | 0.364 |
| `defect` of a 1024 × 256 matrix | 0.594 | 0.851 | 1.31 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.85 | 0.806 | 0.475 |
| 1000 steps of explicit Euler, 64 × 64 | 2.69 | 0.194 | 0.194 |
<!-- end of performance -->

## What is trusted

Axle's axioms, in `Axle/Trusted/Axioms.lean`: each StableHLO operation computes what the
specification says, a printed module computes its operations in order, and XLA computes what the
specification says. `#print axioms f.run_spec` lists them. Everything else, the front end and the
compiler included, is checked by Lean's kernel. Rounding is not analysed. See
[Trust](https://frisbro303.github.io/axle/trust/).

## Building

```sh
lake build          # the library
lake build Tests    # the tests and checks
```

The first build fetches XLA's CPU plugin, built by this repository's Plugins workflow from the XLA
commit JAX 0.12.1 uses, and checks it by SHA-256. For other hardware, set `AXLE_PJRT_PLUGIN`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and, for coding agents, [AGENTS.md](AGENTS.md).

## Acknowledgements

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions.
Axle runs on [OpenXLA](https://openxla.org) and, like [JAX](https://github.com/jax-ml/jax), reaches
hardware through PJRT.
