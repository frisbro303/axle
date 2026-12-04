<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo/axle-logo-dark.svg">
    <img alt="Axle" src="docs/logo/axle-logo.svg" height="80">
  </picture>
</h1>

[![Checks](https://github.com/frisbro303/axle/actions/workflows/ci.yml/badge.svg)](https://github.com/frisbro303/axle/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Fast Verified Numerics.** Axle compiles ordinary Mathlib functions for OpenXLA, the compiler
behind JAX, and Lean's kernel checks that what runs is the function you wrote.

**[Documentation](https://frisbro303.github.io/axle/)** -
**[Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants.html)**

```lean
@[axle] def loss (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ :=
  ‖X * w - y‖₂²

@[axle] def descend (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : ℝ^[2] :=
  w - (0.1 : ℝ) • ∇ (fun w => loss X w y) w

#eval descend.run X w y

theorem loss_nonneg (X : ℝ^[3, 2]) (w : ℝ^[2]) (y : ℝ^[3]) : 0 ≤ loss X w y := by
  simp only [loss, normSq_eq, dotProduct]
  exact Finset.sum_nonneg fun _ _ => mul_self_nonneg _
```

`loss` is a Mathlib function, so theorems about it are Mathlib theorems. `@[axle]` writes it with
StableHLO's operations, each a Mathlib definition, and proves `loss.hlo_eq`, that the result is
`loss`. That term runs on XLA as `loss.run`. `∇` is reverse-mode differentiation, written in Mathlib
and proven to compute Mathlib's gradient. Running needs no proofs.

## Performance

<!-- performance: written by Bench/render.py -->
Median milliseconds per call over 10 rounds, in `f32` on the CPU, measured with
`Bench/run.sh` on Apple M5, at commit `f712226a49e3` (2026-12-02), with NumPy 2.5.5 and JAX 0.12.1.
[The documentation](https://frisbro303.github.io/axle/performance.html) also has the first call.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
| 512 × 512 matrix product | 0.170 | 0.204 | 0.196 |
| 2048 × 2048 matrix times a vector | 0.123 | 0.105 | 0.091 |
| `defect` of a 1024 × 256 matrix | 0.113 | 0.181 | 0.170 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.685 | 0.222 | 0.215 |
| 1000 steps of explicit Euler, 64 × 64 | 1.220 | 0.134 | 0.136 |
| gradient of a least-squares loss, 1024 × 256 | 0.025 | 0.044 | 0.032 |
| gradient of a two-layer network, 256 × 64 | 0.041 | 0.057 | 0.045 |
| gradient of eight layers with shared weights, 64 × 64 | 0.047 | 0.020 | 0.013 |
<!-- end of performance -->

These numbers are from the compiler Axle had before `@[axle]`.

## What is trusted

Axle declares no axioms. What it assumes is that each primitive, a Mathlib definition in
`Axle/Trusted/Primitives.lean`, runs on XLA as the StableHLO operation it names, which the tests
check by running every primitive. Everything else, reading functions and computing gradients
included, is checked by Lean's kernel from Lean's standard axioms alone. Rounding is not analysed.
See [Trust](https://frisbro303.github.io/axle/trust.html).

## Building

```sh
lake build          # the library
lake build Tests    # the tests and checks
```

The first build fetches XLA's CPU plugin, built by this repository's Plugins workflow from the XLA
commit JAX 0.12.1 uses, and checks it by SHA-256. For other hardware, set `AXLE_PJRT_PLUGIN`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) and, for coding agents, [AGENTS.md](AGENTS.md).

## History

Axle is a redesign of a prototype developed privately from October 2026. This repository begins
with the redesign, in November 2026.

## Acknowledgements

Axle builds on [SciLean](https://github.com/lecopivo/SciLean), Tomáš Skřivan's library for
scientific computing in Lean, which showed that numerical code can be ordinary Lean definitions.
Axle runs on [OpenXLA](https://openxla.org) and, like [JAX](https://github.com/jax-ml/jax), reaches
hardware through PJRT.
