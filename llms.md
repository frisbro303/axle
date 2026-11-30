# Axle

> Axle is a Lean 4 library for numerical computing. A numerical function is an ordinary Mathlib definition of real numbers, vectors and matrices, marked `@[jit]`; Axle compiles it for OpenXLA, the compiler behind JAX, and Lean's kernel checks a proof that the compiled program computes the function. Theorems about the function are plain Mathlib theorems and hold for what XLA runs, up to floating-point rounding.

The full text of this documentation, in Typst markup, is at https://frisbro303.github.io/axle/llms-full.txt.

## Documentation

- [Overview](https://frisbro303.github.io/axle/): Axle: Fast Verified Numerics. Numerical functions in Lean, compiled for XLA with a proof that what runs is what you wrote.
- [Installation](https://frisbro303.github.io/axle/install/): Adding Axle to a Lean project, and the XLA plugin it fetches.
- [Quickstart](https://frisbro303.github.io/axle/quickstart/): One function, written, run on XLA, and proved about.
- [Writing functions](https://frisbro303.github.io/axle/functions/): Everything @[jit] compiles, and what it declares.
- [Floats and other sharp bits](https://frisbro303.github.io/axle/sharp-bits/): Where results can surprise you: floating point, division by zero, overflow and more.
- [How Axle keeps its promise](https://frisbro303.github.io/axle/promise/): Why what XLA runs computes the function you wrote.
- [Trust](https://frisbro303.github.io/axle/trust/): Exactly what Axle assumes, and how the build checks that nothing else is assumed.
- [Architecture](https://frisbro303.github.io/axle/architecture/): Axle's layers, from the model of StableHLO up to @[jit].
- [Invariants and AI-assisted work](https://frisbro303.github.io/axle/invariants/): How Axle is worked on with AI, what must always hold in its code, what checks it, and how to change it on purpose.
- [Performance](https://frisbro303.github.io/axle/performance/): Axle against NumPy and JAX on five programs, measured on GitHub.
- [Reference](https://frisbro303.github.io/axle/reference/): Everything you use to write and run numerical functions, from Axle's docstrings.

## In the repository

- [AGENTS.md](https://github.com/frisbro303/axle/blob/main/AGENTS.md): the rules for coding agents
  working on Axle, and how to build and test it
- [CONTRIBUTING.md](https://github.com/frisbro303/axle/blob/main/CONTRIBUTING.md): what a change must
  satisfy, how changes to the trusted base are declared and reviewed, and how to add a construct
- [docs/](https://github.com/frisbro303/axle/tree/main/docs): the documentation's pages, in Typst
- [Axle/](https://github.com/frisbro303/axle/tree/main/Axle): the library; `Axle/Trusted/` is
  everything that is assumed rather than proven
- [Tests/](https://github.com/frisbro303/axle/tree/main/Tests): the tests and the checks
  `lake build Tests` runs
