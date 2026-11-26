# Axle

Verified tensor programs for OpenXLA, in Lean 4 with Mathlib. You write a program as an ordinary
Lean function with matrix algebra; Axle runs it on XLA (any PJRT backend), and you prove what it
computes with ordinary Mathlib:

```lean
open Axle

def loss (x : Matrix 3 4) : Scalar := (x.hadamard x).sum

#eval jit (grad loss) A                     -- runs on XLA: 2A
example (A D : Value [3, 4]) :
    HasDerivAt (fun τ => meaning loss (Values.single fun i => A i + τ * D i) ())
      (∑ i, meaning (grad loss) (Values.single A) i * D i) 0 :=
  grad_correct loss A D (fun t _ => Term.defined_of_smoothEverywhere t (by decide) _)
```

## What is proven

| | theorem |
|---|---|
| What runs is what the program means | `compileFn_meaning`: the program `jit` prints as StableHLO means `meaning f` |
| Gradients | `grad_correct`: `meaning (grad f)` is the gradient of `meaning f` |
| Floating point, short programs | `Term.error`: every `Float32` result is within `bound` of the meaning, whatever order XLA sums in |
| Floating point, anything | `check_certify`: a check such as `QR - A`, run on the computed floats, bounds its exact value by computed quantities |

The fast linear algebra — QR, Cholesky, triangular solves, symmetric eigendecomposition — is
XLA's own; `qrCertified`, `choleskyCertified` and `eighCertified` return results with certified
bounds on their residuals. What is trusted is listed in [`TRUSTED.md`](TRUSTED.md).

## Layout

| Directory | What it holds |
|---|---|
| `Axle/Tensor` | Shapes of any rank, positions, exact values; bridges to Mathlib matrices, vectors, reals |
| `Axle/Rounding` | The `Float32` rounding model (trusted assumptions) and rounded-sum bounds |
| `Axle/Operation` | The operations (`Op`): each one's meaning, rounding rule with proven bound, certificate law |
| `Axle/Term` | Programs (every step named, variables scoped), their meaning, the error and certificate theorems |
| `Axle/Derivative` | Each operation's derivative and gradient program; reverse mode (`Term.revK`), proven |
| `Axle/Backend` | The StableHLO printer (trusted) and PJRT runner |
| `Axle/Program` | What users write: `Matrix`, `Vector`, `Scalar`, `loop`, `share`; `meaning`, `jit`, `grad` |
| `Axle/LinearAlgebra` | XLA's factorizations with certificates |
| `c/` | The PJRT C bridge (trusted) |

## Adding an operation

Add a constructor to `Op` (`Axle/Operation/Op.lean`). The build then fails at every place it must
be given: its meaning and rounding rule (`Operation/Table.lean`), its StableHLO
(`Backend/StableHLO.lean`), its certificate data (`Operation/Certificate.lean`), its derivative and
gradient program (`Derivative/Table.lean`). Most additions should instead be programs built from
operations: they need no new trust and inherit every theorem.

## Running

```sh
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so
lake build Tests        # checks on XLA; fails the build if a check fails
lake build Examples
```

XLA's CPU plugin runs everything; Apple's Metal plugin runs elementwise operations, products and
loops, but not XLA's factorizations.

Not yet differentiable: `reshape`, `concat`, slices and the factorizations (no gradient is claimed
for programs using them), and loops (`grad` of a program with a loop is not proven; unrolling is
the planned route).
