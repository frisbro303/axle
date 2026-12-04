# Performance

Axle, NumPy and JAX on the same 5 programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `7bcff3dbb0f7` (2026-12-04), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler, and its gradients are
written by hand. JAX's gradients are `jax.grad`.

## Time per call

Each program runs for at least a second after its first call, in 10 rounds, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

| Program | NumPy (ms) | JAX (ms) | Axle (ms) | Same result |
|---|---|---|---|---|
| 512 × 512 matrix product | 0.181 | 0.204 | 0.198 | yes |
| 2048 × 2048 matrix times a vector | 0.108 | 0.104 | 0.092 | yes |
| `defect` of a 1024 × 256 matrix | 0.113 | 0.181 | 0.169 | yes |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.659 | 0.218 | 0.220 | yes |
| gradient of a least-squares loss, 1024 × 256 | 0.028 | 0.047 | 0.043 | yes |

## The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

| Program | JAX (ms) | Axle (ms) |
|---|---|---|
| 512 × 512 matrix product | 16.442 | 12.902 |
| 2048 × 2048 matrix times a vector | 9.872 | 8.934 |
| `defect` of a 1024 × 256 matrix | 11.982 | 18.528 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 5.056 | 3.730 |
| gradient of a least-squares loss, 1024 × 256 | 17.040 | 18.296 |
