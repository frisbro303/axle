# Performance

Axle, NumPy and JAX on the same eight programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `f712226a49e3` (2026-12-02), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`. These numbers are from the compiler Axle had before
`@[axle]`, and are measured again once the benchmarks are ported.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler, and its gradients are
written by hand. JAX's gradients are `jax.grad`.

## Time per call

Each program runs for at least a second after its first call, in 10 rounds, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

| Program | NumPy (ms) | JAX (ms) | Axle (ms) | Same result |
|---|---|---|---|---|
| 512 × 512 matrix product | 0.170 | 0.204 | 0.196 | yes |
| 2048 × 2048 matrix times a vector | 0.123 | 0.105 | 0.091 | yes |
| `defect` of a 1024 × 256 matrix | 0.113 | 0.181 | 0.170 | yes |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 1.685 | 0.222 | 0.215 | yes |
| 1000 steps of explicit Euler, 64 × 64 | 1.220 | 0.134 | 0.136 | yes |
| gradient of a least-squares loss, 1024 × 256 | 0.025 | 0.044 | 0.032 | yes |
| gradient of a two-layer network, 256 × 64 | 0.041 | 0.057 | 0.045 | yes |
| gradient of eight layers with shared weights, 64 × 64 | 0.047 | 0.020 | 0.013 | yes |

## The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

| Program | JAX (ms) | Axle (ms) |
|---|---|---|
| 512 × 512 matrix product | 20.821 | 11.338 |
| 2048 × 2048 matrix times a vector | 10.472 | 8.282 |
| `defect` of a 1024 × 256 matrix | 13.215 | 13.128 |
| entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed | 5.366 | 3.444 |
| 1000 steps of explicit Euler, 64 × 64 | 17.101 | 18.539 |
| gradient of a least-squares loss, 1024 × 256 | 14.491 | 11.890 |
| gradient of a two-layer network, 256 × 64 | 17.648 | 12.700 |
| gradient of eight layers with shared weights, 64 × 64 | 39.160 | 27.620 |
