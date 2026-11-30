#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on INTEL(R) XEON(R) PLATINUM 8573C, at commit `e8aebb3b6535` (2026-11-30), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

Each program runs for at least a second after its first call, in 5 rounds, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [0.944], [1.14], [0.979], [yes],
  [2048 × 2048 matrix times a vector], [0.294], [1.65], [0.364], [yes],
  [`defect` of a 1024 × 256 matrix], [0.594], [0.851], [1.31], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.85], [0.806], [0.475], [yes],
  [1000 steps of explicit Euler, 64 × 64], [2.69], [0.194], [0.194], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [42.2], [24.8],
  [2048 × 2048 matrix times a vector], [39.4], [20],
  [`defect` of a 1024 × 256 matrix], [37.8], [26],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [13.1], [8.48],
  [1000 steps of explicit Euler, 64 × 64], [42.7], [36.3],
)
