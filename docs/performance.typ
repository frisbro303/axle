#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 10,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 9V74 80-Core Processor, at commit `cfd789ecfbc5` (2026-11-30), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

The median of 20 calls after the first. The last column says whether the results agree to one part
in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [1.28], [2.92], [1.27], [yes],
  [2048 × 2048 matrix times a vector], [0.115], [1.41], [0.215], [yes],
  [`defect` of a 1024 × 256 matrix], [0.617], [1.4], [1.53], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.43], [0.592], [0.384], [yes],
  [1000 steps of explicit Euler, 64 × 64], [2.61], [0.133], [0.142], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [36.1], [23.8],
  [2048 × 2048 matrix times a vector], [30.8], [18.4],
  [`defect` of a 1024 × 256 matrix], [25.4], [22.6],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [12], [6.64],
  [1000 steps of explicit Euler, 64 × 64], [35.4], [29.7],
)
