#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 9V74 80-Core Processor, at commit `2b5948ce1020` (2026-11-30), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

The median of 20 calls after the first. The last column says whether the results agree to one part
in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [1.28], [2.8], [1.29], [yes],
  [2048 × 2048 matrix times a vector], [0.129], [1.2], [0.178], [yes],
  [`defect` of a 1024 × 256 matrix], [0.624], [1.39], [0.884], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.24], [0.794], [0.423], [yes],
  [1000 steps of explicit Euler, 64 × 64], [2.59], [0.12], [0.144], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [43.2], [25],
  [2048 × 2048 matrix times a vector], [32.8], [17.1],
  [`defect` of a 1024 × 256 matrix], [25.1], [20.5],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [12.2], [6.65],
  [1000 steps of explicit Euler, 64 × 64], [36.1], [31.8],
)
