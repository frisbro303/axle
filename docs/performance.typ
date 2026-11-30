#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 10,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 7763 64-Core Processor, at commit `54e2dbfa6321` (2026-11-30), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

The median of 20 calls after the first. The last column says whether the results agree to one part
in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [1.54], [3.33], [1.53], [yes],
  [2048 × 2048 matrix times a vector], [0.353], [1.68], [0.49], [yes],
  [`defect` of a 1024 × 256 matrix], [0.651], [1.95], [2.74], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [2.35], [0.706], [0.665], [yes],
  [1000 steps of explicit Euler, 64 × 64], [3.34], [0.184], [0.211], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [50.8], [101],
  [2048 × 2048 matrix times a vector], [38.2], [35.9],
  [`defect` of a 1024 × 256 matrix], [41.9], [58.4],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [14.3], [9.01],
  [1000 steps of explicit Euler, 64 × 64], [44.3], [40.6],
)
