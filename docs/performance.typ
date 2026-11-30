#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 7763 64-Core Processor, at commit `bfa7044d3b4b` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [1.47], [1.6], [1.52], [yes],
  [2048 × 2048 matrix times a vector], [0.139], [0.906], [0.212], [yes],
  [`defect` of a 1024 × 256 matrix], [0.64], [1.19], [1.92], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [2.28], [0.672], [0.506], [yes],
  [1000 steps of explicit Euler, 64 × 64], [3.41], [0.179], [0.186], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [44.5], [27.6],
  [2048 × 2048 matrix times a vector], [37.1], [20.3],
  [`defect` of a 1024 × 256 matrix], [40.5], [31.5],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [13.2], [7.69],
  [1000 steps of explicit Euler, 64 × 64], [42.7], [37.9],
)
