#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 7763 64-Core Processor, at commit `55a070369030` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [1.46], [1.65], [1.52], [yes],
  [2048 × 2048 matrix times a vector], [0.137], [0.962], [0.218], [yes],
  [`defect` of a 1024 × 256 matrix], [0.638], [1.2], [1.92], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [2.28], [0.635], [0.503], [yes],
  [1000 steps of explicit Euler, 64 × 64], [3.34], [0.179], [0.181], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [45.3], [26.3],
  [2048 × 2048 matrix times a vector], [37.4], [20.1],
  [`defect` of a 1024 × 256 matrix], [39.6], [31.5],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [13.5], [7.76],
  [1000 steps of explicit Euler, 64 × 64], [43.2], [36.5],
)
