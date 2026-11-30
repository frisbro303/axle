#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on AMD EPYC 9V74 80-Core Processor, at commit `5917f86ffba1` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [1.29], [1.41], [1.27], [yes],
  [2048 × 2048 matrix times a vector], [0.112], [0.934], [0.161], [yes],
  [`defect` of a 1024 × 256 matrix], [0.61], [0.882], [1.48], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.24], [0.496], [0.351], [yes],
  [1000 steps of explicit Euler, 64 × 64], [2.56], [0.132], [0.138], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [38.2], [26.1],
  [2048 × 2048 matrix times a vector], [35.1], [17.4],
  [`defect` of a 1024 × 256 matrix], [31.3], [22.9],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [10.9], [6.77],
  [1000 steps of explicit Euler, 64 × 64], [36.5], [32.5],
)
