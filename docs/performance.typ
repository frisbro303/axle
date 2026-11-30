#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes, on AMD EPYC 9V45 96-Core Processor, at commit `3b12dcf7671f` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [0.606], [1.16], [0.944], [yes],
  [2048 × 2048 matrix times a vector], [0.0926], [1.6], [0.299], [yes],
  [`defect` of a 1024 × 256 matrix], [0.389], [0.85], [0.833], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [0.958], [0.542], [0.392], [yes],
  [1000 steps of explicit Euler, 64 × 64], [1.99], [0.0999], [0.167], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [33.6], [27.6],
  [2048 × 2048 matrix times a vector], [31.6], [21.4],
  [`defect` of a 1024 × 256 matrix], [30.9], [40.4],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [12.3], [9.11],
  [1000 steps of explicit Euler, 64 × 64], [39.5], [39.2],
)
