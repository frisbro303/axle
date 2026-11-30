#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on Intel(R) Xeon(R) 6975P-C, at commit `87ae7d252751` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [0.808], [0.955], [0.81], [yes],
  [2048 × 2048 matrix times a vector], [0.287], [1.76], [0.345], [yes],
  [`defect` of a 1024 × 256 matrix], [0.454], [0.846], [0.76], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.76], [0.827], [0.372], [yes],
  [1000 steps of explicit Euler, 64 × 64], [1.89], [0.151], [0.146], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [34.1], [19.6],
  [2048 × 2048 matrix times a vector], [30.8], [17.7],
  [`defect` of a 1024 × 256 matrix], [29.9], [30.7],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [11.3], [7.34],
  [1000 steps of explicit Euler, 64 × 64], [35.9], [29.8],
)
