#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on one machine.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `3b12dcf7671f` (2026-11-30), with NumPy 2.5.5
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
  [512 × 512 matrix product], [0.170], [0.200], [0.198], [yes],
  [2048 × 2048 matrix times a vector], [0.090], [0.102], [0.097], [yes],
  [`defect` of a 1024 × 256 matrix], [0.110], [0.181], [0.184], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.514], [0.215], [0.220], [yes],
  [1000 steps of explicit Euler, 64 × 64], [1.215], [0.131], [0.147], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [75.485], [113.073],
  [2048 × 2048 matrix times a vector], [15.261], [45.117],
  [`defect` of a 1024 × 256 matrix], [15.473], [24.329],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [5.004], [4.524],
  [1000 steps of explicit Euler, 64 × 64], [17.844], [19.097],
)
