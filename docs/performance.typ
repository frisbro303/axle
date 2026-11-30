#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 8,
  description: "Axle against NumPy and JAX on five programs, measured on one machine.")

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on Apple M5, at commit `e2ba53f1ae47` (2026-11-30), with NumPy 2.5.5
and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

Each program runs for at least a second after its first call, in 10 rounds, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [0.175], [0.204], [0.209], [yes],
  [2048 × 2048 matrix times a vector], [0.102], [0.106], [0.102], [yes],
  [`defect` of a 1024 × 256 matrix], [0.113], [0.183], [0.204], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.671], [0.226], [0.228], [yes],
  [1000 steps of explicit Euler, 64 × 64], [1.217], [0.132], [0.148], [yes],
)

= The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [17.383], [63.856],
  [2048 × 2048 matrix times a vector], [9.591], [27.942],
  [`defect` of a 1024 × 256 matrix], [12.325], [19.257],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [5.276], [4.191],
  [1000 steps of explicit Euler, 64 × 64], [16.807], [19.809],
)
