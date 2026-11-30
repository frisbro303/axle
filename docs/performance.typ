#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 10,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

This page compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. The numbers are measured on GitHub's machines whenever Axle changes, and loaded
when this documentation is built: these are from Intel(R) Xeon(R) 6975P-C, measured on 2026-11-30 at commit
`10e20fc71696`, with NumPy 2.5.5 and JAX 0.12.1. The programs are in
`Bench/Main.lean` and `Bench/bench.py`.

Every call starts and ends with arrays in host memory, as calls to Axle do, so the times for JAX
and Axle include moving data to XLA and back. NumPy runs each operation in turn, with no compiler;
its matrix products use the system's linear algebra library.

= Time per call

The median of 20 calls after the first. The last column says whether the three results agree, to
one part in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
  [512 × 512 matrix product], [0.799], [1.98], [0.817], [yes],
  [2048 × 2048 matrix times a vector], [0.29], [1.85], [0.377], [yes],
  [`defect` of a 1024 × 256 matrix], [0.49], [0.835], [1.21], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.83], [0.825], [0.376], [yes],
  [1000 steps of explicit Euler, 64 × 64], [1.97], [0.164], [0.165], [yes],
)

= The first call

The first call to a program compiles it for the machine, in JAX and in Axle alike, and later calls
reuse the compiled program.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [31.9], [130],
  [2048 × 2048 matrix times a vector], [29.2], [51.1],
  [`defect` of a 1024 × 256 matrix], [30.2], [38.2],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [12.4], [7.93],
  [1000 steps of explicit Euler, 64 × 64], [35.4], [32.5],
)
