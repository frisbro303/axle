#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 10,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

This page compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. The numbers are measured on GitHub's machines whenever Axle changes, and loaded
when this documentation is built: these are from AMD EPYC 9V74 80-Core Processor, measured on 2026-11-29 at commit
`a824024726ef`, with NumPy 2.5.5 and JAX 0.12.1. The programs are in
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
  [512 × 512 matrix product], [1.28], [3.03], [1.28], [yes],
  [2048 × 2048 matrix times a vector], [0.114], [1.31], [0.173], [yes],
  [`defect` of a 1024 × 256 matrix], [0.64], [0.968], [1.59], [yes],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [1.4], [0.354], [0.404], [yes],
  [1000 steps of explicit Euler, 64 × 64], [2.53], [0.118], [0.207], [yes],
)

= The first call

The first call to a program compiles it for the machine, in JAX and in Axle alike, and later calls
reuse the compiled program.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
  [512 × 512 matrix product], [41.1], [165],
  [2048 × 2048 matrix times a vector], [33.8], [98.8],
  [`defect` of a 1024 × 256 matrix], [33.6], [27.8],
  [entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed], [13.2], [32.8],
  [1000 steps of explicit Euler, 64 × 64], [35.8], [39],
)
