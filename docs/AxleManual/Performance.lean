import VersoManual

open Verso.Genre Manual

#doc (Manual) "Performance" =>

%%%
tag := "performance"
%%%

This chapter compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. It is generated when the manual is built, from measurements on the machine that
built it: Apple M5, measured on 2026-11-29 at commit `69ce68493f54`, with NumPy 2.5.5 and JAX
0.12.1. The programs are in `Bench/Main.lean` and `bench/bench.py`.

Every call starts and ends with arrays in host memory, as calls to Axle do, so the times for JAX
and Axle include moving data to XLA and back. NumPy runs each operation in turn, with no compiler;
its matrix products use the system's linear algebra library.

*Time per call*, the median of 20 calls after the first. The last column says whether the three
results agree, to one part in 10⁴.

:::table +header
*
  * Program
  * NumPy (ms)
  * JAX (ms)
  * Axle (ms)
  * Same result
*
  * 512 × 512 matrix product
  * 0.172
  * 0.188
  * 0.345
  * yes
*
  * 2048 × 2048 matrix times a vector
  * 0.171
  * 0.131
  * 0.364
  * yes
*
  * `defect` of a 1024 × 256 matrix
  * 0.106
  * 0.18
  * 0.412
  * yes
*
  * entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed
  * 1.7
  * 0.23
  * 0.314
  * yes
*
  * 1000 steps of explicit Euler, 64 × 64
  * 1.36
  * 0.122
  * 0.177
  * yes
:::

*The first call* to a program compiles it for the machine, in JAX and in Axle alike, and later calls
reuse the compiled program.

:::table +header
*
  * Program
  * JAX (ms)
  * Axle (ms)
*
  * 512 × 512 matrix product
  * 78.4
  * 116
*
  * 2048 × 2048 matrix times a vector
  * 42.9
  * 41.9
*
  * `defect` of a 1024 × 256 matrix
  * 24.7
  * 27.4
*
  * entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed
  * 5.28
  * 4.17
*
  * 1000 steps of explicit Euler, 64 × 64
  * 23.2
  * 16.9
:::
