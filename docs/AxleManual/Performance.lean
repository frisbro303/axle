import VersoManual

open Verso.Genre Manual

#doc (Manual) "Performance" =>

%%%
tag := "performance"
number := false
%%%

This page compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. The numbers are measured on GitHub's machines whenever Axle changes, and loaded
when the manual is built: these are from INTEL(R) XEON(R) PLATINUM 8573C, measured on 2026-11-29 at commit `b67c38ab7bed`, with
NumPy 2.5.5 and JAX 0.12.1. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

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
  * 0.964
  * 3.26
  * 0.989
  * yes
*
  * 2048 × 2048 matrix times a vector
  * 0.304
  * 2.43
  * 0.402
  * yes
*
  * `defect` of a 1024 × 256 matrix
  * 0.604
  * 1.32
  * 0.852
  * yes
*
  * entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed
  * 1.9
  * 0.904
  * 0.523
  * yes
*
  * 1000 steps of explicit Euler, 64 × 64
  * 2.72
  * 0.184
  * 0.236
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
  * 48.6
  * 27
*
  * 2048 × 2048 matrix times a vector
  * 43.1
  * 22.8
*
  * `defect` of a 1024 × 256 matrix
  * 41.2
  * 57.5
*
  * entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed
  * 14.9
  * 10.2
*
  * 1000 steps of explicit Euler, 64 × 64
  * 45.9
  * 41.7
:::
