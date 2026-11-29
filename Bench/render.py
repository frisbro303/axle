"""Render benchmark results as the manual's chapter on performance.

Reads Bench/axle.json (from `lake exe axle-bench`) and Bench/python.json (from Bench/bench.py),
one JSON object per line, and Bench/meta.json (the machine, date and commit of the measurement),
and writes docs/AxleManual/Performance.lean. With --meta, first writes Bench/meta.json for a
measurement just made on this machine.

The Benchmarks workflow measures on GitHub and saves the three files to the benchmarks branch; the
docs workflow loads the latest of them and renders the chapter before building the manual.
"""

import datetime
import json
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

PROGRAMS = [
    ("matmul512", "512 × 512 matrix product"),
    ("mulVec2048", "2048 × 2048 matrix times a vector"),
    ("defect", "`defect` of a 1024 × 256 matrix"),
    ("chain", "entrywise `exp`, `sqrt`, `abs` over 10⁶ entries, summed"),
    ("euler", "1000 steps of explicit Euler, 64 × 64"),
]


def read(name):
    rows = []
    for line in (ROOT / "Bench" / name).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def cpu():
    try:
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def ms(x):
    return f"{x:.3g}" if x < 100 else f"{x:.0f}"


def agree(values):
    lo, hi = min(values), max(values)
    return hi - lo <= 1e-4 * max(1.0, abs(hi))


def write_meta():
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    (ROOT / "Bench" / "meta.json").write_text(json.dumps(
        {"cpu": cpu(), "date": date, "commit": commit}) + "\n")


def main():
    if "--meta" in sys.argv:
        write_meta()
    results = read("axle.json") + read("python.json")
    versions = next(r for r in results if r.get("impl") == "versions")
    by = {(r["bench"], r["impl"]): r for r in results if "bench" in r}
    meta = json.loads((ROOT / "Bench" / "meta.json").read_text())
    commit, date, machine = meta["commit"], meta["date"], meta["cpu"]

    steady, first = [], []
    for key, what in PROGRAMS:
        n, j, a = by[(key, "numpy")], by[(key, "jax")], by[(key, "axle")]
        same = "yes" if agree([n["checksum"], j["checksum"], a["checksum"]]) else "no"
        steady.append(f"*\n  * {what}\n  * {ms(n['median_ms'])}\n  * {ms(j['median_ms'])}\n"
                      f"  * {ms(a['median_ms'])}\n  * {same}")
        first.append(f"*\n  * {what}\n  * {ms(j['first_ms'])}\n  * {ms(a['first_ms'])}")

    text = f'''import VersoManual

open Verso.Genre Manual

#doc (Manual) "Performance" =>

%%%
tag := "performance"
number := false
%%%

This page compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. The numbers are measured on GitHub's machines whenever Axle changes, and loaded
when the manual is built: these are from {machine}, measured on {date} at commit `{commit}`, with
NumPy {versions["numpy"]} and JAX {versions["jax"]}. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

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
{chr(10).join(steady)}
:::

*The first call* to a program compiles it for the machine, in JAX and in Axle alike, and later calls
reuse the compiled program.

:::table +header
*
  * Program
  * JAX (ms)
  * Axle (ms)
{chr(10).join(first)}
:::
'''
    (ROOT / "docs" / "AxleManual" / "Performance.lean").write_text(text)


if __name__ == "__main__":
    main()
