"""Render benchmark results as the documentation's page on performance.

Reads Bench/axle.json (from `lake exe axle-bench`) and Bench/python.json (from Bench/bench.py),
one JSON object per line, and Bench/meta.json (the machine, date and commit of the measurement),
and writes docs/performance.typ and the table in README.md's section on performance. With --meta, first writes Bench/meta.json for a
measurement just made on this machine.

The Benchmarks workflow measures on GitHub and saves the three files to the benchmarks branch; the
docs workflow loads the latest of them and renders the page before building the documentation.
"""

import datetime
import json
import pathlib
import platform
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BEGIN = "<!-- performance: written by Bench/render.py -->"
END = "<!-- end of performance -->"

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
        steady.append(f"  [{what}], [{ms(n['median_ms'])}], [{ms(j['median_ms'])}], "
                      f"[{ms(a['median_ms'])}], [{same}],")
        first.append(f"  [{what}], [{ms(j['first_ms'])}], [{ms(a['first_ms'])}],")

    text = f'''#import "@local/tdg:0.1.0": *
#show: docs.doc.with("performance", title: "Performance", order: 10,
  description: "Axle against NumPy and JAX on five programs, measured on GitHub.")

This page compares Axle with NumPy and JAX on the same five programs, with the same inputs, in
`f32` on the CPU. The numbers are measured on GitHub's machines whenever Axle changes, and loaded
when this documentation is built: these are from {machine}, measured on {date} at commit
`{commit}`, with NumPy {versions["numpy"]} and JAX {versions["jax"]}. The programs are in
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
{chr(10).join(steady)}
)

= The first call

The first call to a program compiles it for the machine, in JAX and in Axle alike, and later calls
reuse the compiled program.

#table(
  columns: 3,
  [*Program*], [*JAX (ms)*], [*Axle (ms)*],
{chr(10).join(first)}
)
'''
    (ROOT / "docs" / "performance.typ").write_text(text)

    rows = "\n".join(f"| {what} | {ms(by[(key, 'numpy')]['median_ms'])} | "
                     f"{ms(by[(key, 'jax')]['median_ms'])} | {ms(by[(key, 'axle')]['median_ms'])} |"
                     for key, what in PROGRAMS)
    section = f'''{BEGIN}
Median time per call, in milliseconds, in `f32` on the CPU, with arrays starting and ending in host
memory: on {machine}, at commit `{commit}` ({date}), with NumPy {versions["numpy"]} and JAX
{versions["jax"]}. The Benchmarks workflow measures on GitHub whenever Axle changes and updates
this table; [the documentation](https://frisbro303.github.io/axle/performance/) also has the time
of the first call, which includes compiling.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
{rows}
{END}'''
    readme = (ROOT / "README.md").read_text()
    start, end = readme.index(BEGIN), readme.index(END) + len(END)
    (ROOT / "README.md").write_text(readme[:start] + section + readme[end:])


if __name__ == "__main__":
    main()
