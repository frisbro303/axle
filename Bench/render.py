"""Render benchmark results as the README's performance table and the documentation's page.

Reads Bench/results/axle.json (from `lake exe axle-bench`), Bench/results/python.json (from
Bench/bench.py), one JSON object per line, and Bench/results/meta.json (the machine, date and
commit of the measurement). Writes the table in README.md and docs/performance.typ. With --meta,
first writes meta.json for a measurement just made on this machine. The Benchmarks workflow
measures on GitHub and commits the results with what it renders.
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
    for line in (ROOT / "Bench" / "results" / name).read_text().splitlines():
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
    (ROOT / "Bench" / "results" / "meta.json").write_text(json.dumps(
        {"cpu": cpu(), "date": date, "commit": commit}) + "\n")


def main():
    if "--meta" in sys.argv:
        write_meta()
    results = read("axle.json") + read("python.json")
    versions = next(r for r in results if r.get("impl") == "versions")
    by = {(r["bench"], r["impl"]): r for r in results if "bench" in r}
    meta = json.loads((ROOT / "Bench" / "results" / "meta.json").read_text())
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

Axle, NumPy and JAX on the same five programs and inputs, in `f32` on the CPU, measured on GitHub
whenever Axle changes: on {machine}, at commit `{commit}` ({date}), with NumPy {versions["numpy"]}
and JAX {versions["jax"]}. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler.

= Time per call

The median of 20 calls after the first. The last column says whether the results agree to one part
in 10⁴.

#table(
  columns: 5,
  [*Program*], [*NumPy (ms)*], [*JAX (ms)*], [*Axle (ms)*], [*Same result*],
{chr(10).join(steady)}
)

= The first call

The first call compiles the program, in JAX and Axle alike.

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
Median milliseconds per call, in `f32` on the CPU, measured on GitHub whenever Axle changes: on
{machine}, at commit `{commit}` ({date}), with NumPy {versions["numpy"]} and JAX {versions["jax"]}.
[The documentation](https://frisbro303.github.io/axle/performance/) also has the first call.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
{rows}
{END}'''
    readme = (ROOT / "README.md").read_text()
    start, end = readme.index(BEGIN), readme.index(END) + len(END)
    (ROOT / "README.md").write_text(readme[:start] + section + readme[end:])


if __name__ == "__main__":
    main()
