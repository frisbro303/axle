"""Render benchmark results as the README's performance table and the documentation's page.

Reads Bench/results/axle.json (from `lake exe axle-bench`), Bench/results/python.json (from
Bench/bench.py), one JSON object per line and one line per program, implementation and round, and Bench/results/meta.json (the machine, date and
commit of the measurement). Writes the table in README.md and docs/src/performance.md. With --meta,
first writes meta.json for a measurement just made on this machine. Bench/run.sh measures on the
machine it runs on and calls this. With --check, it only checks that Axle, NumPy and JAX agree on
every program, as the Benchmarks workflow does on GitHub, and writes nothing.
"""

import datetime
import json
import pathlib
import platform
import statistics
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
    ("lsqGrad", "gradient of a least-squares loss, 1024 × 256"),
    ("mlpGrad", "gradient of a two-layer network, 256 × 64"),
    ("deepGrad", "gradient of eight layers with shared weights, 64 × 64"),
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
    return f"{x:.3f}"


def agree(values):
    lo, hi = min(values), max(values)
    return hi - lo <= 1e-4 * max(1.0, abs(hi))


def write_meta():
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
    (ROOT / "Bench" / "results" / "meta.json").write_text(json.dumps(
        {"cpu": cpu(), "date": date, "commit": commit}) + "\n")


def check(results):
    """Fail unless Axle, NumPy and JAX agree on every program, in every round."""
    sums = {}
    for r in results:
        if "bench" in r:
            sums.setdefault(r["bench"], []).append(r["checksum"])
    bad = [key for key, _ in PROGRAMS if key not in sums or not agree(sums[key])]
    if bad:
        sys.exit("Axle, NumPy and JAX disagree on: " + ", ".join(bad))
    print("Axle, NumPy and JAX agree on every program.")


def main():
    if "--meta" in sys.argv:
        write_meta()
    results = read("axle.json") + read("python.json")
    if "--check" in sys.argv:
        check(results)
        return
    versions = next(r for r in results if r.get("impl") == "versions")
    rounds = {}
    for r in results:
        if "bench" in r:
            rounds.setdefault((r["bench"], r["impl"]), []).append(r)
    by = {k: {"median_ms": statistics.median(x["median_ms"] for x in rs),
              "first_ms": statistics.median(x["first_ms"] for x in rs),
              "checksum": rs[0]["checksum"],
              "rounds": len(rs)} for k, rs in rounds.items()}
    count = min(r["rounds"] for r in by.values())
    rounds_text = "one round" if count == 1 else f"{count} rounds"
    meta = json.loads((ROOT / "Bench" / "results" / "meta.json").read_text())
    commit, date, machine = meta["commit"], meta["date"], meta["cpu"]

    steady, first = [], []
    for key, what in PROGRAMS:
        n, j, a = by[(key, "numpy")], by[(key, "jax")], by[(key, "axle")]
        same = "yes" if agree([n["checksum"], j["checksum"], a["checksum"]]) else "no"
        steady.append(f"| {what} | {ms(n['median_ms'])} | {ms(j['median_ms'])} | "
                      f"{ms(a['median_ms'])} | {same} |")
        first.append(f"| {what} | {ms(j['first_ms'])} | {ms(a['first_ms'])} |")

    text = f'''# Performance

Axle, NumPy and JAX on the same eight programs and inputs, in `f32` on the CPU, measured on one
machine with `Bench/run.sh`, on {machine}, at commit `{commit}` ({date}), with NumPy {versions["numpy"]}
and JAX {versions["jax"]}. The programs are in `Bench/Main.lean` and `Bench/bench.py`.

Each call starts and ends with arrays in host memory, so JAX's and Axle's times include moving data
to XLA and back. NumPy runs each operation in turn, without a compiler, and its gradients are
written by hand. JAX's gradients are `jax.grad`.

## Time per call

Each program runs for at least a second after its first call, in {rounds_text}, alternating
between Axle and Python. The time is the median over rounds of each round's median call. The last
column says whether the results agree to one part in 10⁴.

| Program | NumPy (ms) | JAX (ms) | Axle (ms) | Same result |
|---|---|---|---|---|
{chr(10).join(steady)}

## The first call

The first call compiles the program, in JAX and Axle alike. The median over rounds.

| Program | JAX (ms) | Axle (ms) |
|---|---|---|
{chr(10).join(first)}
'''
    (ROOT / "docs" / "src" / "performance.md").write_text(text)

    rows = "\n".join(f"| {what} | {ms(by[(key, 'numpy')]['median_ms'])} | "
                     f"{ms(by[(key, 'jax')]['median_ms'])} | {ms(by[(key, 'axle')]['median_ms'])} |"
                     for key, what in PROGRAMS)
    section = f'''{BEGIN}
Median milliseconds per call over {rounds_text}, in `f32` on the CPU, measured with
`Bench/run.sh` on {machine}, at commit `{commit}` ({date}), with NumPy {versions["numpy"]} and JAX {versions["jax"]}.
[The documentation](https://frisbro303.github.io/axle/performance.html) also has the first call.

| Program | NumPy | JAX | Axle |
|---|---|---|---|
{rows}
{END}'''
    readme = (ROOT / "README.md").read_text()
    start, end = readme.index(BEGIN), readme.index(END) + len(END)
    (ROOT / "README.md").write_text(readme[:start] + section + readme[end:])


if __name__ == "__main__":
    main()
