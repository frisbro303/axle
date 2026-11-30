#!/bin/sh
# Measure Axle, NumPy and JAX on this machine, and update the README's table and the performance
# page. Run it on a quiet machine, plugged in, then commit Bench/results, README.md and
# docs/src/performance.md. ROUNDS sets the number of rounds (10 by default). PYTHON names the Python
# to make the environment with (python3.14 by default, which JAX 0.12.1 supports).
set -eu
cd "$(dirname "$0")/.."

rounds="${ROUNDS:-10}"
python="${PYTHON:-python3.14}"
venv=.lake/bench-venv

if [ ! -x "$venv/bin/python" ]; then
  "$python" -m venv "$venv"
  "$venv/bin/python" -m pip install --quiet numpy jax==0.12.1
fi

lake build axle-bench
mkdir -p Bench/results
: > Bench/results/axle.json
: > Bench/results/python.json
round=1
while [ "$round" -le "$rounds" ]; do
  echo "round $round of $rounds"
  .lake/build/bin/axle-bench >> Bench/results/axle.json
  "$venv/bin/python" Bench/bench.py >> Bench/results/python.json
  round=$((round + 1))
done
"$venv/bin/python" Bench/render.py --meta
