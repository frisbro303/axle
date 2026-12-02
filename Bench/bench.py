"""The benchmark programs of Bench/Main.lean, in NumPy and JAX, on the same inputs.

NumPy's gradients are written by hand, and JAX's are `jax.grad`.

Prints one JSON object per program and implementation: the time of the first call (for JAX this
includes compiling), the median time of later calls, and a checksum of the result. Every call
starts and ends with host arrays, as Axle's do, so JAX's times include moving data to the device
and back. Everything is f32 on the CPU.
"""

import json
import statistics
import time

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_platforms", "cpu")

BUDGET_S = 1.0
MIN_CALLS = 10
MAX_CALLS = 2000


def data(shape, seed, divisor):
    k = np.arange(int(np.prod(shape)), dtype=np.int64)
    return (((k * 7 + seed) % 11 - 5) / divisor).astype(np.float32).reshape(shape)


def np_matmul512(a, b):
    return a @ b


def np_mulvec2048(a, v):
    return a @ v


def np_defect(x):
    g = x.T @ x - np.eye(256, dtype=np.float32)
    return np.sum(g * g)


def np_chain(x):
    return np.sum(np.exp(x) * np.sqrt(np.abs(x)) + x)


def np_euler(m, x0):
    x = x0
    for _ in range(1000):
        x = x + np.float32(0.01) * (m @ x)
    return x


def jx_defect(x):
    g = x.T @ x - jnp.eye(256, dtype=jnp.float32)
    return jnp.sum(g * g)


def jx_chain(x):
    return jnp.sum(jnp.exp(x) * jnp.sqrt(jnp.abs(x)) + x)


def jx_euler(m, x0):
    return jax.lax.fori_loop(0, 1000, lambda _, x: x + jnp.float32(0.01) * (m @ x), x0)


def np_lsqgrad(x, w, y):
    return 2 * x.T @ (x @ w - y)


def np_mlpgrad(x, w, v, y):
    z = x @ w
    h = np.sqrt(z * z + 1)
    r = h @ v - x @ y
    return x.T @ ((2 * r) @ v.T * z / h)


def np_deepgrad(w, x):
    hs, zs = [x], []
    for _ in range(8):
        z = w @ hs[-1]
        zs.append(z)
        hs.append(np.sqrt(z * z + 1))
    g = np.ones_like(x)
    dw = np.zeros_like(w)
    for k in reversed(range(8)):
        dz = g * zs[k] / hs[k + 1]
        dw += np.outer(dz, hs[k])
        g = w.T @ dz
    return dw


def jx_lsq(w, x, y):
    r = x @ w - y
    return jnp.sum(r * r)


def jx_mlp(w, x, v, y):
    z = x @ w
    r = jnp.sqrt(z * z + 1) @ v - x @ y
    return jnp.sum(r * r)


def jx_deep(w, x):
    h = x
    for _ in range(8):
        z = w @ h
        h = jnp.sqrt(z * z + 1)
    return jnp.sum(h)


PROGRAMS = {
    "matmul512": (np_matmul512, lambda a, b: a @ b,
                  [((512, 512), 1, 8), ((512, 512), 2, 8)]),
    "mulVec2048": (np_mulvec2048, lambda a, v: a @ v,
                   [((2048, 2048), 3, 8), ((2048,), 4, 8)]),
    "defect": (np_defect, jx_defect, [((1024, 256), 5, 16)]),
    "chain": (np_chain, jx_chain, [((1000000,), 6, 8)]),
    "euler": (np_euler, jx_euler, [((64, 64), 7, 512), ((64,), 8, 8)]),
    "lsqGrad": (np_lsqgrad, lambda x, w, y: jax.grad(jx_lsq)(w, x, y),
                [((1024, 256), 9, 64), ((256,), 10, 8), ((1024,), 11, 8)]),
    "mlpGrad": (np_mlpgrad, lambda x, w, v, y: jax.grad(jx_mlp)(w, x, v, y),
                [((256, 64), 12, 8), ((64, 64), 13, 64), ((64, 64), 14, 64), ((64, 64), 15, 64)]),
    "deepGrad": (np_deepgrad, lambda w, x: jax.grad(jx_deep)(w, x),
                 [((64, 64), 16, 256), ((64,), 17, 8)]),
}


def measure(run):
    t0 = time.perf_counter()
    result = run()
    first = (time.perf_counter() - t0) * 1e3
    times = []
    while len(times) < MAX_CALLS and (len(times) < MIN_CALLS or sum(times) < BUDGET_S * 1e3):
        t0 = time.perf_counter()
        run()
        times.append((time.perf_counter() - t0) * 1e3)
    return first, statistics.median(times), float(np.sum(np.asarray(result, dtype=np.float64)))


def main():
    print(json.dumps({"impl": "versions", "numpy": np.__version__, "jax": jax.__version__}))
    for name, (np_fn, jx_fn, specs) in PROGRAMS.items():
        args = [data(*s) for s in specs]
        first, median, check = measure(lambda: np_fn(*args))
        print(json.dumps({"bench": name, "impl": "numpy", "first_ms": first,
                          "median_ms": median, "checksum": check}))
        jitted = jax.jit(jx_fn)
        first, median, check = measure(lambda: np.asarray(jitted(*args)))
        print(json.dumps({"bench": name, "impl": "jax", "first_ms": first,
                          "median_ms": median, "checksum": check}))


if __name__ == "__main__":
    main()
