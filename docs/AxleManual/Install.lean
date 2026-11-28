import VersoManual

open Verso.Genre Manual

#doc (Manual) "Installation" =>

%%%
tag := "installation"
%%%

Axle is a Lean library, so installing it means adding it to a Lake project. Like JAX, it comes
with everything it needs to run programs on the CPU: the first build fetches XLA's CPU backend, and
running a program needs no setup.

# Requirements

Axle uses the Lean toolchain `leanprover/lean4:v4.36.0-rc2` and a pinned version of Mathlib, both
fixed in its `lean-toolchain` and `lakefile.lean`. A project that uses Axle must use the same
toolchain. Building Mathlib from source takes a while, and `lake exe cache get` downloads it
prebuilt instead.

The first build also needs network access, `curl`, `tar`, `sha256sum` or (on macOS) `shasum`, and
the system C compiler `cc`, because it fetches two things from one pinned XLA commit (`xlaCommit`
in Axle's `lakefile.lean`) and checks each against a pinned SHA-256:

* XLA's header for the PJRT C API, `xla/pjrt/c/pjrt_c_api.h`, which Axle's small C bridge is
  compiled against. Like JAX, Axle does not copy it into its source.
* XLA's CPU plugin for your platform, prebuilt by [zml/pjrt-artifacts](https://github.com/zml/pjrt-artifacts)
  (about 50 MB to download). There are plugins for macOS on Apple silicon and Intel, and Linux on
  x86-64 and ARM64.

Both go under `.lake/build`. If either differs from the pinned version, the build stops and says
so.

# Adding Axle to a project

Add Axle as a dependency in your project's `lakefile.lean`, either from its git repository or from
a local checkout:

```
require axle from "../axle"
```

Then `import Axle` gives the whole library, including Mathlib.

# Running on other hardware

Axle runs programs through PJRT, XLA's interface to hardware. A PJRT plugin is a shared library
that exports the standard entry point `GetPjrtApi`. By default Axle loads the CPU plugin it
fetched. To use another, such as a GPU plugin or Apple's Metal plugin, name it in the environment
variable `AXLE_PJRT_PLUGIN`:

```
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_gpu_plugin.so
```

Axle is compiled against the PJRT C API of the pinned XLA commit. PJRT keeps that API compatible
across minor versions, since every argument structure carries its own size, so a plugin built from
a nearby XLA works. The CPU plugin runs every operation; another plugin may not support every
StableHLO operation Axle emits. On a platform without a prebuilt CPU plugin, everything except
running programs still works until you set `AXLE_PJRT_PLUGIN`: you can write programs, print their
StableHLO, prove theorems about them, and build this manual.

# Checking the installation

Building the tests checks an installation:

```
lake build Tests
```

It builds the library and its checks, including the architecture check and a check that no Lean
file has a plain comment. Four of them matter most here. `Tests.Ops` prints the StableHLO of every
operation, of programs, loops and shared values, and fails if the text differs from what is
expected. `Tests.Run` runs those programs on XLA, in `f32` and `f64`, and checks their results.
`Tests.Meaning` proves what they compute, and checks that the compiler's correctness theorem uses
only Lean's standard axioms. `Tests.Trust` fails if any file outside `Axle/Trusted/` contains
`sorry`, `axiom` or another way out of Lean's logic.

If running a program reports `could not load PJRT plugin`, check the path it names: either
`AXLE_PJRT_PLUGIN`, or the CPU plugin under `.lake/build/pjrt`, which `lake build` fetches again if
it is missing.
