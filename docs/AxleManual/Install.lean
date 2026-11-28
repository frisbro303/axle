import VersoManual

open Verso.Genre Manual

#doc (Manual) "Installation" =>

%%%
tag := "installation"
%%%

Axle is a Lean library, so installing it means adding it to a Lake project. To run programs, it
also needs a PJRT plugin: the shared library through which XLA targets a particular kind of
hardware.

# Requirements

Axle uses the Lean toolchain `leanprover/lean4:v4.36.0-rc2` and a pinned version of Mathlib, both
fixed in its `lean-toolchain` and `lakefile.lean`. A project that uses Axle must use the same
toolchain. Building Mathlib from source takes a while, and `lake exe cache get` downloads it
prebuilt instead.

# Adding Axle to a project

Add Axle as a dependency in your project's `lakefile.lean`, either from its git repository or from
a local checkout:

```
require axle from "../axle"
```

Then `import Axle` gives the whole library, including Mathlib. Once it exists, `axle%` will be
part of it.

# Connecting to XLA

Axle runs programs through PJRT, XLA's interface to hardware. A PJRT plugin is a shared library
that exports the standard entry point `GetPjrtApi`. Axle loads the one named by the environment
variable `AXLE_PJRT_PLUGIN`:

```
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_cpu_plugin.so
```

XLA's CPU plugin runs every operation. GPU plugins and Apple's Metal plugin work the same way,
though a plugin may not support every StableHLO operation Axle emits. Without a plugin,
everything except running programs still works: you can write definitions, prove theorems about
them, and build this manual.

# Checking the installation

Building the tests checks an installation, and needs no plugin:

```
lake build Tests
```

It builds the library and its checks, including the architecture check and a check that no Lean
file has a plain comment. Two of them matter most here. `Tests.Ops` prints the StableHLO of every operation,
of a program and of a loop, and fails if the text differs from what is expected. `Tests.Trust`
fails if any file outside `Axle/Trusted/` contains `sorry`, `axiom` or another way out of Lean's
logic.

To check the plugin, run a program. If it reports
`could not load PJRT plugin`, check that `AXLE_PJRT_PLUGIN` is set in the shell that runs Lean
and that it names a PJRT plugin.
