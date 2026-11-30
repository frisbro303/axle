#import "@local/tdg:0.1.0": *
#show: docs.doc.with("install", title: "Installation", order: 2,
  description: "Adding Axle to a Lean project.")

Add Axle to your `lakefile.lean`.

```
require axle from git "https://github.com/frisbro303/axle" @ "main"
```

Use the Lean toolchain in Axle's `lean-toolchain`. `lake exe cache get` downloads Mathlib prebuilt,
then `lake build` builds the rest. `import Axle` imports everything, Mathlib included.

The first build fetches XLA's CPU plugin and the PJRT header, both checked against pinned SHA-256s.
The plugin is built from the XLA commit JAX 0.12.1 uses, by Axle's Plugins workflow, for macOS on
Apple silicon and Linux on x86-64 and ARM64. On x86-64 it needs AVX2 and FMA, as JAX does. The build
needs network access once, `curl`, `tar`, `sha256sum` or `shasum`, and a C compiler.

For other hardware, point `AXLE_PJRT_PLUGIN` at its PJRT plugin.

```
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_gpu_plugin.so
```
