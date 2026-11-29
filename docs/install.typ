#import "@local/tdg:0.1.0": *
#show: docs.doc.with("install", title: "Installation", order: 2,
  description: "Adding Axle to a Lean project, and the XLA plugin it fetches.")

Add Axle to your project's `lakefile.lean`:

```
require axle from git "https://github.com/frisbro303/axle" @ "main"
```

Your project must use Axle's Lean toolchain, the one in Axle's `lean-toolchain`. Then
`lake exe cache get` downloads Mathlib prebuilt, and `lake build` builds the rest. `import Axle`
gives you the whole library, including Mathlib.

= The XLA plugin

The first build also fetches XLA's CPU plugin for your platform and the C header Axle's runtime is
compiled against, both checked against pinned SHA-256s. The plugin is built from XLA's source, at
the commit JAX 0.12.1 uses, by Axle's own Plugins workflow, for macOS on Apple silicon and Linux on
x86-64 and ARM64. On x86-64 it is compiled, as JAX is, for CPUs with AVX2 and FMA: Intel's since
2013 and AMD's since 2015. The build needs network access once, `curl`, `tar`, `sha256sum` or
`shasum`, and a C compiler. After that, functions run on the CPU with no setup.

To run elsewhere, or on a GPU or other hardware, point `AXLE_PJRT_PLUGIN` at that hardware's PJRT
plugin:

```
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_gpu_plugin.so
```

= Checking an installation

From a clone of Axle's repository, `lake build Tests` builds Axle and runs its tests, including
functions on XLA.
