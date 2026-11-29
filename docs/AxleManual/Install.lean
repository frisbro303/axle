import VersoManual

open Verso.Genre Manual

#doc (Manual) "Installation" =>

%%%
tag := "installation"
number := false
%%%

Add Axle to your project's `lakefile.lean`:

```
require axle from git "https://github.com/frisbro303/axle" @ "main"
```

Your project must use Axle's Lean toolchain, the one in Axle's `lean-toolchain`. Then
`lake exe cache get` downloads Mathlib prebuilt, and `lake build` builds the rest. `import Axle`
gives you the whole library, including Mathlib.

The first build also fetches XLA's CPU plugin for your platform and the header the C bridge is
compiled against, both checked against pinned SHA-256s. Axle builds the plugin from XLA's source
for macOS on Apple silicon and Linux on x86-64 and ARM64; elsewhere, set `AXLE_PJRT_PLUGIN` to a
PJRT plugin of your own. It needs network access,
`curl`, `tar`, `sha256sum` or `shasum`, and a C compiler. After that, programs run on the CPU with
no setup.

To run on a GPU or other hardware, point `AXLE_PJRT_PLUGIN` at that hardware's PJRT plugin:

```
export AXLE_PJRT_PLUGIN=/path/to/pjrt_c_api_gpu_plugin.so
```

To check an installation, run Axle's own tests from a clone of its repository: `lake build Tests`.
