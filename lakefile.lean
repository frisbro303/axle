import Lake
open Lake DSL

package axle where
  leanOptions := #[⟨`autoImplicit, false⟩]

require mathlib from git
  "https://github.com/leanprover-community/mathlib4" @ "4cf60f1d6ade733526e1322acd03a057c662d204"

/-! Axle is one library in layers (see `README.md`): `StableHLO`, `Tensor`, `Semantics`, the
trusted `Trusted`, and `Trace`.

It is one library (not one per layer) because the backend must be precompiled so that `#eval`
can call into PJRT, and Lake cannot precompile one library whose modules a second one re-exports. -/

/-- The OpenXLA commit Axle is built against, the one JAX 0.12.1 is built from: the PJRT C API header
and the CPU plugin both come from it. Like JAX, Axle does not copy XLA into its source; the build
fetches what it needs, pinned by SHA-256. To move to a newer XLA, take the commit of a newer JAX
release, run the Plugins workflow for it, and change this commit, `pjrtCApiSha256`, `pjrtRelease`
and `pjrtCpuPlugins` together. -/
def xlaCommit : String := "97b8433b3ed82b78b742f751d2c7f510e5d78d25"

/-- The SHA-256 of `xla/pjrt/c/pjrt_c_api.h` at `xlaCommit`. -/
def pjrtCApiSha256 : String := "8c54c8e030ea88fcba627dd83286e09edbc65aaa34f7aced36da51a48fe83328"

/-- The release of this repository holding XLA's CPU PJRT plugin, built from `xlaCommit` by the
Plugins workflow (`.github/workflows/plugins.yml`), with a build-provenance attestation. -/
def pjrtRelease : String := "pjrt-cpu-97b8433b3ed8-r3"

/-- The CPU plugin of `pjrtRelease` for each platform: the prefix of Lean's target triple, the
archive, the SHA-256 of the archive, and the library inside it. -/
def pjrtCpuPlugins : List (String × String × String × String) := [
  ("arm64-apple-darwin", "pjrt-cpu_darwin-arm64.tar.gz",
    "a9d1854c1daa8fcbcc09abd7c2c79833e43cdbc9983e6a771dac8d917d28a627", "libpjrt_cpu.dylib"),
  ("x86_64-apple-darwin", "pjrt-cpu_darwin-amd64.tar.gz",
    "2103adfc3eb1b25d459961d0560596220e132c42504eec44314fd153085d3d06", "libpjrt_cpu.dylib"),
  ("x86_64-unknown-linux", "pjrt-cpu_linux-amd64.tar.gz",
    "180d7aaa6506bb6745dfc455308448120b7f01f55b6fad924de59ce1246690c8", "libpjrt_cpu.so"),
  ("aarch64-unknown-linux", "pjrt-cpu_linux-arm64.tar.gz",
    "f631f051092e0a28cd3ee07590c36beb013c1678b83881cb580afa107aa8c42d", "libpjrt_cpu.so")]

/-- The CPU plugin for the platform Lean runs on, if `pjrtRelease` has one. -/
def pjrtCpuPlugin? : Option (String × String × String) :=
  (pjrtCpuPlugins.find? fun (p, _) => System.Platform.target.startsWith p).map (·.2)

/-- The SHA-256 of `file`, from `sha256sum` or, where that is missing (macOS), `shasum`. -/
def sha256 (file : System.FilePath) : LogIO String := do
  let out ← match ← captureProc? { cmd := "sha256sum", args := #[file.toString] } with
    | some out => pure out
    | none => captureProc { cmd := "shasum", args := #["-a", "256", file.toString] }
  return (out.splitOn " ").headD ""

/-- Downloads `url` to `file` and fails, deleting it, unless its SHA-256 is `expected`. -/
def downloadChecked (url : String) (file : System.FilePath) (expected : String) : LogIO Unit := do
  download url file
  let actual ← sha256 file
  unless actual == expected do
    IO.FS.removeFile file
    error s!"{url} has SHA-256 {actual}, expected {expected}"

/-- XLA's `pjrt_c_api.h` at `xlaCommit`, under `.lake/build/include` at its path in XLA, so that the
bridge includes it as `xla/pjrt/c/pjrt_c_api.h`, as XLA and JAX do. -/
target pjrt_c_api.h pkg : System.FilePath := Job.async do
  let file := pkg.buildDir / "include" / "xla" / "pjrt" / "c" / "pjrt_c_api.h"
  let url := s!"https://raw.githubusercontent.com/openxla/xla/{xlaCommit}/xla/pjrt/c/pjrt_c_api.h"
  addPureTrace pjrtCApiSha256 "pjrtCApiSha256"
  buildFileUnlessUpToDate' file (text := true) (downloadChecked url file pjrtCApiSha256)
  return file

/-- Where the CPU plugin for this platform goes, if `pjrtRelease` has one. -/
def pjrtCpuFile? (pkg : Package) : Option System.FilePath :=
  pjrtCpuPlugin?.map fun (_, _, lib) => pkg.buildDir / "pjrt" / pjrtRelease / lib

/-- The CPU plugin for this platform, under `.lake/build/pjrt` (nothing where there is none). The
bridge loads it when `AXLE_PJRT_PLUGIN` names no other plugin. -/
target pjrt_cpu pkg : Unit := Job.async do
  let some (archive, sha, _) := pjrtCpuPlugin? | return
  let some file := pjrtCpuFile? pkg | return
  let dir := file.parent.getD pkg.buildDir
  addPureTrace sha "pjrtCpuSha256"
  buildFileUnlessUpToDate' file do
    let tarball := dir / archive
    downloadChecked
      s!"https://github.com/frisbro303/axle/releases/download/{pjrtRelease}/{archive}"
      tarball sha
    untar tarball dir
    IO.FS.removeFile tarball

/-- The JAX release whose XLA commit is `xlaCommit`. -/
def jaxRelease : String := "0.12.1"

/-- JAX's CUDA 12 PJRT plugin for each platform JAX publishes it for, from the `jax-cuda12-pjrt`
wheel of `jaxRelease`: the prefix of Lean's target triple, the wheel, and its SHA-256. -/
def pjrtCudaWheels : List (String × String × String) := [
  ("x86_64-unknown-linux",
    "https://files.pythonhosted.org/packages/98/be/73f5d45091fdd9ac3906411391d9d969e2b9c590128ac15bdc5e7bfa4041/jax_cuda12_pjrt-0.12.1-py3-none-manylinux_2_27_x86_64.whl",
    "37e8f85c75dff29d5626e4a3a57124e2afdb641f79111fc4e462ecf66bbd1342"),
  ("aarch64-unknown-linux",
    "https://files.pythonhosted.org/packages/82/8c/f4d1018969adccd24184daa8e39918a52c695f67620b1f4700941c9d2cdc/jax_cuda12_pjrt-0.12.1-py3-none-manylinux_2_27_aarch64.whl",
    "f32808c366a2e7bab7c7b0a4b0898dadd5a7affe42431a3726a72be5c00e5462")]

/-- JAX's CUDA plugin, for running on an NVIDIA GPU with CUDA 12, built only on request
(`lake build pjrt_cuda`): the plugin of the `jax-cuda12-pjrt` wheel, checked by its SHA-256, under
`.lake/build/pjrt/cuda-<jaxRelease>`. Setting `AXLE_PJRT_PLUGIN` to it runs functions on the GPU. -/
target pjrt_cuda pkg : System.FilePath := Job.async do
  let some (_, url, sha) := pjrtCudaWheels.find? fun (p, _) => System.Platform.target.startsWith p
    | error "JAX publishes its CUDA plugin for Linux on x86-64 and ARM64 only"
  let dir := pkg.buildDir / "pjrt" / s!"cuda-{jaxRelease}"
  let file := dir / "xla_cuda_plugin.so"
  addPureTrace sha "pjrtCudaSha256"
  buildFileUnlessUpToDate' file do
    IO.FS.createDirAll dir
    let wheel := dir / "jax_cuda12_pjrt.whl"
    downloadChecked url wheel sha
    proc { cmd := "unzip", args := #["-o", "-j", wheel.toString,
      "jax_plugins/xla_cuda12/xla_cuda_plugin.so", "-d", dir.toString] }
    IO.FS.removeFile wheel
  return file

/-- The C bridge, compiled against the fetched header, with the path of the CPU plugin built in. It
must compile without warnings. With `AXLE_SANITIZE` set, it is built with AddressSanitizer and
UndefinedBehaviorSanitizer, which CI uses to check the bridge's memory handling. -/
target axle_pjrt.o pkg : System.FilePath := do
  let oFile := pkg.buildDir / "Trusted" / "axle_pjrt.o"
  let headerJob ← pjrt_c_api.h.fetch
  let pluginJob ← pjrt_cpu.fetch
  let srcJob ← inputTextFile <| pkg.dir / "Axle" / "Trusted" / "Runtime" / "axle_pjrt.c"
  let srcJob := (srcJob.zipWith (fun src _ => src) headerJob).zipWith (fun src _ => src) pluginJob
  let weakArgs := #["-I", (← getLeanIncludeDir).toString, "-I", (pkg.buildDir / "include").toString]
  let define := (pjrtCpuFile? pkg).toArray.map fun p => s!"-DAXLE_PJRT_DEFAULT_PLUGIN=\"{p}\""
  let strict := #["-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-parameter"]
  let sanitize := if (← IO.getEnv "AXLE_SANITIZE").isSome then
    #["-fsanitize=address,undefined", "-fno-sanitize-recover=undefined", "-fno-omit-frame-pointer", "-g"]
  else #[]
  buildO oFile srcJob weakArgs (#["-fPIC", "-D_POSIX_C_SOURCE=200809L"] ++ strict ++ sanitize ++ define) "cc"

extern_lib libaxle_pjrt pkg := do
  let o ← axle_pjrt.o.fetch
  buildStaticLib (pkg.staticLibDir / nameToStaticLib "axle_pjrt") #[o]

/-- The library: `import Axle` for the user-facing API. -/
@[default_target]
lean_lib Axle where
  globs := #[.andSubmodules `Axle]
  precompileModules := true

/-- Benchmarks of programs run with `jit` (`lake exe axle-bench`), for the documentation's page on
performance. -/
lean_exe «axle-bench» where
  root := `Bench.Main

lean_exe «axle-overhead» where
  root := `Bench.Overhead

/-- The library's sources, which the source checks read (`Tests/Hygiene.lean`,
`Tests/Comments.lean`) and the trust checks measure (`Tests/Trust.lean`). Lake tracks only what Lean
imports, so the tests need these directories, to be run again when any file in them changes, such as
the C bridge. -/
input_dir axleSources where
  path := "Axle"
  text := true

/-- The tests' sources, which the source checks read. -/
input_dir testSources where
  path := "Tests"
  text := true

/-- The benchmarks' sources, which the source checks read. -/
input_dir benchSources where
  path := "Bench"
  text := true

/-- Golden tests of the printed StableHLO, runs on XLA, and the trust checks (`lake build Tests`). -/
lean_lib Tests where
  globs := #[.submodules `Tests]
  needs := #[axleSources, testSources, benchSources]

