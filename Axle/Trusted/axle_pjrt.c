// Axle ⇄ OpenXLA bridge: compile and run StableHLO via a PJRT plugin.
// Axle computes in f32 or f64. Buffers cross as raw little-endian bytes, exactly Lean's `Float32`
// or `Float`: nothing is converted, so no rounding happens outside the program.
//
// Compiled executables are cached by module text, so a `jit`ted function compiles once and every
// later call only uploads, executes and downloads. Every PJRT buffer, event and error is freed.
#include <lean/lean.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "xla/pjrt/c/pjrt_c_api.h"

static const PJRT_Api *api = NULL;
static PJRT_Client *client = NULL;
static PJRT_Device *device = NULL;

// The message of the last failed PJRT call, for error reporting.
static char last_error[1024];

// Records and frees `err`; returns whether there was an error.
static int failed(PJRT_Error *err) {
  if (!err) return 0;
  PJRT_Error_Message_Args ma = {.struct_size = PJRT_Error_Message_Args_STRUCT_SIZE, .error = err};
  api->PJRT_Error_Message(&ma);
  size_t n = ma.message_size < sizeof last_error - 1 ? ma.message_size : sizeof last_error - 1;
  memcpy(last_error, ma.message, n);
  last_error[n] = 0;
  PJRT_Error_Destroy_Args da = {.struct_size = PJRT_Error_Destroy_Args_STRUCT_SIZE, .error = err};
  api->PJRT_Error_Destroy(&da);
  return 1;
}

static void destroy_event(PJRT_Event *ev) {
  if (!ev) return;
  PJRT_Event_Destroy_Args da = {.struct_size = PJRT_Event_Destroy_Args_STRUCT_SIZE, .event = ev};
  failed(api->PJRT_Event_Destroy(&da));
}

// Waits for `ev` (if any) and frees it; returns whether waiting failed.
static int await_event(PJRT_Event *ev) {
  if (!ev) return 0;
  PJRT_Event_Await_Args aw = {.struct_size = PJRT_Event_Await_Args_STRUCT_SIZE, .event = ev};
  int bad = failed(api->PJRT_Event_Await(&aw));
  destroy_event(ev);
  return bad;
}

static void destroy_buffer(PJRT_Buffer *buf) {
  if (!buf) return;
  PJRT_Buffer_Destroy_Args da = {.struct_size = PJRT_Buffer_Destroy_Args_STRUCT_SIZE, .buffer = buf};
  failed(api->PJRT_Buffer_Destroy(&da));
}

static int load_plugin(const char *path) {
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) return 1;
  const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(lib, "GetPjrtApi");
  if (!get) return 2;
  api = get();
  PJRT_Plugin_Initialize_Args init = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  if (failed(api->PJRT_Plugin_Initialize(&init))) return 3;
  PJRT_Client_Create_Args cc = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE};
  if (failed(api->PJRT_Client_Create(&cc))) return 4;
  client = cc.client;
  PJRT_Client_AddressableDevices_Args da = {.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
    .client = client};
  if (failed(api->PJRT_Client_AddressableDevices(&da)) || da.num_addressable_devices == 0) return 5;
  device = da.addressable_devices[0];
  return 0;
}

// A serialized `xla.CompileOptionsProto` with
//   executable_build_options (field 3) { num_replicas (field 4): 1, num_partitions (field 5): 1 }.
// Empty options leave num_replicas at 0, which makes XLA abort ("Check failed: replica_count > 0").
static const char compile_options[] = {0x1a, 0x04, 0x20, 0x01, 0x28, 0x01};

static PJRT_LoadedExecutable *compile(const char *code, size_t len) {
  PJRT_Program prog = {.struct_size = PJRT_Program_STRUCT_SIZE,
    .code = (char *)code, .code_size = len, .format = "mlir", .format_size = 4};
  PJRT_Client_Compile_Args ca = {.struct_size = PJRT_Client_Compile_Args_STRUCT_SIZE,
    .client = client, .program = &prog,
    .compile_options = compile_options, .compile_options_size = sizeof compile_options};
  if (failed(api->PJRT_Client_Compile(&ca))) return NULL;
  return ca.executable;
}

// Executables by module text. Entries live for the whole process, like `jit`ted functions.
typedef struct cache_entry {
  uint64_t hash;
  size_t len;
  char *code;
  PJRT_LoadedExecutable *exe;
  struct cache_entry *next;
} cache_entry;

#define CACHE_BUCKETS 256
static cache_entry *cache[CACHE_BUCKETS];

static uint64_t fnv1a(const char *s, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; i++) { h ^= (unsigned char)s[i]; h *= 1099511628211ULL; }
  return h;
}

static PJRT_LoadedExecutable *compile_cached(const char *code, size_t len) {
  uint64_t h = fnv1a(code, len);
  cache_entry **bucket = &cache[h % CACHE_BUCKETS];
  for (cache_entry *e = *bucket; e; e = e->next)
    if (e->hash == h && e->len == len && memcmp(e->code, code, len) == 0) return e->exe;
  PJRT_LoadedExecutable *exe = compile(code, len);
  if (!exe) return NULL;
  cache_entry *e = malloc(sizeof *e);
  e->hash = h; e->len = len; e->code = malloc(len); memcpy(e->code, code, len);
  e->exe = exe; e->next = *bucket; *bucket = e;
  return exe;
}

static PJRT_Buffer *upload(const void *data, PJRT_Buffer_Type type, const int64_t *dims, size_t ndims) {
  PJRT_Client_BufferFromHostBuffer_Args ba = {.struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
    .client = client, .data = data, .type = type, .dims = dims, .num_dims = ndims,
    .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableOnlyDuringCall, .device = device};
  if (failed(api->PJRT_Client_BufferFromHostBuffer(&ba))) return NULL;
  // With `kImmutableOnlyDuringCall` the host data is already copied; the event only needs freeing.
  if (await_event(ba.done_with_host_buffer)) { destroy_buffer(ba.buffer); return NULL; }
  return ba.buffer;
}

// Runs `exe` on `args`, writing its `nout` results to `outs`; returns whether it failed.
static int execute(PJRT_LoadedExecutable *exe, PJRT_Buffer **args, size_t nargs,
    PJRT_Buffer **outs, size_t nout) {
  PJRT_ExecuteOptions opts = {.struct_size = PJRT_ExecuteOptions_STRUCT_SIZE};
  for (size_t i = 0; i < nout; i++) outs[i] = NULL;
  PJRT_Event *done = NULL;
  PJRT_LoadedExecutable_Execute_Args ea = {.struct_size = PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE,
    .executable = exe, .options = &opts, .argument_lists = (PJRT_Buffer *const *const *)&args,
    .num_devices = 1, .num_args = nargs, .output_lists = &outs, .device_complete_events = &done};
  if (failed(api->PJRT_LoadedExecutable_Execute(&ea))) return 1;
  if (await_event(done)) { for (size_t i = 0; i < nout; i++) destroy_buffer(outs[i]); return 1; }
  return 0;
}

static int download(PJRT_Buffer *buf, void *dst, size_t bytes) {
  PJRT_Buffer_ToHostBuffer_Args ta = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
    .src = buf, .dst = dst, .dst_size = bytes};
  if (failed(api->PJRT_Buffer_ToHostBuffer(&ta))) return 1;
  return await_event(ta.event);
}

static lean_obj_res io_err(const char *what) {
  char msg[2200];
  snprintf(msg, sizeof msg, "axle: %s%s%s", what, last_error[0] ? ": " : "", last_error);
  last_error[0] = 0;
  return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

// The plugin named by `AXLE_PJRT_PLUGIN`, or else the CPU plugin the build fetched (its path is
// built in as `AXLE_PJRT_DEFAULT_PLUGIN`; there is none on platforms without a prebuilt plugin).
static int ensure_loaded(lean_obj_res *err) {
  if (api) return 1;
  const char *path = getenv("AXLE_PJRT_PLUGIN");
  if (path && !*path) path = NULL;
#ifdef AXLE_PJRT_DEFAULT_PLUGIN
  if (!path) path = AXLE_PJRT_DEFAULT_PLUGIN;
#endif
  if (!path) {
    *err = io_err("no PJRT plugin for this platform (set AXLE_PJRT_PLUGIN to one)");
    return 0;
  }
  int rc = load_plugin(path);
  if (rc) {
    static const char *steps[] = {"", "dlopen", "GetPjrtApi missing", "plugin initialize",
                                  "client create", "no devices"};
    char what[1024];
    snprintf(what, sizeof what, "could not load PJRT plugin %s (%s%s%s)", path, steps[rc],
             rc == 1 ? ": " : "", rc == 1 ? dlerror() : "");
    *err = io_err(what);
    return 0;
  }
  return 1;
}

/* ---- Host tensors: fast element access and bulk conversion. ---- */

LEAN_EXPORT float axle_f32_get(b_lean_obj_arg bytes, size_t i) {
  float x;
  memcpy(&x, lean_sarray_cptr(bytes) + 4 * i, 4);
  return x;
}

LEAN_EXPORT double axle_f64_get(b_lean_obj_arg bytes, size_t i) {
  double x;
  memcpy(&x, lean_sarray_cptr(bytes) + 8 * i, 8);
  return x;
}

/* f32 bytes to a Lean `FloatArray` (f64, exact). */
LEAN_EXPORT lean_obj_res axle_f32_to_floatarray(b_lean_obj_arg bytes) {
  size_t n = lean_sarray_size(bytes) / 4;
  lean_object *arr = lean_alloc_sarray(sizeof(double), n, n);
  const uint8_t *src = lean_sarray_cptr(bytes);
  double *dst = lean_float_array_cptr(arr);
  for (size_t i = 0; i < n; i++) { float x; memcpy(&x, src + 4 * i, 4); dst[i] = x; }
  return arr;
}

/* A Lean `FloatArray` to f32 bytes (each entry rounded to nearest f32). */
LEAN_EXPORT lean_obj_res axle_floatarray_to_f32(b_lean_obj_arg a) {
  size_t n = lean_sarray_size(a);
  lean_object *arr = lean_alloc_sarray(1, 4 * n, 4 * n);
  const double *src = lean_float_array_cptr(a);
  uint8_t *dst = lean_sarray_cptr(arr);
  for (size_t i = 0; i < n; i++) { float x = (float)src[i]; memcpy(dst + 4 * i, &x, 4); }
  return arr;
}

/* Run a (cached) StableHLO program. `ins`: row-major bytes of each input; `shapes`: each
   input's dimensions; `outSizes`: the number of entries of each result; `elem`: the float type
   (0 for f32, 1 for f64). Returns each result's bytes. */
LEAN_EXPORT lean_obj_res axle_pjrt_run(b_lean_obj_arg code, b_lean_obj_arg ins, b_lean_obj_arg shapes,
    b_lean_obj_arg out_sizes, uint8_t elem, lean_obj_arg world) {
  PJRT_Buffer_Type type = elem == 1 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32;
  size_t esize = elem == 1 ? sizeof(double) : sizeof(float);
  lean_obj_res err;
  if (!ensure_loaded(&err)) return err;
  PJRT_LoadedExecutable *exe = compile_cached(lean_string_cstr(code), lean_string_size(code) - 1);
  if (!exe) return io_err("StableHLO compilation failed");
  size_t n = lean_array_size(ins), nout = lean_array_size(out_sizes);
  PJRT_Buffer **bufs = calloc(n ? n : 1, sizeof(PJRT_Buffer *));
  PJRT_Buffer **outs = calloc(nout ? nout : 1, sizeof(PJRT_Buffer *));
  int ok = 1;
  for (size_t a = 0; a < n && ok; a++) {
    lean_object *shape = lean_array_get_core(shapes, a);
    size_t nd = lean_array_size(shape);
    if (nd > 16) { ok = 0; break; }
    int64_t dims[16];
    for (size_t d = 0; d < nd && d < 16; d++) dims[d] = (int64_t)lean_unbox_usize(lean_array_get_core(shape, d));
    bufs[a] = upload(lean_sarray_cptr(lean_array_get_core(ins, a)), type, dims, nd);
    ok = bufs[a] != NULL;
  }
  int bad = ok ? execute(exe, bufs, n, outs, nout) : 1;
  for (size_t a = 0; a < n; a++) destroy_buffer(bufs[a]);
  free(bufs);
  if (!ok) { free(outs); return io_err("could not upload input"); }
  if (bad) { free(outs); return io_err("execution failed"); }
  lean_object *res = lean_alloc_array(nout, nout);
  for (size_t i = 0; i < nout; i++) {
    size_t bytes = lean_unbox_usize(lean_array_get_core(out_sizes, i)) * esize;
    lean_object *arr = lean_alloc_sarray(1, bytes, bytes);
    if (download(outs[i], lean_sarray_cptr(arr), bytes)) bad = 1;
    destroy_buffer(outs[i]);
    lean_array_set_core(res, i, arr);
  }
  free(outs);
  if (bad) { lean_dec(res); return io_err("could not read result"); }
  return lean_io_result_mk_ok(res);
}
