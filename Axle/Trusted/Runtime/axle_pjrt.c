#include <lean/lean.h>
#include <dlfcn.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "xla/pjrt/c/pjrt_c_api.h"

static const PJRT_Api *api = NULL;
static PJRT_Client *client = NULL;
static PJRT_Device *device = NULL;
static int host_readable = 0;
static pthread_mutex_t global_lock = PTHREAD_MUTEX_INITIALIZER;

static char last_error[1024];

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

static int plugin_major, plugin_minor;

static int load_plugin(const char *path) {
  void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!lib) return 1;
  const PJRT_Api *(*get)(void) = (const PJRT_Api *(*)(void))dlsym(lib, "GetPjrtApi");
  if (!get) return 2;
  api = get();
  plugin_major = api->pjrt_api_version.major_version;
  plugin_minor = api->pjrt_api_version.minor_version;
  if (plugin_major != PJRT_API_MAJOR || plugin_minor < PJRT_API_MINOR) return 6;
  PJRT_Plugin_Initialize_Args init = {.struct_size = PJRT_Plugin_Initialize_Args_STRUCT_SIZE};
  if (failed(api->PJRT_Plugin_Initialize(&init))) return 3;
  PJRT_Client_Create_Args cc = {.struct_size = PJRT_Client_Create_Args_STRUCT_SIZE};
  if (failed(api->PJRT_Client_Create(&cc))) return 4;
  client = cc.client;
  PJRT_Client_AddressableDevices_Args da = {.struct_size = PJRT_Client_AddressableDevices_Args_STRUCT_SIZE,
    .client = client};
  if (failed(api->PJRT_Client_AddressableDevices(&da)) || da.num_addressable_devices == 0) return 5;
  device = da.addressable_devices[0];
  PJRT_Client_PlatformName_Args pn = {.struct_size = PJRT_Client_PlatformName_Args_STRUCT_SIZE,
    .client = client};
  if (!failed(api->PJRT_Client_PlatformName(&pn)))
    host_readable = pn.platform_name_size == 3 && memcmp(pn.platform_name, "cpu", 3) == 0;
  return 0;
}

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

#define RECENT 32
static lean_object *recent_code[RECENT];
static PJRT_LoadedExecutable *recent_exe[RECENT];
static size_t recent_next = 0;

static PJRT_LoadedExecutable *executable_for(b_lean_obj_arg code) {
  for (size_t i = 0; i < RECENT; i++)
    if (recent_code[i] == code) return recent_exe[i];
  PJRT_LoadedExecutable *exe = compile_cached(lean_string_cstr(code), lean_string_size(code) - 1);
  if (!exe) return NULL;
  size_t slot = recent_next++ % RECENT;
  if (recent_code[slot]) lean_dec(recent_code[slot]);
  lean_inc(code);
  recent_code[slot] = code;
  recent_exe[slot] = exe;
  return exe;
}

typedef struct {
  void *host;
  const void *view;
  size_t bytes;
  int64_t dims[16];
  size_t ndims;
  uint8_t elem;
  PJRT_Buffer *dev;
  PJRT_Event *host_done;
  pthread_mutex_t lock;
} axle_buf;

static void buf_finalize(void *p) {
  axle_buf *b = (axle_buf *)p;
  if (b->dev) destroy_buffer(b->dev);
  if (b->host_done) await_event(b->host_done);
  free(b->host);
  pthread_mutex_destroy(&b->lock);
  free(b);
}

static void buf_foreach(void *p, b_lean_obj_arg f) {
  (void)p;
  (void)f;
}

static lean_external_class *buf_class = NULL;

static lean_object *buf_box(axle_buf *b) {
  if (!buf_class) buf_class = lean_register_external_class(buf_finalize, buf_foreach);
  return lean_alloc_external(buf_class, b);
}

static axle_buf *buf_new(const int64_t *dims, size_t ndims, uint8_t elem) {
  axle_buf *b = calloc(1, sizeof *b);
  size_t n = 1;
  for (size_t d = 0; d < ndims && d < 16; d++) { b->dims[d] = dims[d]; n *= (size_t)dims[d]; }
  b->ndims = ndims;
  b->elem = elem;
  b->bytes = n * (elem == 1 ? sizeof(double) : sizeof(float));
  pthread_mutex_init(&b->lock, NULL);
  return b;
}

static PJRT_Buffer_Type buf_type(uint8_t elem) {
  return elem == 1 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_F32;
}

static const void *buf_view(axle_buf *b) {
  pthread_mutex_lock(&b->lock);
  if (!b->view && b->dev) {
    if (host_readable) {
      PJRT_Buffer_UnsafePointer_Args up = {.struct_size = PJRT_Buffer_UnsafePointer_Args_STRUCT_SIZE,
        .buffer = b->dev};
      if (!failed(api->PJRT_Buffer_UnsafePointer(&up))) b->view = (const void *)up.buffer_pointer;
    }
    if (!b->view && posix_memalign(&b->host, 64, b->bytes ? b->bytes : 64) == 0) {
      PJRT_Buffer_ToHostBuffer_Args ta = {.struct_size = PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE,
        .src = b->dev, .dst = b->host, .dst_size = b->bytes};
      if (!failed(api->PJRT_Buffer_ToHostBuffer(&ta)) && !await_event(ta.event)) b->view = b->host;
    }
  }
  const void *v = b->view;
  pthread_mutex_unlock(&b->lock);
  return v;
}

static PJRT_Buffer *buf_device(axle_buf *b) {
  pthread_mutex_lock(&b->lock);
  if (!b->dev && b->view) {
    PJRT_Client_BufferFromHostBuffer_Args ba = {
      .struct_size = PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE,
      .client = client, .data = b->view, .type = buf_type(b->elem), .dims = b->dims,
      .num_dims = b->ndims, .host_buffer_semantics = PJRT_HostBufferSemantics_kImmutableZeroCopy,
      .device = device};
    if (!failed(api->PJRT_Client_BufferFromHostBuffer(&ba))) {
      b->dev = ba.buffer;
      b->host_done = ba.done_with_host_buffer;
    }
  }
  PJRT_Buffer *d = b->dev;
  pthread_mutex_unlock(&b->lock);
  return d;
}

static lean_obj_res io_err(const char *what) {
  char msg[2200];
  snprintf(msg, sizeof msg, "axle: %s%s%s", what, last_error[0] ? ": " : "", last_error);
  last_error[0] = 0;
  return lean_io_result_mk_error(lean_mk_io_user_error(lean_mk_string(msg)));
}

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
                                  "client create", "no devices", "PJRT C API version"};
    char what[1024];
    if (rc == 6)
      snprintf(what, sizeof what,
               "could not load PJRT plugin %s: it implements the PJRT C API %d.%d, and Axle needs "
               "%d.%d or a later %d.x, the version of the header it was built against",
               path, plugin_major, plugin_minor, PJRT_API_MAJOR, PJRT_API_MINOR, PJRT_API_MAJOR);
    else
      snprintf(what, sizeof what, "could not load PJRT plugin %s (%s%s%s)", path, steps[rc],
               rc == 1 ? ": " : "", rc == 1 ? dlerror() : "");
    api = NULL;
    *err = io_err(what);
    return 0;
  }
  return 1;
}

LEAN_EXPORT lean_obj_res axle_buffer_of_bytes(b_lean_obj_arg bytes, b_lean_obj_arg dims, uint8_t elem) {
  size_t nd = lean_array_size(dims);
  int64_t d[16];
  for (size_t i = 0; i < nd && i < 16; i++) d[i] = (int64_t)lean_unbox_usize(lean_array_get_core(dims, i));
  axle_buf *b = buf_new(d, nd < 16 ? nd : 16, elem);
  size_t have = lean_sarray_size(bytes);
  if (posix_memalign(&b->host, 64, b->bytes ? b->bytes : 64) != 0) b->host = NULL;
  if (b->host) {
    memset(b->host, 0, b->bytes);
    memcpy(b->host, lean_sarray_cptr(bytes), have < b->bytes ? have : b->bytes);
    b->view = b->host;
  }
  return buf_box(b);
}

LEAN_EXPORT float axle_buffer_f32_get(b_lean_obj_arg buf, size_t i) {
  axle_buf *b = (axle_buf *)lean_get_external_data(buf);
  const void *v = buf_view(b);
  if (!v || 4 * i + 4 > b->bytes) return NAN;
  float x;
  memcpy(&x, (const char *)v + 4 * i, 4);
  return x;
}

LEAN_EXPORT double axle_buffer_f64_get(b_lean_obj_arg buf, size_t i) {
  axle_buf *b = (axle_buf *)lean_get_external_data(buf);
  const void *v = buf_view(b);
  if (!v || 8 * i + 8 > b->bytes) return NAN;
  double x;
  memcpy(&x, (const char *)v + 8 * i, 8);
  return x;
}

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

LEAN_EXPORT lean_obj_res axle_pjrt_run(b_lean_obj_arg code, b_lean_obj_arg ins, size_t nout,
    uint8_t elem, lean_obj_arg world) {
  (void)world;
  pthread_mutex_lock(&global_lock);
  lean_obj_res err;
  if (!ensure_loaded(&err)) { pthread_mutex_unlock(&global_lock); return err; }
  PJRT_LoadedExecutable *exe = executable_for(code);
  if (!exe) { pthread_mutex_unlock(&global_lock); return io_err("StableHLO compilation failed"); }
  size_t n = lean_array_size(ins);
  PJRT_Buffer **args = calloc(n ? n : 1, sizeof(PJRT_Buffer *));
  PJRT_Buffer **outs = calloc(nout ? nout : 1, sizeof(PJRT_Buffer *));
  int ok = 1;
  for (size_t a = 0; a < n && ok; a++) {
    args[a] = buf_device((axle_buf *)lean_get_external_data(lean_array_get_core(ins, a)));
    ok = args[a] != NULL;
  }
  int bad = ok ? execute(exe, args, n, outs, nout) : 1;
  free(args);
  if (!ok) { free(outs); pthread_mutex_unlock(&global_lock); return io_err("could not pass an input to the device"); }
  if (bad) { free(outs); pthread_mutex_unlock(&global_lock); return io_err("execution failed"); }
  lean_object *res = lean_alloc_array(nout, nout);
  for (size_t i = 0; i < nout; i++) {
    PJRT_Buffer_Dimensions_Args da = {.struct_size = PJRT_Buffer_Dimensions_Args_STRUCT_SIZE,
      .buffer = outs[i]};
    int64_t none[1] = {0};
    const int64_t *dims = failed(api->PJRT_Buffer_Dimensions(&da)) ? none : da.dims;
    axle_buf *b = buf_new(dims, da.num_dims < 16 ? da.num_dims : 16, elem);
    b->dev = outs[i];
    lean_array_set_core(res, i, buf_box(b));
  }
  free(outs);
  pthread_mutex_unlock(&global_lock);
  return lean_io_result_mk_ok(res);
}
