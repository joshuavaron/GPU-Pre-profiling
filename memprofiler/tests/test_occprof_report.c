/* Tests for the occprof output layer: JSON and text reports, kernel ids and
 * demangling. Writes an example JSON report to argv[1] if given. */
#define _POSIX_C_SOURCE 200809L /* open_memstream */
#include "occprof_report.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks, failures;

#define CHECK(c)                                                              \
  do {                                                                        \
    checks++;                                                                 \
    if (!(c)) {                                                               \
      failures++;                                                             \
      fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #c);   \
    }                                                                         \
  } while (0)

#define CHECK_EQ(a, b)                                                        \
  do {                                                                        \
    long long a_ = (long long)(a), b_ = (long long)(b);                       \
    checks++;                                                                 \
    if (a_ != b_) {                                                           \
      failures++;                                                             \
      fprintf(stderr, "%s:%d: %s == %s failed: %lld != %lld\n", __FILE__,      \
              __LINE__, #a, #b, a_, b_);                                      \
    }                                                                         \
  } while (0)

#define CHECK_HAS(haystack, needle)                                           \
  do {                                                                        \
    checks++;                                                                 \
    if (!strstr((haystack), (needle))) {                                      \
      failures++;                                                             \
      fprintf(stderr, "%s:%d: missing \"%s\" in:\n%s\n", __FILE__, __LINE__,   \
              (needle), (haystack));                                          \
    }                                                                         \
  } while (0)

static occprof_device_limits H200;
static int have_demangler;

static occprof_launch_config C(unsigned threads, int regs) {
  occprof_launch_config c;
  occprof_launch_config_init(&c);
  c.grid[0] = 1000;
  c.block[0] = threads;
  c.func = (occprof_func_attrs){
      .regs_per_thread = regs,
      .static_smem = 0,
      .max_threads_per_block = 1024,
      .num_barriers = 1,
      .max_dynamic_smem = 227 << 10,
      .carveout = OCCPROF_CARVEOUT_DEFAULT,
      .cache_config = OCCPROF_CACHE_PREFER_NONE,
      .non_portable_cluster = 0,
  };
  return c;
}

static occprof_launch_id begin(occprof_t *o, int device, const char *module, const char *name,
                               occprof_launch_config c) {
  return occprof_kernel_begin(o, device, module, name, &c);
}

static char *capture(int (*writer)(const occprof_t *, FILE *), const occprof_t *o) {
  char *buf = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&buf, &len);
  if (!f) {
    perror("open_memstream");
    exit(2);
  }
  CHECK_EQ(writer(o, f), 0);
  fclose(f);
  return buf;
}

static void test_kernel_id(void) {
  char a[OCCPROF_KERNEL_ID_LEN], b[OCCPROF_KERNEL_ID_LEN];
  const char *id = occprof_kernel_id("app.cubin", "_Z4gemmPf", a, sizeof a);
  CHECK(id == a);
  CHECK_EQ(strlen(a), 10);
  CHECK(strncmp(a, "k-", 2) == 0);
  CHECK_EQ(strspn(a + 2, "0123456789abcdef"), 8);

  /* Stable, and depends on both module and name. */
  occprof_kernel_id("app.cubin", "_Z4gemmPf", b, sizeof b);
  CHECK(strcmp(a, b) == 0);
  occprof_kernel_id("other.cubin", "_Z4gemmPf", b, sizeof b);
  CHECK(strcmp(a, b) != 0);
  occprof_kernel_id("app.cubin", "_Z4gemvPf", b, sizeof b);
  CHECK(strcmp(a, b) != 0);
  occprof_kernel_id("app.cubin_Z4gemmPf", "", b, sizeof b);
  CHECK(strcmp(a, b) != 0);

  /* NULLs hash like the names occprof_kernel_begin substitutes. */
  occprof_kernel_id(NULL, NULL, a, sizeof a);
  occprof_kernel_id("(unknown)", "(unnamed)", b, sizeof b);
  CHECK(strcmp(a, b) == 0);

  CHECK(occprof_kernel_id("m", "k", NULL, 16) == NULL);
  CHECK(occprof_kernel_id("m", "k", a, OCCPROF_KERNEL_ID_LEN - 1) == NULL);
}

static void test_demangle(void) {
  CHECK(occprof_demangle(NULL) == NULL);
  CHECK(occprof_demangle("vector_add") == NULL); /* extern "C": not mangled */
  char *s = occprof_demangle("_Z3fooi");
  if (!s) {
    printf("test_occprof_report: no __cxa_demangle available; demangling checks skipped\n");
    return;
  }
  have_demangler = 1;
  CHECK(strcmp(s, "foo(int)") == 0);
  free(s);
  s = occprof_demangle("_Z6kernelIfEvPT_i");
  CHECK(s && strcmp(s, "void kernel<float>(float*, int)") == 0);
  free(s);
  CHECK(occprof_demangle("_Z!!garbage") == NULL); /* demangler rejects it */
}

static void test_json(void) {
  occprof_device_limits lim[2] = {H200, H200};
  CHECK_EQ(occprof_limits_for_arch(8, 6, 84, &lim[1]), 0);
  occprof_t *o = occprof_create(2, lim);
  begin(o, 0, "/build/app.cubin", "_Z3fooi", C(256, 64));
  occprof_launch_id done = begin(o, 0, "/build/app.cubin", "_Z3fooi", C(256, 32));
  occprof_kernel_end(o, done);
  occprof_launch_id other = begin(o, 0, "/build/app.cubin", "plain_\"c\"", C(256, 128));
  occprof_kernel_end(o, other);
  begin(o, 0, "/build/app.cubin", "plain_\"c\"", C(256, 128));
  begin(o, 0, "/build/app.cubin", "plain_\"c\"", C(256, 128));
  occprof_kernel_end(o, 999); /* unknown end */
  begin(o, 0, "m", "k", C(4096, 32)); /* invalid */

  char *json = capture(occprof_write_json, o);
  char id[OCCPROF_KERNEL_ID_LEN], want[256];
  CHECK_HAS(json, "\"format_version\": 4");
  CHECK_HAS(json, "\"complete\": true");
  CHECK_HAS(json, "\"num_devices\": 2");
  CHECK_HAS(json, "\"launches\": 5");
  CHECK_HAS(json, "\"running\": 3");
  CHECK_HAS(json, "\"compute_capability\": \"8.6\", \"sm_count\": 84, \"max_warps_per_sm\": 48");
  snprintf(want, sizeof want, "\"id\": \"%s\", \"module\": \"/build/app.cubin\", \"name\": \"_Z3fooi\"",
           occprof_kernel_id("/build/app.cubin", "_Z3fooi", id, sizeof id));
  CHECK_HAS(json, want);
  CHECK_HAS(json, have_demangler ? "\"display_name\": \"foo(int)\""
                                 : "\"display_name\": \"_Z3fooi\"");
  CHECK_HAS(json, "\"name\": \"plain_\\\"c\\\"\", \"display_name\": \"plain_\\\"c\\\"\"");
  CHECK_HAS(json, "\"launches\": 2, \"running\": 1, \"current_occupancy\": 0.500000, "
                  "\"max_occupancy\": 1.000000, \"min_occupancy\": 0.500000, "
                  "\"last_limiter\": \"warps\"");
  CHECK_HAS(json, "\"launches\": 3, \"running\": 2, \"current_occupancy\": 0.250000");
  CHECK_HAS(json, "\"anomalies\": {\"invalid_args\": 1, \"unschedulable_launches\": 0, "
                  "\"unknown_ends\": 1, \"internal_errors\": 0}");
  /* Kernels sort by launches: plain_"c" (3) before foo (2). */
  const char *plain_at = strstr(json, "plain_"), *foo_at = strstr(json, "_Z3fooi");
  CHECK(plain_at && foo_at && plain_at < foo_at);
  /* The empty device still lists an empty kernel array. */
  CHECK_HAS(json, "\"untracked_kernel_launches\": 0,\n     \"kernels\": []}");
  free(json);
  occprof_destroy(o);
}

static void test_text(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_id a = begin(o, 0, "/build/app.cubin", "_Z3fooi", C(256, 64));
  occprof_launch_config partial = C(256, 32);
  partial.func.num_barriers = OCCPROF_UNKNOWN;
  partial.func.max_threads_per_block = OCCPROF_UNKNOWN;
  begin(o, 0, "/build/app.cubin", "bar", partial);
  begin(o, 0, "/build/app.cubin", "bar", C(256, 32));
  occprof_kernel_end(o, a);

  char *text = capture(occprof_write_text, o);
  char id[OCCPROF_KERNEL_ID_LEN];
  CHECK_HAS(text, "occprof: 1 device, 3 launches, 2 running\n");
  CHECK_HAS(text, "inputs complete for 2 of 3 launches");
  CHECK_HAS(text, "device 0 (cc 9.0, 132 SMs): 3 launches, 2 running, 2 kernels");
  CHECK_HAS(text, occprof_kernel_id("/build/app.cubin", "bar", id, sizeof id));
  CHECK_HAS(text, "app.cubin: bar");
  CHECK(!strstr(text, "/build/")); /* modules shown by basename */
  const char *foo = have_demangler ? "app.cubin: foo(int)" : "app.cubin: _Z3fooi";
  CHECK_HAS(text, foo);
  /* foo is not running: current shows as "-". */
  CHECK_HAS(text, "        0        -    50.0%    50.0%  registers");
  CHECK_HAS(text, "2   100.0%   100.0%   100.0%  warps");
  CHECK_HAS(text, "missing inputs (upper bounds), launches: barriers (1)\n");
  CHECK_HAS(text, "unchecked limits, launches: max_threads_per_block (1)\n");
  CHECK_HAS(text, "anomalies: none");
  CHECK(!strstr(text, "INCOMPLETE"));
  const char *bar_at = strstr(text, "app.cubin: bar"), *foo_at = strstr(text, foo);
  CHECK(bar_at && foo_at && bar_at < foo_at); /* bar has more launches */
  free(text);

  occprof_mark_incomplete(o, "cudaGraphLaunch");
  occprof_kernel_end(o, 12345);
  text = capture(occprof_write_text, o);
  CHECK_HAS(text, "[INCOMPLETE: some launches not seen]");
  CHECK_HAS(text, "incomplete: cudaGraphLaunch (x1)");
  CHECK_HAS(text, "anomalies: 0 invalid args, 0 unschedulable launches, 1 unknown ends");
  free(text);
  occprof_destroy(o);
}

static void test_text_truncation(void) {
  occprof_t *o = occprof_create(1, &H200);
  char longname[200];
  memset(longname, 'x', sizeof longname - 1);
  longname[sizeof longname - 1] = '\0';
  begin(o, 0, "m", longname, C(256, 32));
  for (int i = 0; i < 25; i++) {
    char name[16];
    snprintf(name, sizeof name, "k%02d", i);
    begin(o, 0, "m", name, C(256, 32));
  }
  char *text = capture(occprof_write_text, o);
  CHECK_HAS(text, "m: xxxxxxxx");
  CHECK_HAS(text, "x...\n");
  char run[76];
  memset(run, 'x', 75);
  run[75] = '\0';
  CHECK(!strstr(text, run)); /* the label is cut to 80 columns: 74 x's fit */
  CHECK_HAS(text, "... 6 more kernels\n"); /* 26 kernels, top 20 shown */
  free(text);

  /* JSON keeps full names and every kernel. */
  char *json = capture(occprof_write_json, o);
  CHECK_HAS(json, longname);
  CHECK_HAS(json, "\"name\": \"k24\"");
  free(json);
  occprof_destroy(o);
}

static void test_snapshot_writers(void) {
  occprof_t *o = occprof_create(1, &H200);
  begin(o, 0, "m", "k", C(256, 32));
  occprof_snapshot *s = occprof_snapshot_take(o);
  CHECK(s != NULL);
  begin(o, 0, "m", "k2", C(256, 32)); /* after the snapshot */

  char *buf = NULL;
  size_t len = 0;
  FILE *f = open_memstream(&buf, &len);
  CHECK_EQ(occprof_write_json_snapshot(s, f), 0);
  fclose(f);
  CHECK_HAS(buf, "\"launches\": 1");
  CHECK(!strstr(buf, "k2"));
  free(buf);

  f = open_memstream(&buf, &len);
  CHECK_EQ(occprof_write_text_snapshot(s, f), 0);
  fclose(f);
  CHECK_HAS(buf, "1 launch, 1 running");
  free(buf);
  occprof_snapshot_free(s);

  CHECK_EQ(occprof_write_json(NULL, stdout), -1);
  CHECK_EQ(occprof_write_text(o, NULL), -1);
  CHECK_EQ(occprof_write_json_snapshot(NULL, stdout), -1);
  CHECK_EQ(occprof_write_text_snapshot(NULL, stdout), -1);
  occprof_destroy(o);

  o = occprof_create(0, NULL);
  char *json = capture(occprof_write_json, o);
  CHECK_HAS(json, "\"devices\": [],");
  CHECK_HAS(json, "\"incomplete_reasons\": [],");
  free(json);
  free(capture(occprof_write_text, o));
  occprof_destroy(o);
}

/* A small, realistic report: two H200s, a few kernels, one still running. */
static void write_example(const char *path) {
  occprof_t *o = occprof_create(2, (occprof_device_limits[]){H200, H200});
  const char *mod = "/opt/app/kernels.cubin";
  for (int d = 0; d < 2; d++) {
    for (int i = 0; i < 4; i++)
      occprof_kernel_end(o, begin(o, d, mod, "_Z4gemmILi128EEvPKfS1_Pfi", C(256, 64)));
    occprof_kernel_end(o, begin(o, d, mod, "_Z4gemmILi128EEvPKfS1_Pfi", C(256, 128)));
    occprof_launch_config c = C(1024, 32);
    c.dynamic_smem = 160 << 10; /* one block per SM: 50%, shared memory bound */
    occprof_kernel_end(o, begin(o, d, mod, "_Z7softmaxPfi", c));
  }
  occprof_launch_config partial = C(128, 40);
  partial.func.static_smem = OCCPROF_UNKNOWN;
  begin(o, 0, "/opt/app/extra.cubin", "vector_add", partial);
  occprof_mark_incomplete(o, "cudaGraphLaunch");

  FILE *f = fopen(path, "w");
  if (!f) {
    perror(path);
    failures++;
  } else {
    CHECK_EQ(occprof_write_json(o, f), 0);
    fclose(f);
  }
  occprof_write_text(o, stdout);
  occprof_destroy(o);
}

int main(int argc, char **argv) {
  occprof_limits_h200(&H200);
  test_kernel_id();
  test_demangle();
  test_json();
  test_text();
  test_text_truncation();
  test_snapshot_writers();
  if (argc > 1) write_example(argv[1]);
  printf("test_occprof_report: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
