/* Tests for the occprof state machine: begin/end events, the per-device
 * kernel registries, current/max/min, anomalies and snapshots. The occupancy
 * numbers themselves are tested in test_occprof_calc.c. */
#include "occprof.h"

#include <math.h>
#include <pthread.h>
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
    unsigned long long a_ = (unsigned long long)(a), b_ = (unsigned long long)(b); \
    checks++;                                                                 \
    if (a_ != b_) {                                                           \
      failures++;                                                             \
      fprintf(stderr, "%s:%d: %s == %s failed: %llu != %llu\n", __FILE__,      \
              __LINE__, #a, #b, a_, b_);                                      \
    }                                                                         \
  } while (0)

#define CHECK_NEAR(a, b)                                                      \
  do {                                                                        \
    double a_ = (a), b_ = (b);                                                \
    checks++;                                                                 \
    if (fabs(a_ - b_) > 1e-9) {                                               \
      failures++;                                                             \
      fprintf(stderr, "%s:%d: %s ~= %s failed: %.12g != %.12g\n", __FILE__,    \
              __LINE__, #a, #b, a_, b_);                                      \
    }                                                                         \
  } while (0)

#define CHECK_STR(a, b) CHECK((a) && strcmp((a), (b)) == 0)

static occprof_device_limits H200;

/* A 1-D launch with every function attribute known. On H200 with 256 threads
 * (8 warps per block): 32 regs -> 100%, 64 regs -> 50%, 128 regs -> 25%. */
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

static occprof_kernel_stats kstats(const occprof_t *o, int device, int index) {
  occprof_kernel_stats k;
  memset(&k, 0, sizeof k);
  CHECK_EQ(occprof_get_kernel_stats(o, device, index, &k), 0);
  return k;
}

static occprof_device_stats dstats(const occprof_t *o, int device) {
  occprof_device_stats d;
  memset(&d, 0, sizeof d);
  CHECK_EQ(occprof_get_device_stats(o, device, &d), 0);
  return d;
}

static occprof_summary sum(const occprof_t *o) {
  occprof_summary s;
  occprof_get_summary(o, &s);
  return s;
}

static void test_create(void) {
  CHECK(occprof_create(-1, &H200) == NULL);
  CHECK(occprof_create(1, NULL) == NULL);
  occprof_device_limits bad[2] = {H200, H200};
  bad[1].max_warps_per_sm = 0;
  CHECK(occprof_create(2, bad) == NULL);

  occprof_t *o = occprof_create(0, NULL);
  CHECK(o != NULL);
  CHECK_EQ(sum(o).num_devices, 0);
  CHECK_EQ(sum(o).incomplete, 0);
  occprof_device_stats d;
  CHECK_EQ(occprof_get_device_stats(o, 0, &d), -1);
  occprof_destroy(o);

  occprof_device_limits two[2] = {H200, H200};
  CHECK_EQ(occprof_limits_for_arch(8, 6, 84, &two[1]), 0);
  o = occprof_create(2, two);
  occprof_device_limits got;
  CHECK_EQ(occprof_get_device_limits(o, 1, &got), 0);
  CHECK_EQ(got.cc_minor, 6);
  CHECK_EQ(got.sm_count, 84);
  CHECK_EQ(occprof_get_device_limits(o, 2, &got), -1);
  CHECK_EQ(occprof_get_device_limits(o, 0, NULL), -1);
  CHECK_EQ(dstats(o, 1).num_kernels, 0);
  occprof_destroy(o);
}

static void test_begin_end(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_id id = begin(o, 0, "app.cubin", "_Z4gemmPf", C(256, 64));
  CHECK(id != 0);

  occprof_kernel_stats k = kstats(o, 0, 0);
  CHECK_STR(k.module, "app.cubin");
  CHECK_STR(k.name, "_Z4gemmPf");
  CHECK_EQ(k.launches, 1);
  CHECK_EQ(k.running, 1);
  CHECK_NEAR(k.current, 0.5);
  CHECK_NEAR(k.max, 0.5);
  CHECK_NEAR(k.min, 0.5);
  CHECK_EQ(k.last_limiter, OCCPROF_LIMIT_REGISTERS);
  CHECK_EQ(k.exact, 1);
  CHECK_EQ(dstats(o, 0).running, 1);
  CHECK_EQ(dstats(o, 0).launches, 1);
  CHECK_EQ(dstats(o, 0).num_kernels, 1);
  CHECK_EQ(sum(o).running, 1);

  occprof_kernel_end(o, id);
  k = kstats(o, 0, 0);
  CHECK_EQ(k.running, 0);
  CHECK_NEAR(k.current, 0.0);
  CHECK_NEAR(k.max, 0.5); /* history survives the end */
  CHECK_NEAR(k.min, 0.5);
  CHECK_EQ(dstats(o, 0).running, 0);
  CHECK_EQ(sum(o).running, 0);
  CHECK_EQ(sum(o).launches, 1);
  CHECK_EQ(sum(o).unknown_ends, 0);

  /* A second launch of the same kernel reuses the registry entry. */
  id = begin(o, 0, "app.cubin", "_Z4gemmPf", C(256, 32));
  CHECK_EQ(dstats(o, 0).num_kernels, 1);
  k = kstats(o, 0, 0);
  CHECK_EQ(k.launches, 2);
  CHECK_NEAR(k.current, 1.0);
  CHECK_NEAR(k.max, 1.0);
  CHECK_NEAR(k.min, 0.5);
  CHECK_EQ(k.last_limiter, OCCPROF_LIMIT_WARPS);
  occprof_kernel_end(o, id);
  CHECK_EQ(occprof_get_kernel_stats(o, 0, 1, &k), -1);
  CHECK_EQ(occprof_get_kernel_stats(o, 0, -1, &k), -1);
  occprof_destroy(o);
}

/* current is the highest occupancy among the kernel's running launches. */
static void test_current_tracks_running(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_id half = begin(o, 0, "m", "k", C(256, 64));
  occprof_launch_id full = begin(o, 0, "m", "k", C(256, 32));
  occprof_launch_id quarter = begin(o, 0, "m", "k", C(256, 128));
  CHECK_EQ(kstats(o, 0, 0).running, 3);
  CHECK_NEAR(kstats(o, 0, 0).current, 1.0);

  occprof_kernel_end(o, full);
  CHECK_NEAR(kstats(o, 0, 0).current, 0.5);
  occprof_launch_id half2 = begin(o, 0, "m", "k", C(256, 64));
  occprof_kernel_end(o, half);
  CHECK_NEAR(kstats(o, 0, 0).current, 0.5); /* half2 still runs */
  occprof_kernel_end(o, half2);
  CHECK_NEAR(kstats(o, 0, 0).current, 0.25);
  occprof_kernel_end(o, quarter);
  CHECK_NEAR(kstats(o, 0, 0).current, 0.0);

  occprof_kernel_stats k = kstats(o, 0, 0);
  CHECK_EQ(k.launches, 4);
  CHECK_NEAR(k.max, 1.0);
  CHECK_NEAR(k.min, 0.25);
  occprof_destroy(o);
}

static void test_devices_are_separate(void) {
  occprof_device_limits lim[2] = {H200, H200};
  CHECK_EQ(occprof_limits_for_arch(8, 6, 84, &lim[1]), 0);
  occprof_t *o = occprof_create(2, lim);
  occprof_launch_id a = begin(o, 0, "m", "k", C(256, 64));
  occprof_launch_id b = begin(o, 1, "m", "k", C(256, 64));
  begin(o, 1, "m", "other", C(128, 32));

  CHECK_EQ(dstats(o, 0).num_kernels, 1);
  CHECK_EQ(dstats(o, 1).num_kernels, 2);
  CHECK_EQ(kstats(o, 0, 0).launches, 1);
  CHECK_EQ(kstats(o, 1, 0).launches, 1);
  CHECK_NEAR(kstats(o, 0, 0).current, 0.5);
  /* sm_86 has 48 warps per SM: 64 regs -> 4 blocks of 8 warps = 32 / 48. */
  CHECK_NEAR(kstats(o, 1, 0).current, 32.0 / 48);
  CHECK_STR(kstats(o, 1, 1).name, "other");

  occprof_kernel_end(o, b);
  CHECK_EQ(kstats(o, 0, 0).running, 1);
  CHECK_EQ(kstats(o, 1, 0).running, 0);
  CHECK_EQ(dstats(o, 1).running, 1);
  occprof_kernel_end(o, a);
  CHECK_EQ(sum(o).running, 1);
  CHECK_EQ(sum(o).launches, 3);
  occprof_destroy(o);
}

static void test_kernel_identity(void) {
  occprof_t *o = occprof_create(1, &H200);
  begin(o, 0, "a.cubin", "_Z1kv", C(256, 32));
  begin(o, 0, "b.cubin", "_Z1kv", C(256, 32)); /* same name, different module */
  begin(o, 0, "a.cubin", "_Z1kv", C(256, 32));
  begin(o, 0, NULL, NULL, C(256, 32));
  begin(o, 0, "(unknown)", "(unnamed)", C(256, 32)); /* same as the NULLs */
  begin(o, 0, "a.cubin_Z1kv", "", C(256, 32));        /* concatenation is not a match */
  CHECK_EQ(dstats(o, 0).num_kernels, 4);
  CHECK_EQ(kstats(o, 0, 0).launches, 2);
  CHECK_STR(kstats(o, 0, 1).module, "b.cubin");
  CHECK_STR(kstats(o, 0, 2).module, "(unknown)");
  CHECK_STR(kstats(o, 0, 2).name, "(unnamed)");
  CHECK_EQ(kstats(o, 0, 2).launches, 2);
  CHECK_STR(kstats(o, 0, 3).name, "");

  /* The registry copies names. */
  char buf[16];
  strcpy(buf, "_Z3tmpv");
  begin(o, 0, "a.cubin", buf, C(256, 32));
  strcpy(buf, "XXXXXXX");
  CHECK_STR(kstats(o, 0, 4).name, "_Z3tmpv");
  occprof_destroy(o);
}

static void test_missing_inputs(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_config c = C(256, 32);
  c.func.regs_per_thread = OCCPROF_UNKNOWN;
  c.func.max_dynamic_smem = OCCPROF_UNKNOWN;
  begin(o, 0, "m", "k", c);
  begin(o, 0, "m", "k", C(256, 32));
  occprof_kernel_stats k = kstats(o, 0, 0);
  CHECK_EQ(k.launches, 2);
  CHECK_EQ(k.exact, 1);
  CHECK_EQ(k.missing[OCCPROF_IN_REGISTERS], 1);
  CHECK_EQ(k.missing[OCCPROF_IN_MAX_DYNAMIC_SMEM], 1);
  CHECK_EQ(k.missing[OCCPROF_IN_BARRIERS], 0);
  occprof_summary s = sum(o);
  CHECK_EQ(s.exact, 1);
  CHECK_EQ(s.missing[OCCPROF_IN_REGISTERS], 1);
  occprof_destroy(o);
}

static void test_anomalies(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_config good = C(256, 32);
  CHECK_EQ(begin(o, 1, "m", "k", good), 0);
  CHECK_EQ(begin(o, -1, "m", "k", good), 0);
  CHECK_EQ(occprof_kernel_begin(o, 0, "m", "k", NULL), 0);
  CHECK_EQ(begin(o, 0, "m", "k", C(2048, 32)), 0); /* too many threads */
  occprof_summary s = sum(o);
  CHECK_EQ(s.invalid_args, 4);
  CHECK_EQ(s.launches, 0);
  CHECK_EQ(dstats(o, 0).num_kernels, 0); /* rejected launches don't register kernels */
  CHECK(!s.incomplete);

  occprof_launch_id id = begin(o, 0, "m", "k", good);
  occprof_kernel_end(o, 0); /* ignored */
  CHECK_EQ(sum(o).unknown_ends, 0);
  occprof_kernel_end(o, id + 1000); /* never issued */
  occprof_kernel_end(o, id);
  occprof_kernel_end(o, id); /* double end */
  s = sum(o);
  CHECK_EQ(s.unknown_ends, 2);
  CHECK_EQ(s.running, 0);
  CHECK_EQ(kstats(o, 0, 0).running, 0);
  CHECK(!s.incomplete); /* anomalies don't mean launches were missed */

  /* Ids are not reused, so a stale end can't end a newer launch. */
  occprof_launch_id id2 = begin(o, 0, "m", "k", good);
  CHECK(id2 != id);
  occprof_kernel_end(o, id);
  CHECK_EQ(kstats(o, 0, 0).running, 1);
  occprof_destroy(o);

  occprof_device_limits small = H200;
  small.regs_per_sm = 4096;
  o = occprof_create(1, &small);
  CHECK_EQ(begin(o, 0, "m", "k", good), 0);
  CHECK_EQ(sum(o).unschedulable, 1);
  CHECK_EQ(sum(o).invalid_args, 0);
  CHECK_EQ(sum(o).launches, 0);
  occprof_destroy(o);
}

static void test_registry_overflow(void) {
  occprof_t *o = occprof_create(2, (occprof_device_limits[]){H200, H200});
  char name[32];
  for (int i = 0; i < OCCPROF_MAX_KERNELS_PER_DEVICE; i++) {
    snprintf(name, sizeof name, "k%d", i);
    occprof_kernel_end(o, begin(o, 0, "m", name, C(256, 32)));
  }
  CHECK_EQ(dstats(o, 0).num_kernels, OCCPROF_MAX_KERNELS_PER_DEVICE);
  CHECK_EQ(dstats(o, 0).untracked_launches, 0);

  occprof_launch_id id = begin(o, 0, "m", "one-too-many", C(256, 32));
  CHECK(id != 0); /* still tracked as a running launch */
  begin(o, 0, "m", "k7", C(256, 64)); /* known kernels keep working */
  occprof_device_stats d = dstats(o, 0);
  CHECK_EQ(d.num_kernels, OCCPROF_MAX_KERNELS_PER_DEVICE);
  CHECK_EQ(d.untracked_launches, 1);
  CHECK_EQ(d.running, 2);
  CHECK_EQ(kstats(o, 0, 7).launches, 2);
  occprof_kernel_end(o, id);
  CHECK_EQ(dstats(o, 0).running, 1);
  CHECK_EQ(sum(o).unknown_ends, 0);

  /* The cap is per device. */
  begin(o, 1, "m", "one-too-many", C(256, 32));
  CHECK_EQ(dstats(o, 1).num_kernels, 1);
  CHECK_EQ(dstats(o, 1).untracked_launches, 0);
  CHECK_EQ(sum(o).internal_errors, 0);
  occprof_destroy(o);
}

/* Many launches in flight at once: grows the id map, then empties it in a
 * scrambled order to exercise backward-shift deletion. */
static void test_many_running(void) {
  enum { N = 5000 };
  occprof_t *o = occprof_create(1, &H200);
  static occprof_launch_id ids[N];
  for (int i = 0; i < N; i++) ids[i] = begin(o, 0, "m", i % 2 ? "odd" : "even", C(256, 32));
  CHECK_EQ(sum(o).running, N);
  CHECK_EQ(kstats(o, 0, 0).running, N / 2);
  for (int i = 0; i < N; i++) {
    int j = (int)(((uint64_t)i * 2654435761u) % N); /* a permutation, since gcd(.., N) = 1 */
    occprof_kernel_end(o, ids[j]);
  }
  occprof_summary s = sum(o);
  CHECK_EQ(s.running, 0);
  CHECK_EQ(s.unknown_ends, 0);
  CHECK_EQ(kstats(o, 0, 0).running, 0);
  CHECK_NEAR(kstats(o, 0, 1).current, 0.0);
  occprof_destroy(o);
}

/* Random begin/end against a simple model of what should be running. */
static void test_random_model(void) {
  enum { DEVICES = 2, KERNELS = 5, STEPS = 20000, MAX_LIVE = 64 };
  static const int regs[] = {32, 64, 128}; /* 64, 32, 16 warps at 256 threads */
  static const int warps[] = {64, 32, 16};
  occprof_t *o = occprof_create(DEVICES, (occprof_device_limits[]){H200, H200});
  struct live {
    occprof_launch_id id;
    int device, kernel, warps;
  } live[MAX_LIVE];
  int n_live = 0;
  uint64_t launches[DEVICES][KERNELS] = {{0}};
  int max_w[DEVICES][KERNELS] = {{0}}, min_w[DEVICES][KERNELS];
  int index[DEVICES][KERNELS]; /* registry index, by first-seen order */
  int n_seen[DEVICES] = {0};
  for (int d = 0; d < DEVICES; d++)
    for (int k = 0; k < KERNELS; k++) min_w[d][k] = 1 << 30, index[d][k] = -1;

  unsigned seed = 12345;
  for (int step = 0; step < STEPS; step++) {
    seed = seed * 1103515245u + 12345u;
    unsigned r = seed >> 8;
    if (n_live < MAX_LIVE && (n_live == 0 || r % 3 != 0)) {
      int d = (int)(r % DEVICES), k = (int)(r / DEVICES % KERNELS), w = (int)(r / 16 % 3);
      char name[8];
      snprintf(name, sizeof name, "k%d", k);
      occprof_launch_id id = begin(o, d, "m", name, C(256, regs[w]));
      CHECK(id != 0);
      live[n_live++] = (struct live){id, d, k, warps[w]};
      if (index[d][k] < 0) index[d][k] = n_seen[d]++;
      launches[d][k]++;
      if (warps[w] > max_w[d][k]) max_w[d][k] = warps[w];
      if (warps[w] < min_w[d][k]) min_w[d][k] = warps[w];
    } else {
      int i = (int)(r % (unsigned)n_live);
      occprof_kernel_end(o, live[i].id);
      live[i] = live[--n_live];
    }

    if (step % 97 != 0) continue;
    for (int d = 0; d < DEVICES; d++) {
      for (int k = 0; k < KERNELS; k++) {
        if (index[d][k] < 0) continue;
        int running = 0, cur = 0;
        for (int i = 0; i < n_live; i++) {
          if (live[i].device != d || live[i].kernel != k) continue;
          running++;
          if (live[i].warps > cur) cur = live[i].warps;
        }
        occprof_kernel_stats ks = kstats(o, d, index[d][k]);
        CHECK_EQ(ks.launches, launches[d][k]);
        CHECK_EQ(ks.running, running);
        CHECK_NEAR(ks.current, cur / 64.0);
        CHECK_NEAR(ks.max, max_w[d][k] / 64.0);
        CHECK_NEAR(ks.min, min_w[d][k] / 64.0);
      }
    }
    CHECK_EQ(sum(o).running, n_live);
  }
  CHECK_EQ(sum(o).unknown_ends, 0);
  occprof_destroy(o);
}

static void test_incomplete(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_mark_incomplete(o, "cuLaunchKernel");
  occprof_mark_incomplete(o, "cudaGraphLaunch");
  occprof_mark_incomplete(o, "cuLaunchKernel");
  occprof_mark_incomplete(o, NULL);
  occprof_summary s = sum(o);
  CHECK(s.incomplete);
  CHECK_EQ(s.num_reasons, 3);

  const char *text = NULL;
  uint64_t count = 0;
  CHECK_EQ(occprof_get_incomplete_reason(o, 0, &text, &count), 0);
  CHECK_STR(text, "cuLaunchKernel");
  CHECK_EQ(count, 2);
  CHECK_EQ(occprof_get_incomplete_reason(o, 2, &text, &count), 0);
  CHECK_STR(text, "(unspecified)");
  CHECK_EQ(occprof_get_incomplete_reason(o, 3, &text, &count), -1);
  CHECK_EQ(occprof_get_incomplete_reason(o, 0, NULL, &count), -1);

  for (int i = 0; i < 40; i++) {
    char reason[32];
    snprintf(reason, sizeof reason, "reason-%d", i);
    occprof_mark_incomplete(o, reason);
  }
  s = sum(o);
  CHECK_EQ(s.num_reasons, 32);
  CHECK_EQ(s.reasons_dropped, 11); /* 32 - 3 = 29 fit */
  occprof_destroy(o);
}

static void test_snapshot(void) {
  occprof_device_limits lim[2] = {H200, H200};
  CHECK_EQ(occprof_limits_for_arch(8, 0, 108, &lim[1]), 0);
  occprof_t *o = occprof_create(2, lim);
  occprof_launch_id a = begin(o, 0, "m", "a", C(256, 64));
  begin(o, 0, "m", "b", C(256, 32));
  begin(o, 1, "m", "a", C(256, 128));
  occprof_kernel_end(o, a);
  occprof_mark_incomplete(o, "cudaGraphLaunch");

  occprof_snapshot *s = occprof_snapshot_take(o);
  CHECK(s != NULL);
  if (s) {
    CHECK_EQ(s->summary.num_devices, 2);
    CHECK_EQ(s->summary.launches, 3);
    CHECK_EQ(s->summary.running, 2);
    CHECK_EQ(s->summary.num_reasons, 1);
    CHECK_STR(s->reasons[0].text, "cudaGraphLaunch");
    CHECK_EQ(s->devices[1].limits.cc_major, 8);
    CHECK_EQ(s->devices[0].stats.num_kernels, 2);
    CHECK_STR(s->devices[0].kernels[1].name, "b");
    CHECK_NEAR(s->devices[0].kernels[0].current, 0.0);
    CHECK_NEAR(s->devices[0].kernels[0].max, 0.5);
    CHECK_NEAR(s->devices[0].kernels[1].current, 1.0);
    CHECK_EQ(s->devices[1].stats.num_kernels, 1);

    /* A snapshot doesn't change when the profiler does. */
    begin(o, 0, "m", "c", C(256, 32));
    CHECK_EQ(s->devices[0].stats.num_kernels, 2);
    CHECK_EQ(s->summary.launches, 3);
  }
  occprof_snapshot_free(s);
  occprof_snapshot_free(NULL);

  occprof_t *empty = occprof_create(0, NULL);
  s = occprof_snapshot_take(empty);
  CHECK(s != NULL);
  if (s) CHECK_EQ(s->summary.num_devices, 0);
  occprof_snapshot_free(s);
  occprof_destroy(empty);
  occprof_destroy(o);
}

/* ---- threads ---- */

enum { THREADS = 8, PER_THREAD = 2000 };

struct worker_arg {
  occprof_t *o;
  int t;
};

static void *worker(void *p) {
  struct worker_arg *a = p;
  char name[16];
  snprintf(name, sizeof name, "k%d", a->t % 3);
  occprof_launch_id held[4] = {0};
  for (int i = 0; i < PER_THREAD; i++) {
    occprof_kernel_end(a->o, held[i % 4]);
    held[i % 4] = begin(a->o, a->t % 2, "m", name, C(256, i % 2 ? 64 : 32));
    if (i % 100 == 0) {
      occprof_snapshot_free(occprof_snapshot_take(a->o));
      occprof_mark_incomplete(a->o, "threads");
    }
  }
  for (int i = 0; i < 4; i++) occprof_kernel_end(a->o, held[i]);
  return NULL;
}

static void test_threads(void) {
  occprof_t *o = occprof_create(2, (occprof_device_limits[]){H200, H200});
  pthread_t th[THREADS];
  struct worker_arg args[THREADS];
  for (int t = 0; t < THREADS; t++) {
    args[t] = (struct worker_arg){o, t};
    pthread_create(&th[t], NULL, worker, &args[t]);
  }
  for (int t = 0; t < THREADS; t++) pthread_join(th[t], NULL);

  occprof_summary s = sum(o);
  CHECK_EQ(s.launches, THREADS * PER_THREAD);
  CHECK_EQ(s.running, 0);
  CHECK_EQ(s.unknown_ends, 0);
  CHECK_EQ(s.num_reasons, 1);
  uint64_t launches = 0;
  for (int d = 0; d < 2; d++) {
    CHECK_EQ(dstats(o, d).running, 0);
    for (int k = 0; k < dstats(o, d).num_kernels; k++) {
      occprof_kernel_stats ks = kstats(o, d, k);
      launches += ks.launches;
      CHECK_EQ(ks.running, 0);
      CHECK_NEAR(ks.current, 0.0);
      CHECK_NEAR(ks.max, 1.0);
      CHECK_NEAR(ks.min, 0.5);
    }
  }
  CHECK_EQ(launches, THREADS * PER_THREAD);
  occprof_destroy(o);
}

static void test_null_profiler(void) {
  occprof_launch_config c = C(256, 32);
  CHECK_EQ(occprof_kernel_begin(NULL, 0, "m", "k", &c), 0);
  occprof_kernel_end(NULL, 1);
  occprof_mark_incomplete(NULL, "x");
  occprof_destroy(NULL);
  occprof_summary s;
  memset(&s, 0xff, sizeof s);
  occprof_get_summary(NULL, &s);
  CHECK_EQ(s.launches, 0);
  CHECK_EQ(s.num_devices, 0);
  occprof_get_summary(NULL, NULL);
  occprof_device_stats d;
  occprof_kernel_stats k;
  occprof_device_limits l;
  const char *text;
  uint64_t count;
  CHECK_EQ(occprof_get_device_stats(NULL, 0, &d), -1);
  CHECK_EQ(occprof_get_kernel_stats(NULL, 0, 0, &k), -1);
  CHECK_EQ(occprof_get_device_limits(NULL, 0, &l), -1);
  CHECK_EQ(occprof_get_incomplete_reason(NULL, 0, &text, &count), -1);
  CHECK(occprof_snapshot_take(NULL) == NULL);
}

int main(void) {
  occprof_limits_h200(&H200);
  test_create();
  test_begin_end();
  test_current_tracks_running();
  test_devices_are_separate();
  test_kernel_identity();
  test_missing_inputs();
  test_anomalies();
  test_registry_overflow();
  test_many_running();
  test_random_model();
  test_incomplete();
  test_snapshot();
  test_threads();
  test_null_profiler();
  printf("test_occprof: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
