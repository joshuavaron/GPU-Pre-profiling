#define _POSIX_C_SOURCE 200809L
#include "occprof.h"

#include <limits.h>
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

#define MISSING(input) (1u << (input))

static occprof_device_limits H200;

/* A 1-D launch with every function attribute known: no static shared memory,
 * one barrier, no launch bounds, no carveout or cache preference. */
static occprof_launch_desc D(const char *name, unsigned blocks, unsigned threads, int regs,
                             size_t dynamic_smem) {
  occprof_launch_desc d;
  occprof_launch_desc_init(&d);
  d.kernel = name;
  d.grid[0] = blocks;
  d.block[0] = threads;
  d.dynamic_smem = dynamic_smem;
  d.func = (occprof_func_attrs){
      .regs_per_thread = regs,
      .static_smem = 0,
      .max_threads_per_block = 1024,
      .num_barriers = 1,
      .max_dynamic_smem = 227 << 10,
      .carveout = OCCPROF_CARVEOUT_DEFAULT,
      .cache_config = OCCPROF_CACHE_PREFER_NONE,
      .non_portable_cluster = 0,
  };
  return d;
}

static occprof_launch_result ok_on(const occprof_device_limits *lim, occprof_launch_desc l) {
  occprof_launch_result r;
  memset(&r, 0, sizeof r);
  CHECK_EQ(occprof_compute(lim, &l, &r), OCCPROF_OK);
  return r;
}

static occprof_launch_result ok(occprof_launch_desc l) { return ok_on(&H200, l); }

static int rc_on(const occprof_device_limits *lim, occprof_launch_desc l) {
  occprof_launch_result r;
  return occprof_compute(lim, &l, &r);
}

static int rc(occprof_launch_desc l) { return rc_on(&H200, l); }

static occprof_stats dev(const occprof_t *o, int d) {
  occprof_stats s;
  memset(&s, 0, sizeof s);
  CHECK_EQ(occprof_get_device_stats(o, d, &s), 0);
  return s;
}

static occprof_summary sum(const occprof_t *o) {
  occprof_summary s;
  occprof_get_summary(o, &s);
  return s;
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

/* An H200 with a made-up GPC layout: six GPCs of 16 SMs and two of 18. */
static occprof_device_limits h200_with_gpcs(void) {
  occprof_device_limits l = H200;
  static const int gpcs[] = {16, 16, 16, 16, 16, 16, 18, 18};
  l.num_gpcs = 8;
  memcpy(l.sms_per_gpc, gpcs, sizeof gpcs);
  return l;
}

/* Hand-computed against H200 limits: 132 SMs, 64 warps/SM, 32 blocks/SM,
 * 64K registers in 4 partitions, 228 KiB shared memory/SM, 1 KiB reserved per
 * block, 128 B shared memory granularity. */
static void test_basic_limits(void) {
  /* 256 threads = 8 warps. 32 regs -> 1024 regs/warp -> 16 warps/partition -> 64
   * warps -> 8 blocks, tying the warp limit (64 / 8 = 8); the tie goes to warps. */
  occprof_launch_result r = ok(D("k", 132 * 8, 256, 32, 0));
  CHECK_EQ(r.warps_per_block, 8);
  CHECK_EQ(r.limit_warps, 8);
  CHECK_EQ(r.limit_regs, 8);
  CHECK_EQ(r.limit_smem, 228);  /* 1 KiB reserved per block in a 228 KiB carveout */
  CHECK_EQ(r.limit_blocks, 32);
  CHECK_EQ(r.limit_barriers, 64); /* 2 per block slot, 1 used */
  CHECK_EQ(r.blocks_per_sm, 8);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_WARPS);
  CHECK_EQ(r.smem_per_block, 1024);
  CHECK_EQ(r.smem_carveout, 228 << 10);
  CHECK_EQ(r.cluster_size, 1);
  CHECK_EQ(r.active_blocks, 1056);
  CHECK_EQ(r.waves, 1);
  CHECK_EQ(r.sm_waves, 132);
  CHECK_EQ(r.missing, 0);
  CHECK_NEAR(r.theoretical, 1.0);
  CHECK_NEAR(r.achieved, 1.0);

  /* One block past a full wave: a second, nearly empty wave halves achieved. */
  r = ok(D("k", 132 * 8 + 1, 256, 32, 0));
  CHECK_EQ(r.waves, 2);
  CHECK_NEAR(r.achieved, (1057.0 * 8) / (264.0 * 64));

  /* A grid smaller than the GPU: one block on each of 10 SMs. */
  r = ok(D("k", 10, 256, 32, 0));
  CHECK_NEAR(r.achieved, (10.0 * 8) / (132.0 * 64));

  /* 64 regs -> 2048 regs/warp -> 8 warps/partition -> 32 warps -> 4 blocks. */
  r = ok(D("k", 1, 256, 64, 0));
  CHECK_EQ(r.limit_regs, 4);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_REGISTERS);
  CHECK_NEAR(r.theoretical, 0.5);

  /* 40 regs -> 1280 regs/warp -> 12 warps/partition (16384 / 1280 = 12.8) -> 48 warps. */
  CHECK_EQ(ok(D("k", 1, 128, 40, 0)).limit_regs, 12);

  /* 255 regs -> 8192 regs/warp: one 8-warp block uses the whole register file. */
  r = ok(D("k", 1, 256, 255, 0));
  CHECK_EQ(r.limit_regs, 1);
  CHECK_NEAR(r.theoretical, 8.0 / 64);

  /* 224 regs -> 7168 regs/warp. 8 warps fit (57344); 9 warps fit the per-block
   * total (64512), but the hardware check rounds 9 warps up to 12 (86016). */
  CHECK_EQ(ok(D("k", 1, 256, 224, 0)).limit_regs, 1);
  CHECK_EQ(rc(D("k", 1, 288, 224, 0)), OCCPROF_INVALID);

  /* 1 warp per block: block slots (32) run out before warp slots (64). A
   * kernel using 0 registers has no register limit. */
  r = ok(D("k", 1, 32, 0, 0));
  CHECK_EQ(r.limit_regs, INT_MAX);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_BLOCKS);
  CHECK_NEAR(r.theoretical, 0.5);

  /* 33 threads still occupy 2 warps; 2-D blocks count all threads. */
  CHECK_EQ(ok(D("k", 1, 33, 32, 0)).warps_per_block, 2);
  occprof_launch_desc d2 = D("k", 1, 16, 32, 0);
  d2.block[1] = 16;
  CHECK_EQ(ok(d2).warps_per_block, 8);

  /* 100 KiB + 1 KiB reserved = 103424 B/block -> 2 blocks in 228 KiB. */
  r = ok(D("k", 1, 128, 32, 100 << 10));
  CHECK_EQ(r.limit_smem, 2);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_SHARED_MEM);
  CHECK_NEAR(r.theoretical, 2.0 * 4 / 64);

  /* Static and dynamic shared memory add up. */
  occprof_launch_desc s = D("k", 1, 128, 32, 50 << 10);
  s.func.static_smem = 50 << 10;
  CHECK_EQ(ok(s).limit_smem, 2);

  /* Shared memory rounds up to 128 B: 1 + 1024 -> 1152 B -> 202 blocks. */
  CHECK_EQ(ok(D("k", 1, 32, 32, 1)).limit_smem, 233472 / 1152);

  /* The largest opt-in allocation fits exactly once. */
  CHECK_EQ(ok(D("k", 1, 32, 32, 227 << 10)).limit_smem, 1);
}

static void test_carveout(void) {
  /* Prefer max L1 (carveout 0): even 1 KiB of reserved shared memory needs a
   * carveout, which grows to the smallest config that fits: 8 KiB -> 8 blocks. */
  occprof_launch_desc d = D("k", 1, 32, 32, 0);
  d.func.carveout = 0;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.smem_carveout, 8 << 10);
  CHECK_EQ(r.limit_smem, 8);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_SHARED_MEM);
  CHECK_NEAR(r.theoretical, 8.0 / 64);

  /* cudaFuncCachePreferL1 maps to the same preference when there's no carveout. */
  d = D("k", 1, 32, 32, 0);
  d.func.cache_config = OCCPROF_CACHE_PREFER_L1;
  CHECK_EQ(ok(d).limit_smem, 8);
  /* An explicit carveout takes precedence over the cache config. */
  d.func.carveout = 100;
  CHECK_EQ(ok(d).limit_smem, 228);

  /* 50% of 228 KiB = 114 KiB, rounded up to the 132 KiB config. 20 KiB + 1 KiB
   * per block -> 6 blocks, versus 10 with the default (full) carveout. */
  d = D("k", 1, 128, 32, 20 << 10);
  CHECK_EQ(ok(d).limit_smem, 10);
  d.func.carveout = 50;
  r = ok(d);
  CHECK_EQ(r.smem_carveout, 132 << 10);
  CHECK_EQ(r.limit_smem, 6);
  d.func.carveout = OCCPROF_CARVEOUT_DEFAULT;
  d.func.cache_config = OCCPROF_CACHE_PREFER_EQUAL;
  CHECK_EQ(ok(d).limit_smem, 6);
  d.func.cache_config = OCCPROF_CACHE_PREFER_SHARED;
  CHECK_EQ(ok(d).limit_smem, 10);

  /* 25% -> 64 KiB config, too small for one 101 KiB block: the carveout grows
   * to the 132 KiB config, which fits one block (the default fits two). */
  d = D("k", 1, 128, 32, 100 << 10);
  d.func.carveout = 25;
  r = ok(d);
  CHECK_EQ(r.smem_carveout, 132 << 10);
  CHECK_EQ(r.limit_smem, 1);

  d = D("k", 1, 32, 32, 0);
  d.func.carveout = 101;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.func.carveout = -2;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.func.carveout = OCCPROF_CARVEOUT_DEFAULT;
  d.func.cache_config = 4;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
}

static void test_barriers(void) {
  /* 16 named barriers: 64 per SM / 16 -> 4 blocks. */
  occprof_launch_desc d = D("k", 1, 32, 32, 0);
  d.func.num_barriers = 16;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.limit_barriers, 4);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_BARRIERS);
  d.func.num_barriers = 0;
  CHECK_EQ(ok(d).limit_barriers, INT_MAX);
  d.func.num_barriers = 17;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
}

static void test_clusters(void) {
  occprof_device_limits gpcs = h200_with_gpcs();

  /* 1024 threads at 64 regs -> 1 block/SM. Clusters of 6 fit 2 per 16-SM GPC
   * (4 SMs idle) and 3 per 18-SM GPC: 18 clusters = 108 of 132 SMs busy. */
  occprof_launch_desc d = D("k", 216, 1024, 64, 0);
  d.cluster[0] = 6;
  occprof_launch_result r = ok_on(&gpcs, d);
  CHECK_EQ(r.cluster_size, 6);
  CHECK_EQ(r.blocks_per_sm, 1);
  CHECK_EQ(r.max_clusters, 18);
  CHECK_EQ(r.active_blocks, 108);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_CLUSTER);
  CHECK_EQ(r.waves, 2);
  CHECK_EQ(r.missing, 0);
  CHECK_NEAR(r.theoretical, 108.0 * 32 / (132 * 64));
  CHECK_NEAR(r.achieved, 216.0 * 32 / (2 * 132 * 64));

  /* Without the layout, the GPU is treated as one GPC: an upper bound. */
  r = ok(d);
  CHECK_EQ(r.max_clusters, 22);
  CHECK_EQ(r.active_blocks, 132);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_REGISTERS);
  CHECK_EQ(r.missing, MISSING(OCCPROF_IN_GPC_LAYOUT));
  CHECK_NEAR(r.theoretical, 0.5);

  /* Size 16 needs the non-portable attribute. */
  d = D("k", 128, 1024, 64, 0);
  d.cluster[0] = 16;
  CHECK_EQ(rc_on(&gpcs, d), OCCPROF_INVALID);
  d.func.non_portable_cluster = 1;
  r = ok_on(&gpcs, d);
  CHECK_EQ(r.max_clusters, 8); /* one per GPC */
  d.func.non_portable_cluster = OCCPROF_UNKNOWN;
  CHECK_EQ(ok_on(&gpcs, d).missing, MISSING(OCCPROF_IN_CLUSTER_PORTABILITY));
  d.cluster[0] = 32;
  CHECK_EQ(rc_on(&gpcs, d), OCCPROF_INVALID);

  /* Shape errors: grid not divisible, a zero among nonzero dims. */
  d = D("k", 100, 256, 32, 0);
  d.cluster[0] = 6;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d = D("k", 100, 256, 32, 0);
  d.cluster[0] = 2;
  d.cluster[1] = 0;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* {0,0,0} and {1,1,1} both mean no cluster. */
  d = D("k", 100, 256, 32, 0);
  memset(d.cluster, 0, sizeof d.cluster);
  CHECK_EQ(ok(d).cluster_size, 1);

  /* Clusters on a GPU without cluster support. */
  occprof_device_limits a100;
  CHECK_EQ(occprof_limits_for_arch(8, 0, 108, &a100), 0);
  d = D("k", 100, 256, 32, 0);
  d.cluster[0] = 2;
  CHECK_EQ(rc_on(&a100, d), OCCPROF_INVALID);

  /* A cluster bigger than any GPC can hold. */
  occprof_device_limits tiny = H200;
  tiny.sm_count = 8;
  tiny.num_gpcs = 2;
  tiny.sms_per_gpc[0] = tiny.sms_per_gpc[1] = 4;
  d = D("k", 8, 1024, 64, 0);
  d.cluster[0] = 8;
  CHECK_EQ(rc_on(&tiny, d), OCCPROF_UNSCHEDULABLE);
}

static void test_validation(void) {
  CHECK_EQ(rc(D("k", 0, 256, 32, 0)), OCCPROF_INVALID);    /* empty grid */
  CHECK_EQ(rc(D("k", 1, 0, 32, 0)), OCCPROF_INVALID);      /* empty block */
  CHECK_EQ(rc(D("k", 1, 1025, 32, 0)), OCCPROF_INVALID);   /* block too large */
  CHECK_EQ(rc(D("k", 1, 256, -1, 0)), OCCPROF_INVALID);    /* negative registers */
  CHECK_EQ(rc(D("k", 1, 256, 256, 0)), OCCPROF_INVALID);   /* > 255 registers per thread */
  CHECK_EQ(rc(D("k", 1, 256, 32, (227 << 10) + 1)), OCCPROF_INVALID); /* > opt-in smem */
  CHECK_EQ(rc(D("k", 1, 1024, 128, 0)), OCCPROF_INVALID);  /* 128 regs x 1024 threads > 64K */

  occprof_launch_desc d = D("k", 1, 1, 32, 0);
  d.block[2] = 65; /* z dimension limit is 64 */
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d = D("k", 1, 32, 32, 0);
  d.grid[1] = 65536;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Launch bounds. */
  d = D("k", 1, 1024, 32, 0);
  d.func.max_threads_per_block = 512;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.block[0] = 512;
  CHECK_EQ(rc(d), OCCPROF_OK);

  /* Dynamic shared memory beyond the kernel's opt-in. */
  d = D("k", 1, 32, 32, 49153);
  d.func.max_dynamic_smem = 48 << 10;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Static + dynamic beyond the device's opt-in limit. */
  d = D("k", 1, 32, 32, 30 << 10);
  d.func.static_smem = 200 << 10;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Cooperative launches must fit in one wave. */
  d = D("k", 132 * 8, 256, 32, 0);
  d.cooperative = 1;
  CHECK_EQ(rc(d), OCCPROF_OK);
  d.grid[0]++;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  occprof_launch_result r;
  d = D("k", 1, 256, 32, 0);
  CHECK_EQ(occprof_compute(NULL, &d, &r), OCCPROF_INVALID);
  CHECK_EQ(occprof_compute(&H200, NULL, &r), OCCPROF_INVALID);
  CHECK_EQ(occprof_compute(&H200, &d, NULL), OCCPROF_INVALID);

  /* Within per-block limits, but a block's registers exceed one SM's file. */
  occprof_device_limits small = H200;
  small.regs_per_sm = 4096; /* 1024 regs/partition: 1 warp of 32 regs each -> 4 warps */
  CHECK_EQ(rc_on(&small, d), OCCPROF_UNSCHEDULABLE);
}

static void test_unknown_inputs(void) {
  /* Everything unknown: computed with permissive assumptions, all flagged. */
  occprof_launch_desc d;
  occprof_launch_desc_init(&d);
  d.block[0] = 256;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.missing, MISSING(OCCPROF_IN_REGISTERS) | MISSING(OCCPROF_IN_STATIC_SMEM) |
                          MISSING(OCCPROF_IN_BARRIERS) | MISSING(OCCPROF_IN_CARVEOUT) |
                          MISSING(OCCPROF_IN_MAX_THREADS) | MISSING(OCCPROF_IN_MAX_DYNAMIC_SMEM));
  CHECK_EQ(r.limit_regs, INT_MAX);
  CHECK_NEAR(r.theoretical, 1.0);

  /* An unknown cache config matters only when there's no explicit carveout. */
  d = D("k", 1, 32, 32, 0);
  d.func.cache_config = OCCPROF_UNKNOWN;
  CHECK_EQ(ok(d).missing, MISSING(OCCPROF_IN_CARVEOUT));
  d.func.carveout = 100;
  CHECK_EQ(ok(d).missing, 0);
}

static void test_arch_presets(void) {
  occprof_device_limits l;
  CHECK_EQ(occprof_limits_for_arch(8, 6, 84, &l), 0);
  CHECK_EQ(l.max_warps_per_sm, 48);
  CHECK_EQ(l.max_blocks_per_sm, 16);
  CHECK_EQ(l.smem_per_sm, 100 << 10);
  CHECK_EQ(l.carveouts[l.num_carveouts - 1], 100 << 10);
  /* 8 warps/block: 48 / 8 = 6 blocks = 100% on sm_86. */
  occprof_launch_result r = ok_on(&l, D("k", 1, 256, 32, 0));
  CHECK_EQ(r.blocks_per_sm, 6);
  CHECK_NEAR(r.theoretical, 1.0);

  /* sm_75 reserves no shared memory, so a kernel without any has no smem limit. */
  CHECK_EQ(occprof_limits_for_arch(7, 5, 40, &l), 0);
  r = ok_on(&l, D("k", 1, 256, 32, 0));
  CHECK_EQ(r.limit_smem, INT_MAX);
  CHECK_EQ(r.blocks_per_sm, 4); /* 32 warps / 8 */

  /* sm_80: 164 KiB, so 100 KiB blocks fit once (sm_90 fits two). */
  CHECK_EQ(occprof_limits_for_arch(8, 0, 108, &l), 0);
  CHECK_EQ(ok_on(&l, D("k", 1, 128, 32, 100 << 10)).limit_smem, 1);

  CHECK_EQ(occprof_limits_for_arch(5, 0, 10, &l), -1);
  CHECK_EQ(occprof_limits_for_arch(9, 0, 132, NULL), -1);
  occprof_device_limits h;
  occprof_limits_h200(&h);
  CHECK_EQ(h.cc_major, 9);
  CHECK_EQ(h.sm_count, 132);
  CHECK_EQ(h.max_cluster_size, 8);
  CHECK_EQ(h.num_gpcs, 0);
}

static void test_create(void) {
  CHECK(occprof_create(-1, &H200) == NULL);
  CHECK(occprof_create(1, NULL) == NULL);
  occprof_device_limits bad = H200;
  bad.sm_count = 0;
  CHECK(occprof_create(1, &bad) == NULL);
  bad = h200_with_gpcs();
  bad.sms_per_gpc[0]--; /* no longer adds up to sm_count */
  CHECK(occprof_create(1, &bad) == NULL);
  bad = H200;
  bad.carveouts[1] = bad.carveouts[2]; /* not ascending */
  CHECK(occprof_create(1, &bad) == NULL);
  bad = H200;
  bad.max_cluster_size_nonportable = 4; /* below the portable limit */
  CHECK(occprof_create(1, &bad) == NULL);

  occprof_t *o = occprof_create(0, NULL);
  CHECK(o != NULL);
  CHECK_EQ(sum(o).num_devices, 0);
  occprof_destroy(o);
}

static void test_weighted_means(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_desc full = D("full", 132 * 8, 256, 32, 0);       /* achieved 1, weight 132 */
  occprof_launch_desc tiny = D("tiny", 1, 256, 32, 0);             /* achieved 1/1056, weight 132 */
  occprof_launch_desc big = D("big", 132 * 8 * 10, 256, 32, 0);    /* achieved 1, weight 1320 */

  occprof_launch(o, 0, &full);
  occprof_launch(o, 0, &tiny);
  occprof_stats s = dev(o, 0);
  CHECK_EQ(s.launches, 2);
  CHECK_EQ(s.blocks, 1057);
  CHECK_NEAR(s.sm_waves, 264);
  CHECK_NEAR(s.achieved, (1.0 + 1.0 / 1056) / 2);
  CHECK_NEAR(s.theoretical, 1.0);
  CHECK_NEAR(s.achieved_min, 1.0 / 1056);
  CHECK_NEAR(s.achieved_max, 1.0);

  occprof_launch(o, 0, &big);
  s = dev(o, 0);
  CHECK_NEAR(s.sm_waves, 1584);
  CHECK_NEAR(s.achieved, (132.0 + 132.0 / 1056 + 1320.0) / 1584);
  CHECK_EQ(s.limiters[OCCPROF_LIMIT_WARPS], 3);

  /* Theoretical is weighted too: 4 blocks/SM -> 50%, one wave of 528 blocks. */
  occprof_launch_desc half = D("half", 528, 256, 64, 0);
  occprof_launch(o, 0, &half);
  s = dev(o, 0);
  CHECK_NEAR(s.theoretical, (1584.0 * 1 + 132.0 * 0.5) / 1716);
  CHECK_EQ(s.limiters[OCCPROF_LIMIT_REGISTERS], 1);
  CHECK_EQ(s.exact, 4);

  occprof_summary t = sum(o);
  CHECK_EQ(t.total.launches, 4);
  CHECK_NEAR(t.total.achieved, s.achieved);
  CHECK_EQ(t.num_kernels, 4);
  CHECK(!t.incomplete);
  occprof_destroy(o);
}

static void test_exact_counts(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_desc known = D("a", 1, 256, 32, 0);
  occprof_launch_desc no_regs = D("b", 1, 256, OCCPROF_UNKNOWN, 0);
  occprof_launch_desc no_max_dyn = D("c", 1, 256, 32, 0);
  no_max_dyn.func.max_dynamic_smem = OCCPROF_UNKNOWN; /* validation only: still exact */
  occprof_launch(o, 0, &known);
  occprof_launch(o, 0, &no_regs);
  occprof_launch(o, 0, &no_max_dyn);

  occprof_stats s = sum(o).total;
  CHECK_EQ(s.exact, 2);
  CHECK_EQ(s.missing[OCCPROF_IN_REGISTERS], 1);
  CHECK_EQ(s.missing[OCCPROF_IN_MAX_DYNAMIC_SMEM], 1);
  CHECK_EQ(s.missing[OCCPROF_IN_STATIC_SMEM], 0);

  occprof_kernel_stats k;
  CHECK_EQ(occprof_get_kernel_stats(o, 1, &k), 0);
  CHECK_EQ(k.stats.exact, 0);

  char *text = capture(occprof_write_text, o);
  CHECK(strstr(text, "inputs complete for 2 of 3 launches") != NULL);
  CHECK(strstr(text, "missing inputs (upper bounds), launches: registers (1)\n") != NULL);
  CHECK(strstr(text, "unchecked limits, launches: max_dynamic_smem (1)\n") != NULL);
  free(text);
  char *json = capture(occprof_write_json, o);
  CHECK(strstr(json, "\"exact_launches\": 2, \"missing_inputs\": {\"registers\": 1, "
                     "\"static_smem\": 0,") != NULL);
  free(json);
  occprof_destroy(o);
}

static void test_devices_and_kernels(void) {
  occprof_device_limits lim[2] = {H200, H200};
  lim[1].sm_count = 66; /* a smaller part */
  occprof_t *o = occprof_create(2, lim);

  occprof_launch_desc a = D("gemm", 132 * 8, 256, 32, 0);
  occprof_launch(o, 0, &a); /* 1 full wave on device 0 */
  occprof_launch(o, 1, &a); /* exactly 2 full waves on device 1 */
  CHECK_NEAR(dev(o, 0).achieved, 1.0);
  CHECK_NEAR(dev(o, 1).achieved, 1.0);
  CHECK_NEAR(dev(o, 1).sm_waves, 132);

  occprof_launch_desc anon = D(NULL, 1, 32, 0, 0);
  occprof_launch(o, 1, &anon);
  occprof_launch(o, 1, &anon);

  occprof_summary s = sum(o);
  CHECK_EQ(s.num_kernels, 2);
  CHECK_EQ(s.total.launches, 4);

  occprof_kernel_stats k;
  CHECK_EQ(occprof_get_kernel_stats(o, 0, &k), 0);
  CHECK(strcmp(k.name, "gemm") == 0);
  CHECK_EQ(k.stats.launches, 2);
  CHECK_NEAR(k.stats.sm_waves, 264);
  CHECK_EQ(occprof_get_kernel_stats(o, 1, &k), 0);
  CHECK(strcmp(k.name, "(unnamed)") == 0);
  CHECK_EQ(k.stats.limiters[OCCPROF_LIMIT_BLOCKS], 2);
  CHECK_EQ(occprof_get_kernel_stats(o, 2, &k), -1);
  CHECK_EQ(occprof_get_kernel_stats(o, -1, &k), -1);

  occprof_stats unused;
  CHECK_EQ(occprof_get_device_stats(o, 2, &unused), -1);
  CHECK_EQ(occprof_get_device_stats(o, -1, &unused), -1);
  occprof_destroy(o);
}

static void test_kernel_table_overflow(void) {
  occprof_t *o = occprof_create(1, &H200);
  for (int i = 0; i < 1100; i++) {
    char name[32];
    snprintf(name, sizeof name, "kernel_%d", i);
    occprof_launch_desc l = D(name, 1, 256, 32, 0);
    occprof_launch(o, 0, &l);
    occprof_launch(o, 0, &l);
  }
  occprof_summary s = sum(o);
  CHECK_EQ(s.num_kernels, 1024);
  CHECK_EQ(s.untracked_launches, 2 * 76);
  CHECK_EQ(s.total.launches, 2200);
  CHECK_EQ(dev(o, 0).launches, 2200);
  occprof_kernel_stats k;
  CHECK_EQ(occprof_get_kernel_stats(o, 1023, &k), 0);
  CHECK(strcmp(k.name, "kernel_1023") == 0);
  CHECK_EQ(k.stats.launches, 2);
  CHECK(!s.incomplete); /* device totals are still exact */
  occprof_destroy(o);
}

static void test_anomalies(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_launch_desc good = D("k", 1, 256, 32, 0);
  occprof_launch_desc bad = D("k", 1, 2048, 32, 0);
  occprof_launch(o, 1, &good);
  occprof_launch(o, -1, &good);
  occprof_launch(o, 0, NULL);
  occprof_launch(o, 0, &bad);
  occprof_summary s = sum(o);
  CHECK_EQ(s.invalid_args, 4);
  CHECK_EQ(s.total.launches, 0);
  CHECK_EQ(s.num_kernels, 0);
  CHECK(!s.incomplete);
  occprof_destroy(o);

  occprof_device_limits small = H200;
  small.regs_per_sm = 4096;
  o = occprof_create(1, &small);
  occprof_launch(o, 0, &good);
  CHECK_EQ(sum(o).unschedulable, 1);
  CHECK_EQ(sum(o).total.launches, 0);
  occprof_destroy(o);
}

static void test_incomplete(void) {
  occprof_t *o = occprof_create(1, &H200);
  occprof_mark_incomplete(o, "cuLaunchKernel");
  occprof_mark_incomplete(o, "cudaGraphLaunch");
  occprof_mark_incomplete(o, "cuLaunchKernel");
  occprof_mark_incomplete(o, NULL);
  CHECK(sum(o).incomplete);

  char *json = capture(occprof_write_json, o);
  CHECK(strstr(json, "\"complete\": false") != NULL);
  CHECK(strstr(json, "{\"reason\": \"cuLaunchKernel\", \"count\": 2}") != NULL);
  CHECK(strstr(json, "{\"reason\": \"(unspecified)\", \"count\": 1}") != NULL);
  free(json);

  char *text = capture(occprof_write_text, o);
  CHECK(strstr(text, "INCOMPLETE") != NULL);
  CHECK(strstr(text, "incomplete: cuLaunchKernel (x2)") != NULL);
  free(text);

  for (int i = 0; i < 40; i++) {
    char reason[32];
    snprintf(reason, sizeof reason, "reason-%d", i);
    occprof_mark_incomplete(o, reason);
  }
  json = capture(occprof_write_json, o);
  CHECK(strstr(json, "\"incomplete_reasons_dropped\": 11") != NULL); /* 32 - 3 used = 29 stored */
  free(json);
  occprof_destroy(o);
}

static void test_reports(void) {
  occprof_device_limits lim[2] = {H200, h200_with_gpcs()};
  occprof_t *o = occprof_create(2, lim);
  occprof_launch_desc small = D("small \"quoted\"\n", 1, 256, 32, 0);
  occprof_launch_desc big = D("big", 132 * 8 * 4, 256, 32, 0);
  occprof_launch(o, 0, &small);
  occprof_launch(o, 0, &big);

  char *json = capture(occprof_write_json, o);
  CHECK(strstr(json, "\"format_version\": 2,") != NULL);
  CHECK(strstr(json, "\"complete\": true") != NULL);
  CHECK(strstr(json, "{\"device\": 0, \"compute_capability\": \"9.0\", \"sm_count\": 132, "
                     "\"max_warps_per_sm\": 64, \"gpc_layout_known\": false, "
                     "\"launches\": 2, \"blocks\": 4225, \"sm_waves\": 660,") != NULL);
  /* Device 1 had no launches: occupancy fields are null, not 0. */
  CHECK(strstr(json, "{\"device\": 1, \"compute_capability\": \"9.0\", \"sm_count\": 132, "
                     "\"max_warps_per_sm\": 64, \"gpc_layout_known\": true, "
                     "\"launches\": 0, \"blocks\": 0, \"sm_waves\": 0, "
                     "\"achieved_occupancy\": null,") != NULL);
  /* Kernels are listed by SM-time, largest first. */
  const char *pb = strstr(json, "{\"name\": \"big\"");
  const char *ps = strstr(json, "{\"name\": \"small \\\"quoted\\\"\\u000a\"");
  CHECK(pb && ps && pb < ps);
  CHECK(strstr(json, "\"limiters\": {\"warps\": 2, \"registers\": 0, \"shared_memory\": 0, "
                     "\"blocks\": 0, \"barriers\": 0, \"cluster\": 0}") != NULL);
  free(json);

  char *text = capture(occprof_write_text, o);
  CHECK(strstr(text, "occprof: 2 devices, 2 launches,") != NULL);
  CHECK(strstr(text, "inputs complete for 2 of 2 launches") != NULL);
  CHECK(strstr(text, "kernels by SM-time (top 2 of 2):") != NULL);
  CHECK(strstr(text, "missing inputs") == NULL);
  CHECK(strstr(text, "anomalies: none") != NULL);
  free(text);
  occprof_destroy(o);

  o = occprof_create(0, NULL);
  json = capture(occprof_write_json, o);
  CHECK(strstr(json, "\"devices\": [],") != NULL);
  CHECK(strstr(json, "\"kernels\": [],") != NULL);
  CHECK(strstr(json, "\"achieved_occupancy\": null") != NULL);
  free(json);
  text = capture(occprof_write_text, o);
  CHECK(strstr(text, "occprof: 0 devices, 0 launches, achieved -, theoretical -") != NULL);
  free(text);
  occprof_destroy(o);
}

enum { THREADS = 8, PER_THREAD = 20000 };

struct worker_arg {
  occprof_t *o;
  int t;
};

static void *worker(void *arg) {
  struct worker_arg *a = arg;
  char name[16];
  snprintf(name, sizeof name, "k%d", a->t % 4);
  occprof_launch_desc l = D(name, 132 * 8, 256, 32, 0);
  for (int i = 0; i < PER_THREAD; i++) occprof_launch(a->o, a->t % 2, &l);
  return NULL;
}

static void test_threads(void) {
  occprof_device_limits lim[2] = {H200, H200};
  occprof_t *o = occprof_create(2, lim);
  pthread_t th[THREADS];
  struct worker_arg args[THREADS];
  for (int t = 0; t < THREADS; t++) {
    args[t] = (struct worker_arg){o, t};
    pthread_create(&th[t], NULL, worker, &args[t]);
  }
  for (int t = 0; t < THREADS; t++) pthread_join(th[t], NULL);

  occprof_summary s = sum(o);
  CHECK_EQ(s.total.launches, THREADS * PER_THREAD);
  CHECK_EQ(s.num_kernels, 4);
  CHECK_EQ(dev(o, 0).launches, THREADS / 2 * PER_THREAD);
  CHECK_NEAR(s.total.sm_waves, 132.0 * THREADS * PER_THREAD);
  CHECK_NEAR(s.total.achieved, 1.0);
  for (int i = 0; i < 4; i++) {
    occprof_kernel_stats k;
    CHECK_EQ(occprof_get_kernel_stats(o, i, &k), 0);
    CHECK_EQ(k.stats.launches, THREADS / 4 * PER_THREAD);
  }
  occprof_destroy(o);
}

static void test_null_profiler(void) {
  occprof_launch_desc l = D("k", 1, 256, 32, 0);
  occprof_launch(NULL, 0, &l);
  occprof_mark_incomplete(NULL, "x");
  occprof_destroy(NULL);
  occprof_limits_h200(NULL);
  occprof_launch_desc_init(NULL);
  occprof_summary s;
  occprof_get_summary(NULL, &s);
  CHECK_EQ(s.num_devices, 0);
  occprof_stats d;
  CHECK_EQ(occprof_get_device_stats(NULL, 0, &d), -1);
  occprof_kernel_stats k;
  CHECK_EQ(occprof_get_kernel_stats(NULL, 0, &k), -1);
  CHECK_EQ(occprof_write_json(NULL, stdout), -1);
  CHECK_EQ(occprof_write_text(NULL, stdout), -1);
}

/* Writes a sample report to `path` (checked by `make test` with a JSON parser)
 * and prints the text version. */
static void write_example(const char *path) {
  occprof_device_limits lim[3] = {H200, H200, h200_with_gpcs()};
  occprof_t *o = occprof_create(3, lim);

  occprof_launch_desc gemm = D("void gemm_kernel<float, 128, 128>(float const*, float const*, float*)",
                               132 * 4 * 50, 256, 64, 64 << 10);
  occprof_launch_desc add = D("void elementwise_add<float>(float const*, float const*, float*, int)",
                              4096, 256, 16, 0);
  add.func.num_barriers = 0;
  occprof_launch_desc attn = D("flash_attention_fwd", 264, 128, 128, 100 << 10);
  attn.cluster[0] = 2;
  attn.func.num_barriers = 2;
  occprof_launch_desc softmax = D("softmax_kernel", 2000, 128, 40, 4096);
  softmax.func.cache_config = OCCPROF_CACHE_PREFER_L1; /* costs it most of its occupancy */
  occprof_launch_desc norm = D("layer_norm_kernel", 10, 1024, 32, 0);
  occprof_launch_desc today; /* what fakecuda can describe today: shape only */
  occprof_launch_desc_init(&today);
  today.grid[0] = 64;
  today.block[0] = 32;
  occprof_launch_desc launches[] = {gemm, add, attn, softmax, norm, today};

  for (int rep = 0; rep < 2; rep++)
    for (size_t i = 0; i < sizeof launches / sizeof *launches; i++)
      occprof_launch(o, (int)(i % 3), &launches[i]);
  occprof_mark_incomplete(o, "cudaGraphLaunch");
  occprof_launch_desc bad = D("bad", 1, 2048, 32, 0);
  occprof_launch(o, 0, &bad);

  FILE *f = fopen(path, "w");
  if (!f) {
    perror(path);
    failures++;
  } else {
    CHECK_EQ(occprof_write_json(o, f), 0);
    fclose(f);
  }
  printf("--- example text report ---\n");
  CHECK_EQ(occprof_write_text(o, stdout), 0);
  printf("---------------------------\n");
  occprof_destroy(o);
}

int main(int argc, char **argv) {
  occprof_limits_h200(&H200);
  test_basic_limits();
  test_carveout();
  test_barriers();
  test_clusters();
  test_validation();
  test_unknown_inputs();
  test_arch_presets();
  test_create();
  test_weighted_means();
  test_exact_counts();
  test_devices_and_kernels();
  test_kernel_table_overflow();
  test_anomalies();
  test_incomplete();
  test_reports();
  test_threads();
  test_null_profiler();
  if (argc > 1) write_example(argv[1]);

  printf("%d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
