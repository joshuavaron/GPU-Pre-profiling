#include "occprof_calc.h"

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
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
static occprof_launch_config D(unsigned blocks, unsigned threads, int regs, size_t dynamic_smem) {
  occprof_launch_config d;
  occprof_launch_config_init(&d);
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

static occprof_launch_result ok_on(const occprof_device_limits *lim, occprof_launch_config l) {
  occprof_launch_result r;
  memset(&r, 0, sizeof r);
  CHECK_EQ(occprof_compute(lim, &l, &r), OCCPROF_OK);
  return r;
}

static occprof_launch_result ok(occprof_launch_config l) { return ok_on(&H200, l); }

static int rc_on(const occprof_device_limits *lim, occprof_launch_config l) {
  occprof_launch_result r;
  return occprof_compute(lim, &l, &r);
}

static int rc(occprof_launch_config l) { return rc_on(&H200, l); }

/* Hand-computed against H200 limits: 132 SMs, 64 warps/SM, 32 blocks/SM,
 * 64K registers in 4 partitions, 228 KiB shared memory/SM, 1 KiB reserved per
 * block, 128 B shared memory granularity. */
static void test_basic_limits(void) {
  /* 256 threads = 8 warps. 32 regs -> 1024 regs/warp -> 16 warps/partition -> 64
   * warps -> 8 blocks, tying the warp limit (64 / 8 = 8); the tie goes to warps. */
  occprof_launch_result r = ok(D(132 * 8, 256, 32, 0));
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
  CHECK_EQ(r.warps_per_sm, 64);
  CHECK_EQ(r.missing, 0);
  CHECK_NEAR(r.theoretical, 1.0);

  /* Per-SM occupancy doesn't depend on grid size. */
  CHECK_NEAR(ok(D(1, 256, 32, 0)).theoretical, 1.0);
  CHECK_NEAR(ok(D(132 * 8 + 1, 256, 32, 0)).theoretical, 1.0);

  /* 64 regs -> 2048 regs/warp -> 8 warps/partition -> 32 warps -> 4 blocks. */
  r = ok(D(1, 256, 64, 0));
  CHECK_EQ(r.limit_regs, 4);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_REGISTERS);
  CHECK_EQ(r.warps_per_sm, 32);
  CHECK_NEAR(r.theoretical, 0.5);

  /* 56 regs -> 1792 regs/warp -> 9 warps/partition -> 36 warps, but only 4
   * whole 8-warp blocks fit: no better than 64 regs. 48 regs -> 10 -> 5 blocks. */
  CHECK_EQ(ok(D(1, 256, 56, 0)).blocks_per_sm, 4);
  CHECK_NEAR(ok(D(1, 256, 48, 0)).theoretical, 40.0 / 64);

  /* 40 regs -> 1280 regs/warp -> 12 warps/partition (16384 / 1280 = 12.8) -> 48 warps. */
  CHECK_EQ(ok(D(1, 128, 40, 0)).limit_regs, 12);

  /* 255 regs -> 8192 regs/warp: one 8-warp block uses the whole register file. */
  r = ok(D(1, 256, 255, 0));
  CHECK_EQ(r.limit_regs, 1);
  CHECK_NEAR(r.theoretical, 8.0 / 64);

  /* 224 regs -> 7168 regs/warp. 8 warps fit (57344); 9 warps fit the per-block
   * total (64512), but the hardware check rounds 9 warps up to 12 (86016). */
  CHECK_EQ(ok(D(1, 256, 224, 0)).limit_regs, 1);
  CHECK_EQ(rc(D(1, 288, 224, 0)), OCCPROF_INVALID);

  /* 1 warp per block: block slots (32) run out before warp slots (64). A
   * kernel using 0 registers has no register limit. */
  r = ok(D(1, 32, 0, 0));
  CHECK_EQ(r.limit_regs, INT_MAX);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_BLOCKS);
  CHECK_NEAR(r.theoretical, 0.5);

  /* 33 threads still occupy 2 warps; 2-D blocks count all threads. */
  CHECK_EQ(ok(D(1, 33, 32, 0)).warps_per_block, 2);
  occprof_launch_config d2 = D(1, 16, 32, 0);
  d2.block[1] = 16;
  CHECK_EQ(ok(d2).warps_per_block, 8);

  /* 100 KiB + 1 KiB reserved = 103424 B/block -> 2 blocks in 228 KiB. */
  r = ok(D(1, 128, 32, 100 << 10));
  CHECK_EQ(r.limit_smem, 2);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_SHARED_MEM);
  CHECK_NEAR(r.theoretical, 2.0 * 4 / 64);

  /* Static and dynamic shared memory add up. */
  occprof_launch_config s = D(1, 128, 32, 50 << 10);
  s.func.static_smem = 50 << 10;
  CHECK_EQ(ok(s).limit_smem, 2);

  /* Shared memory rounds up to 128 B: 1 + 1024 -> 1152 B -> 202 blocks. */
  CHECK_EQ(ok(D(1, 32, 32, 1)).limit_smem, 233472 / 1152);

  /* The largest opt-in allocation fits exactly once. */
  CHECK_EQ(ok(D(1, 32, 32, 227 << 10)).limit_smem, 1);
}

static void test_carveout(void) {
  /* Prefer max L1 (carveout 0): even 1 KiB of reserved shared memory needs a
   * carveout, which grows to the smallest config that fits: 8 KiB -> 8 blocks. */
  occprof_launch_config d = D(1, 32, 32, 0);
  d.func.carveout = 0;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.smem_carveout, 8 << 10);
  CHECK_EQ(r.limit_smem, 8);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_SHARED_MEM);
  CHECK_NEAR(r.theoretical, 8.0 / 64);

  /* cudaFuncCachePreferL1 maps to the same preference when there's no carveout. */
  d = D(1, 32, 32, 0);
  d.func.cache_config = OCCPROF_CACHE_PREFER_L1;
  CHECK_EQ(ok(d).limit_smem, 8);
  /* An explicit carveout takes precedence over the cache config. */
  d.func.carveout = 100;
  CHECK_EQ(ok(d).limit_smem, 228);

  /* 50% of 228 KiB = 114 KiB, rounded up to the 132 KiB config. 20 KiB + 1 KiB
   * per block -> 6 blocks, versus 10 with the default (full) carveout. */
  d = D(1, 128, 32, 20 << 10);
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
  d = D(1, 128, 32, 100 << 10);
  d.func.carveout = 25;
  r = ok(d);
  CHECK_EQ(r.smem_carveout, 132 << 10);
  CHECK_EQ(r.limit_smem, 1);

  d = D(1, 32, 32, 0);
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
  occprof_launch_config d = D(1, 32, 32, 0);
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
  /* Clusters are checked for validity but don't change per-SM occupancy. */
  occprof_launch_config d = D(216, 1024, 64, 0);
  d.cluster[0] = 6;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.blocks_per_sm, 1);
  CHECK_EQ(r.limiter, OCCPROF_LIMIT_REGISTERS);
  CHECK_EQ(r.missing, 0);
  CHECK_NEAR(r.theoretical, 0.5);

  /* Size 16 needs the non-portable attribute. */
  d = D(128, 1024, 64, 0);
  d.cluster[0] = 16;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.func.non_portable_cluster = 1;
  CHECK_EQ(rc(d), OCCPROF_OK);
  d.func.non_portable_cluster = OCCPROF_UNKNOWN;
  CHECK_EQ(ok(d).missing, MISSING(OCCPROF_IN_CLUSTER_PORTABILITY));
  d.cluster[0] = 32;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.cluster[0] = 16;
  d.func.non_portable_cluster = 2;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Shape errors: grid not divisible, a zero among nonzero dims. */
  d = D(100, 256, 32, 0);
  d.cluster[0] = 6;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d = D(100, 256, 32, 0);
  d.cluster[0] = 2;
  d.cluster[1] = 0;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* {0,0,0} and {1,1,1} both mean no cluster. */
  d = D(100, 256, 32, 0);
  memset(d.cluster, 0, sizeof d.cluster);
  CHECK_EQ(rc(d), OCCPROF_OK);

  /* Clusters on a GPU without cluster support. */
  occprof_device_limits a100;
  CHECK_EQ(occprof_limits_for_arch(8, 0, 108, &a100), 0);
  d = D(100, 256, 32, 0);
  d.cluster[0] = 2;
  CHECK_EQ(rc_on(&a100, d), OCCPROF_INVALID);
}

static void test_validation(void) {
  CHECK_EQ(rc(D(0, 256, 32, 0)), OCCPROF_INVALID);    /* empty grid */
  CHECK_EQ(rc(D(1, 0, 32, 0)), OCCPROF_INVALID);      /* empty block */
  CHECK_EQ(rc(D(1, 1025, 32, 0)), OCCPROF_INVALID);   /* block too large */
  CHECK_EQ(rc(D(1, 256, -1, 0)), OCCPROF_INVALID);    /* negative registers */
  CHECK_EQ(rc(D(1, 256, 256, 0)), OCCPROF_INVALID);   /* > 255 registers per thread */
  CHECK_EQ(rc(D(1, 256, 32, (227 << 10) + 1)), OCCPROF_INVALID); /* > opt-in smem */
  CHECK_EQ(rc(D(1, 1024, 128, 0)), OCCPROF_INVALID);  /* 128 regs x 1024 threads > 64K */

  occprof_launch_config d = D(1, 1, 32, 0);
  d.block[2] = 65; /* z dimension limit is 64 */
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d = D(1, 32, 32, 0);
  d.grid[1] = 65536;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Launch bounds. */
  d = D(1, 1024, 32, 0);
  d.func.max_threads_per_block = 512;
  CHECK_EQ(rc(d), OCCPROF_INVALID);
  d.block[0] = 512;
  CHECK_EQ(rc(d), OCCPROF_OK);

  /* Dynamic shared memory beyond the kernel's opt-in. */
  d = D(1, 32, 32, 49153);
  d.func.max_dynamic_smem = 48 << 10;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Static + dynamic beyond the device's opt-in limit. */
  d = D(1, 32, 32, 30 << 10);
  d.func.static_smem = 200 << 10;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  /* Cooperative launches must fit in one wave. */
  d = D(132 * 8, 256, 32, 0);
  d.cooperative = 1;
  CHECK_EQ(rc(d), OCCPROF_OK);
  d.grid[0]++;
  CHECK_EQ(rc(d), OCCPROF_INVALID);

  occprof_launch_result r;
  d = D(1, 256, 32, 0);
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
  occprof_launch_config d;
  occprof_launch_config_init(&d);
  d.block[0] = 256;
  occprof_launch_result r = ok(d);
  CHECK_EQ(r.missing, MISSING(OCCPROF_IN_REGISTERS) | MISSING(OCCPROF_IN_STATIC_SMEM) |
                          MISSING(OCCPROF_IN_BARRIERS) | MISSING(OCCPROF_IN_CARVEOUT) |
                          MISSING(OCCPROF_IN_MAX_THREADS) | MISSING(OCCPROF_IN_MAX_DYNAMIC_SMEM));
  CHECK_EQ(r.limit_regs, INT_MAX);
  CHECK_NEAR(r.theoretical, 1.0);

  /* An unknown cache config matters only when there's no explicit carveout. */
  d = D(1, 32, 32, 0);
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
  occprof_launch_result r = ok_on(&l, D(1, 256, 32, 0));
  CHECK_EQ(r.blocks_per_sm, 6);
  CHECK_NEAR(r.theoretical, 1.0);

  /* sm_75 reserves no shared memory, so a kernel without any has no smem limit. */
  CHECK_EQ(occprof_limits_for_arch(7, 5, 40, &l), 0);
  r = ok_on(&l, D(1, 256, 32, 0));
  CHECK_EQ(r.limit_smem, INT_MAX);
  CHECK_EQ(r.blocks_per_sm, 4); /* 32 warps / 8 */

  /* sm_80: 164 KiB, so 100 KiB blocks fit once (sm_90 fits two). */
  CHECK_EQ(occprof_limits_for_arch(8, 0, 108, &l), 0);
  CHECK_EQ(ok_on(&l, D(1, 128, 32, 100 << 10)).limit_smem, 1);

  CHECK_EQ(occprof_limits_for_arch(5, 0, 10, &l), -1);
  CHECK_EQ(occprof_limits_for_arch(9, 0, 132, NULL), -1);
  occprof_device_limits h;
  occprof_limits_h200(&h);
  CHECK_EQ(h.cc_major, 9);
  CHECK_EQ(h.sm_count, 132);
  CHECK_EQ(h.max_cluster_size, 8);
}

static void test_limits_valid(void) {
  CHECK(occprof_limits_valid(&H200));
  CHECK(!occprof_limits_valid(NULL));
  occprof_device_limits bad = H200;
  bad.sm_count = 0;
  CHECK(!occprof_limits_valid(&bad));
  bad = H200;
  bad.carveouts[1] = bad.carveouts[2]; /* not ascending */
  CHECK(!occprof_limits_valid(&bad));
  bad = H200;
  bad.carveouts[bad.num_carveouts - 1] = bad.smem_per_sm + 1; /* beyond the SM */
  CHECK(!occprof_limits_valid(&bad));
  bad = H200;
  bad.max_cluster_size_nonportable = 4; /* below the portable limit */
  CHECK(!occprof_limits_valid(&bad));
  bad = H200;
  bad.max_grid_dim[1] = 0;
  CHECK(!occprof_limits_valid(&bad));

  /* compute refuses invalid limits and NULL arguments */
  occprof_launch_config c = D(1, 32, 32, 0);
  occprof_launch_result r;
  CHECK_EQ(rc_on(&bad, c), OCCPROF_INVALID);
  CHECK_EQ(occprof_compute(NULL, &c, &r), OCCPROF_INVALID);
  CHECK_EQ(occprof_compute(&H200, NULL, &r), OCCPROF_INVALID);
  CHECK_EQ(occprof_compute(&H200, &c, NULL), OCCPROF_INVALID);
}

static void test_config_init(void) {
  occprof_launch_config c;
  occprof_launch_config_init(&c);
  for (int i = 0; i < 3; i++) {
    CHECK_EQ(c.grid[i], 1);
    CHECK_EQ(c.block[i], 1);
    CHECK_EQ(c.cluster[i], 1);
  }
  CHECK_EQ(c.dynamic_smem, 0);
  CHECK_EQ(c.cooperative, 0);
  CHECK(c.func.regs_per_thread == OCCPROF_UNKNOWN);
  CHECK(c.func.carveout == OCCPROF_UNKNOWN);
  CHECK(c.func.non_portable_cluster == OCCPROF_UNKNOWN);
  occprof_launch_config_init(NULL); /* no crash */
}

static void test_names(void) {
  CHECK(strcmp(occprof_input_name(OCCPROF_IN_REGISTERS), "registers") == 0);
  CHECK(strcmp(occprof_input_name(OCCPROF_IN_CLUSTER_PORTABILITY), "cluster_portability") == 0);
  CHECK(occprof_input_name(OCCPROF_NUM_INPUTS) == NULL);
  CHECK(occprof_input_name((occprof_input)-1) == NULL);
  CHECK(strcmp(occprof_limiter_name(OCCPROF_LIMIT_SHARED_MEM), "shared_memory") == 0);
  CHECK(strcmp(occprof_limiter_name(OCCPROF_LIMIT_BARRIERS), "barriers") == 0);
  CHECK(occprof_limiter_name(OCCPROF_NUM_LIMITERS) == NULL);
}

int main(void) {
  occprof_limits_h200(&H200);
  test_basic_limits();
  test_carveout();
  test_barriers();
  test_clusters();
  test_validation();
  test_unknown_inputs();
  test_arch_presets();
  test_limits_valid();
  test_config_init();
  test_names();
  printf("test_occprof_calc: %d checks, %d failures\n", checks, failures);
  return failures ? 1 : 0;
}
