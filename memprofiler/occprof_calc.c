#include "occprof_calc.h"

#include <string.h>

#define MAX_BARRIERS_PER_BLOCK 16
#define MAX_CLUSTER_DIM 1024 /* far above any real limit; keeps products from overflowing */

#define BIT(input) (1u << (input))

static const char *const limiter_names[OCCPROF_NUM_LIMITERS] = {
    "warps", "registers", "shared_memory", "blocks", "barriers"};

static const char *const input_names[OCCPROF_NUM_INPUTS] = {
    "registers", "static_smem", "barriers", "carveout",
    "max_threads_per_block", "max_dynamic_smem", "cluster_portability"};

const char *occprof_input_name(occprof_input input) {
  return (int)input >= 0 && input < OCCPROF_NUM_INPUTS ? input_names[input] : NULL;
}

const char *occprof_limiter_name(occprof_limiter limiter) {
  return (int)limiter >= 0 && limiter < OCCPROF_NUM_LIMITERS ? limiter_names[limiter] : NULL;
}

/* ---- device limits ---- */

struct arch {
  int major, minor;
  int warps_per_sm, blocks_per_sm;
  int smem_kib, optin_kib;
  size_t reserved, alloc_unit;
  int num_carveouts;
  short carveout_kib[OCCPROF_MAX_CARVEOUTS];
  int cluster, cluster_nonportable;
};

/* From the CUDA C++ Programming Guide's compute capability tables. */
static const struct arch arches[] = {
    {7, 0, 64, 32, 96, 96, 0, 256, 6, {0, 8, 16, 32, 64, 96}, 0, 0},
    {7, 5, 32, 16, 64, 64, 0, 256, 2, {32, 64}, 0, 0},
    {8, 0, 64, 32, 164, 163, 1024, 128, 8, {0, 8, 16, 32, 64, 100, 132, 164}, 0, 0},
    {8, 6, 48, 16, 100, 99, 1024, 128, 6, {0, 8, 16, 32, 64, 100}, 0, 0},
    {8, 7, 48, 16, 164, 163, 1024, 128, 8, {0, 8, 16, 32, 64, 100, 132, 164}, 0, 0},
    {8, 9, 48, 24, 100, 99, 1024, 128, 6, {0, 8, 16, 32, 64, 100}, 0, 0},
    {9, 0, 64, 32, 228, 227, 1024, 128, 10, {0, 8, 16, 32, 64, 100, 132, 164, 196, 228}, 8, 16},
};

int occprof_limits_for_arch(int cc_major, int cc_minor, int sm_count, occprof_device_limits *out) {
  if (!out) return -1;
  for (size_t i = 0; i < sizeof arches / sizeof *arches; i++) {
    const struct arch *a = &arches[i];
    if (a->major != cc_major || a->minor != cc_minor) continue;
    memset(out, 0, sizeof *out);
    out->cc_major = cc_major;
    out->cc_minor = cc_minor;
    out->sm_count = sm_count;
    out->warp_size = 32;
    out->max_threads_per_block = 1024;
    out->max_block_dim[0] = 1024;
    out->max_block_dim[1] = 1024;
    out->max_block_dim[2] = 64;
    out->max_grid_dim[0] = 2147483647u;
    out->max_grid_dim[1] = 65535;
    out->max_grid_dim[2] = 65535;
    out->max_warps_per_sm = a->warps_per_sm;
    out->max_blocks_per_sm = a->blocks_per_sm;
    out->regs_per_sm = 65536;
    out->max_regs_per_block = 65536;
    out->max_regs_per_thread = 255;
    out->reg_alloc_unit = 256;
    out->reg_partitions = 4;
    out->smem_per_sm = (size_t)a->smem_kib << 10;
    out->smem_per_block_optin = (size_t)a->optin_kib << 10;
    out->reserved_smem_per_block = a->reserved;
    out->smem_alloc_unit = a->alloc_unit;
    out->num_carveouts = a->num_carveouts;
    for (int j = 0; j < a->num_carveouts; j++) out->carveouts[j] = (size_t)a->carveout_kib[j] << 10;
    out->max_cluster_size = a->cluster;
    out->max_cluster_size_nonportable = a->cluster_nonportable;
    return 0;
  }
  return -1;
}

void occprof_limits_h200(occprof_device_limits *out) { occprof_limits_for_arch(9, 0, 132, out); }

int occprof_limits_valid(const occprof_device_limits *l) {
  if (!l) return 0;
  if (!(l->sm_count > 0 && l->warp_size > 0 && l->max_threads_per_block > 0 &&
        l->max_warps_per_sm > 0 && l->max_blocks_per_sm > 0 && l->regs_per_sm > 0 &&
        l->max_regs_per_block > 0 && l->max_regs_per_thread > 0 && l->reg_alloc_unit > 0 &&
        l->reg_partitions > 0 && l->smem_per_sm > 0 && l->smem_alloc_unit > 0 &&
        l->num_carveouts >= 0 && l->num_carveouts <= OCCPROF_MAX_CARVEOUTS &&
        l->max_cluster_size >= 0 && l->max_cluster_size_nonportable >= l->max_cluster_size))
    return 0;
  for (int i = 0; i < 3; i++)
    if (!l->max_block_dim[i] || !l->max_grid_dim[i]) return 0;
  for (int i = 0; i < l->num_carveouts; i++)
    if (l->carveouts[i] > l->smem_per_sm || (i && l->carveouts[i] <= l->carveouts[i - 1]))
      return 0;
  return 1;
}

/* ---- launch configuration ---- */

void occprof_launch_config_init(occprof_launch_config *c) {
  if (!c) return;
  memset(c, 0, sizeof *c);
  for (int i = 0; i < 3; i++) c->grid[i] = c->block[i] = c->cluster[i] = 1;
  c->func = (occprof_func_attrs){
      .regs_per_thread = OCCPROF_UNKNOWN,
      .static_smem = OCCPROF_UNKNOWN,
      .max_threads_per_block = OCCPROF_UNKNOWN,
      .num_barriers = OCCPROF_UNKNOWN,
      .max_dynamic_smem = OCCPROF_UNKNOWN,
      .carveout = OCCPROF_UNKNOWN,
      .cache_config = OCCPROF_UNKNOWN,
      .non_portable_cluster = OCCPROF_UNKNOWN,
  };
}

/* ---- calculation ---- */

static uint64_t round_up(uint64_t x, uint64_t unit) { return (x + unit - 1) / unit * unit; }

static int clamp_int(uint64_t x) { return x > INT_MAX ? INT_MAX : (int)x; }

/* The smallest supported carveout of at least `bytes`, or the largest one. */
static size_t carveout_at_least(const occprof_device_limits *lim, uint64_t bytes) {
  for (int i = 0; i < lim->num_carveouts; i++)
    if (lim->carveouts[i] >= bytes) return lim->carveouts[i];
  return lim->smem_per_sm;
}

/* Shared memory per SM the driver would configure for this kernel, following
 * cuda_occupancy.h: the preferred carveout, grown to fit one block if needed. */
static size_t pick_carveout(const occprof_device_limits *lim, int preference, uint64_t smem_block) {
  uint64_t preferred = preference == OCCPROF_CARVEOUT_DEFAULT
                           ? lim->smem_per_sm
                           : (uint64_t)preference * lim->smem_per_sm / 100;
  size_t c = carveout_at_least(lim, preferred);
  return c >= smem_block ? c : carveout_at_least(lim, smem_block);
}

int occprof_compute(const occprof_device_limits *lim, const occprof_launch_config *l,
                    occprof_launch_result *out) {
  if (!lim || !l || !out || !occprof_limits_valid(lim)) return OCCPROF_INVALID;
  const occprof_func_attrs *fa = &l->func;
  occprof_launch_result r;
  memset(&r, 0, sizeof r);

  /* ---- launch shape ---- */
  uint64_t threads = 1, blocks = 1;
  for (int i = 0; i < 3; i++) {
    if (!l->block[i] || l->block[i] > lim->max_block_dim[i] || !l->grid[i] ||
        l->grid[i] > lim->max_grid_dim[i])
      return OCCPROF_INVALID;
    threads *= l->block[i];
    blocks *= l->grid[i];
  }
  if (threads > (uint64_t)lim->max_threads_per_block) return OCCPROF_INVALID;
  if (fa->max_threads_per_block == OCCPROF_UNKNOWN)
    r.missing |= BIT(OCCPROF_IN_MAX_THREADS);
  else if (fa->max_threads_per_block <= 0 || threads > (uint64_t)fa->max_threads_per_block)
    return OCCPROF_INVALID;

  /* ---- clusters: only checked for validity; they don't change per-SM occupancy ---- */
  uint64_t cluster = 1;
  if (l->cluster[0] || l->cluster[1] || l->cluster[2]) {
    for (int i = 0; i < 3; i++) {
      if (!l->cluster[i] || l->cluster[i] > MAX_CLUSTER_DIM || l->grid[i] % l->cluster[i])
        return OCCPROF_INVALID;
      cluster *= l->cluster[i];
    }
  }
  if (cluster > 1) {
    int max = lim->max_cluster_size;
    if (fa->non_portable_cluster == OCCPROF_UNKNOWN) {
      r.missing |= BIT(OCCPROF_IN_CLUSTER_PORTABILITY);
      max = lim->max_cluster_size_nonportable;
    } else if (fa->non_portable_cluster == 1) {
      max = lim->max_cluster_size_nonportable;
    } else if (fa->non_portable_cluster != 0) {
      return OCCPROF_INVALID;
    }
    if (max < 2 || cluster > (uint64_t)max) return OCCPROF_INVALID;
  }

  /* ---- registers ---- */
  int regs = fa->regs_per_thread;
  if (regs == OCCPROF_UNKNOWN) {
    r.missing |= BIT(OCCPROF_IN_REGISTERS);
    regs = 0;
  } else if (regs < 0 || regs > lim->max_regs_per_thread) {
    return OCCPROF_INVALID;
  }

  /* ---- shared memory ---- */
  uint64_t static_smem = 0;
  if (fa->static_smem == OCCPROF_UNKNOWN)
    r.missing |= BIT(OCCPROF_IN_STATIC_SMEM);
  else if (fa->static_smem < 0)
    return OCCPROF_INVALID;
  else
    static_smem = (uint64_t)fa->static_smem;
  if (fa->max_dynamic_smem == OCCPROF_UNKNOWN)
    r.missing |= BIT(OCCPROF_IN_MAX_DYNAMIC_SMEM);
  else if (fa->max_dynamic_smem < 0 || l->dynamic_smem > (size_t)fa->max_dynamic_smem)
    return OCCPROF_INVALID;
  if (l->dynamic_smem > lim->smem_per_block_optin ||
      static_smem + l->dynamic_smem > lim->smem_per_block_optin)
    return OCCPROF_INVALID;

  int preference = fa->carveout;
  if (preference == OCCPROF_UNKNOWN) {
    r.missing |= BIT(OCCPROF_IN_CARVEOUT);
    preference = OCCPROF_CARVEOUT_DEFAULT;
  } else if (preference < OCCPROF_CARVEOUT_DEFAULT || preference > 100) {
    return OCCPROF_INVALID;
  } else if (preference == OCCPROF_CARVEOUT_DEFAULT) {
    /* The explicit carveout takes precedence; without one, the cache config maps to one. */
    switch (fa->cache_config) {
    case OCCPROF_UNKNOWN: r.missing |= BIT(OCCPROF_IN_CARVEOUT); break;
    case OCCPROF_CACHE_PREFER_NONE: break;
    case OCCPROF_CACHE_PREFER_SHARED: preference = 100; break;
    case OCCPROF_CACHE_PREFER_L1: preference = 0; break;
    case OCCPROF_CACHE_PREFER_EQUAL: preference = 50; break;
    default: return OCCPROF_INVALID;
    }
  }

  /* ---- barriers ---- */
  int barriers = 1;
  if (fa->num_barriers == OCCPROF_UNKNOWN)
    r.missing |= BIT(OCCPROF_IN_BARRIERS);
  else if (fa->num_barriers < 0 || fa->num_barriers > MAX_BARRIERS_PER_BLOCK)
    return OCCPROF_INVALID;
  else
    barriers = fa->num_barriers;

  /* ---- blocks per SM ---- */
  int wpb = (int)((threads + (uint64_t)lim->warp_size - 1) / (uint64_t)lim->warp_size);
  r.warps_per_block = wpb;
  r.limit_warps = lim->max_warps_per_sm / wpb;
  r.limit_blocks = lim->max_blocks_per_sm;

  /* Registers are allocated per warp in reg_alloc_unit multiples, from one
   * sub-partition's share of the file. The hardware's per-block check assumes
   * the block's warps are spread evenly over all partitions. */
  if (regs == 0) {
    r.limit_regs = INT_MAX;
  } else {
    uint64_t per_warp = round_up((uint64_t)regs * (uint64_t)lim->warp_size,
                                 (uint64_t)lim->reg_alloc_unit);
    uint64_t per_block = per_warp * (uint64_t)wpb;
    uint64_t assumed = per_warp * round_up((uint64_t)wpb, (uint64_t)lim->reg_partitions);
    if (per_block > (uint64_t)lim->max_regs_per_block ||
        assumed > (uint64_t)lim->max_regs_per_block)
      return OCCPROF_INVALID; /* cudaErrorLaunchOutOfResources */
    uint64_t warps_per_partition =
        (uint64_t)lim->regs_per_sm / (uint64_t)lim->reg_partitions / per_warp;
    r.limit_regs = clamp_int(warps_per_partition * (uint64_t)lim->reg_partitions / (uint64_t)wpb);
  }

  uint64_t smem_block = round_up(static_smem + l->dynamic_smem + lim->reserved_smem_per_block,
                                 lim->smem_alloc_unit);
  r.smem_per_block = (size_t)smem_block;
  r.smem_carveout = pick_carveout(lim, preference, smem_block);
  r.limit_smem = smem_block == 0 ? INT_MAX : clamp_int(r.smem_carveout / smem_block);

  /* Each SM has 2 barriers per block slot (cuda_occupancy.h). */
  r.limit_barriers = barriers == 0 ? INT_MAX : 2 * lim->max_blocks_per_sm / barriers;

  const int limits[OCCPROF_NUM_LIMITERS] = {r.limit_warps, r.limit_regs, r.limit_smem,
                                            r.limit_blocks, r.limit_barriers};
  r.limiter = OCCPROF_LIMIT_WARPS;
  for (int i = 1; i < OCCPROF_NUM_LIMITERS; i++)
    if (limits[i] < limits[r.limiter]) r.limiter = (occprof_limiter)i;
  r.blocks_per_sm = limits[r.limiter];
  if (r.blocks_per_sm == 0) return OCCPROF_UNSCHEDULABLE;

  if (l->cooperative && blocks > (uint64_t)r.blocks_per_sm * (uint64_t)lim->sm_count)
    return OCCPROF_INVALID; /* cudaErrorCooperativeLaunchTooLarge */

  r.warps_per_sm = r.blocks_per_sm * wpb;
  r.theoretical = (double)r.warps_per_sm / lim->max_warps_per_sm;
  *out = r;
  return OCCPROF_OK;
}
