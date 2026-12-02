#define _POSIX_C_SOURCE 200809L
#include "occprof.h"

#include <inttypes.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#define MAX_REASONS 32
#define MAX_KERNELS 1024
#define KTAB_CAP 2048 /* power of two, >= 2 * MAX_KERNELS */
#define TEXT_TOP_KERNELS 20
#define TEXT_NAME_WIDTH 80
#define MAX_BARRIERS_PER_BLOCK 16
#define MAX_CLUSTER_DIM 1024 /* far above any real limit; keeps products from overflowing */

#define BIT(input) (1u << (input))
#define OCCUPANCY_INPUTS ((1u << OCCPROF_NUM_OCCUPANCY_INPUTS) - 1)

/* Running sums for one device, one kernel, or the whole run. Means are
 * sum_x / sum_w, where w is the launch's sm_waves. */
struct acc {
  uint64_t launches, blocks;
  double sum_w, sum_achieved_w, sum_theoretical_w;
  double achieved_min, achieved_max;
  uint64_t limiters[OCCPROF_NUM_LIMITERS];
  uint64_t exact;
  uint64_t missing[OCCPROF_NUM_INPUTS];
};

struct kernel {
  char *name;
  uint64_t hash;
  struct acc acc;
};

struct reason {
  char *text;
  uint64_t count;
};

struct occprof {
  pthread_mutex_t lock;
  int num_devices;
  occprof_device_limits *limits;
  struct acc *devices;
  struct acc total;

  /* kernels in first-seen order; ktab maps a name hash slot to index + 1 (0 = empty) */
  struct kernel *kernels;
  int n_kernels, kernels_cap;
  int ktab[KTAB_CAP];
  uint64_t untracked_launches;

  uint64_t invalid_args, unschedulable, internal_errors;

  struct reason reasons[MAX_REASONS];
  int n_reasons;
  uint64_t reasons_dropped;
};

static const char *const limiter_names[OCCPROF_NUM_LIMITERS] = {
    "warps", "registers", "shared_memory", "blocks", "barriers", "cluster"};

static const char *const input_names[OCCPROF_NUM_INPUTS] = {
    "registers",          "static_smem",      "barriers",
    "carveout",           "gpc_layout",       "max_threads_per_block",
    "max_dynamic_smem",   "cluster_portability"};

/* Queries take a const profiler but still need its lock. */
static pthread_mutex_t *lock_of(const occprof_t *o) { return (pthread_mutex_t *)&o->lock; }

static int valid_device(const struct occprof *o, int device) {
  return device >= 0 && device < o->num_devices;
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

static int valid_limits(const occprof_device_limits *l) {
  if (!(l->sm_count > 0 && l->warp_size > 0 && l->max_threads_per_block > 0 &&
        l->max_warps_per_sm > 0 && l->max_blocks_per_sm > 0 && l->regs_per_sm > 0 &&
        l->max_regs_per_block > 0 && l->max_regs_per_thread > 0 && l->reg_alloc_unit > 0 &&
        l->reg_partitions > 0 && l->smem_per_sm > 0 && l->smem_alloc_unit > 0 &&
        l->num_carveouts >= 0 && l->num_carveouts <= OCCPROF_MAX_CARVEOUTS &&
        l->max_cluster_size >= 0 && l->max_cluster_size_nonportable >= l->max_cluster_size &&
        l->num_gpcs >= 0 && l->num_gpcs <= OCCPROF_MAX_GPCS))
    return 0;
  for (int i = 0; i < 3; i++)
    if (!l->max_block_dim[i] || !l->max_grid_dim[i]) return 0;
  for (int i = 0; i < l->num_carveouts; i++)
    if (l->carveouts[i] > l->smem_per_sm || (i && l->carveouts[i] <= l->carveouts[i - 1]))
      return 0;
  long long sms = 0;
  for (int i = 0; i < l->num_gpcs; i++) {
    if (l->sms_per_gpc[i] <= 0) return 0;
    sms += l->sms_per_gpc[i];
  }
  return l->num_gpcs == 0 || sms == l->sm_count;
}

/* ---- per-launch model ---- */

void occprof_launch_desc_init(occprof_launch_desc *d) {
  if (!d) return;
  memset(d, 0, sizeof *d);
  for (int i = 0; i < 3; i++) d->grid[i] = d->block[i] = d->cluster[i] = 1;
  d->func = (occprof_func_attrs){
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

int occprof_compute(const occprof_device_limits *lim, const occprof_launch_desc *l,
                    occprof_launch_result *out) {
  if (!lim || !l || !out || !valid_limits(lim)) return OCCPROF_INVALID;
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

  /* ---- clusters ---- */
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
  r.cluster_size = (int)cluster;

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

  const int limits[] = {r.limit_warps, r.limit_regs, r.limit_smem, r.limit_blocks,
                        r.limit_barriers};
  r.limiter = OCCPROF_LIMIT_WARPS;
  for (int i = 1; i < (int)(sizeof limits / sizeof *limits); i++)
    if (limits[i] < limits[r.limiter]) r.limiter = (occprof_limiter)i;
  r.blocks_per_sm = limits[r.limiter];
  if (r.blocks_per_sm == 0) return OCCPROF_UNSCHEDULABLE;

  /* ---- resident blocks on the GPU ---- */
  uint64_t per_sm = (uint64_t)r.blocks_per_sm;
  uint64_t capacity = per_sm * (uint64_t)lim->sm_count;
  if (cluster > 1) {
    /* A cluster's blocks must all be resident in one GPC at once. */
    if (lim->num_gpcs == 0) {
      r.missing |= BIT(OCCPROF_IN_GPC_LAYOUT);
      r.max_clusters = capacity / cluster;
    } else {
      for (int g = 0; g < lim->num_gpcs; g++)
        r.max_clusters += (uint64_t)lim->sms_per_gpc[g] * per_sm / cluster;
    }
    if (r.max_clusters == 0) return OCCPROF_UNSCHEDULABLE;
    r.active_blocks = r.max_clusters * cluster;
    if (r.active_blocks < capacity) r.limiter = OCCPROF_LIMIT_CLUSTER;
  } else {
    r.active_blocks = capacity;
  }
  if (l->cooperative && blocks > r.active_blocks)
    return OCCPROF_INVALID; /* cudaErrorCooperativeLaunchTooLarge */

  /* ---- occupancy ---- */
  r.waves = blocks / r.active_blocks + (blocks % r.active_blocks != 0);
  r.sm_waves = r.waves * (uint64_t)lim->sm_count;
  double sm_warps = (double)lim->sm_count * lim->max_warps_per_sm;
  r.theoretical = (double)r.active_blocks * wpb / sm_warps;
  r.achieved = (double)blocks * wpb / ((double)r.waves * sm_warps);
  *out = r;
  return OCCPROF_OK;
}

/* ---- accumulators ---- */

static void acc_add(struct acc *a, uint64_t blocks, const occprof_launch_result *r) {
  double w = (double)r->sm_waves;
  if (a->launches == 0 || r->achieved < a->achieved_min) a->achieved_min = r->achieved;
  if (a->launches == 0 || r->achieved > a->achieved_max) a->achieved_max = r->achieved;
  a->launches++;
  a->blocks += blocks;
  a->sum_w += w;
  a->sum_achieved_w += r->achieved * w;
  a->sum_theoretical_w += r->theoretical * w;
  a->limiters[r->limiter]++;
  if (!(r->missing & OCCUPANCY_INPUTS)) a->exact++;
  for (int i = 0; i < OCCPROF_NUM_INPUTS; i++)
    if (r->missing & BIT(i)) a->missing[i]++;
}

static occprof_stats acc_stats(const struct acc *a) {
  occprof_stats s;
  memset(&s, 0, sizeof s);
  s.launches = a->launches;
  s.blocks = a->blocks;
  s.sm_waves = a->sum_w;
  if (a->sum_w > 0) {
    s.achieved = a->sum_achieved_w / a->sum_w;
    s.theoretical = a->sum_theoretical_w / a->sum_w;
  }
  s.achieved_min = a->achieved_min;
  s.achieved_max = a->achieved_max;
  memcpy(s.limiters, a->limiters, sizeof s.limiters);
  s.exact = a->exact;
  memcpy(s.missing, a->missing, sizeof s.missing);
  return s;
}

/* The limiter that capped the most launches; ties go to the lower enum value. */
static occprof_limiter main_limiter(const occprof_stats *s) {
  int best = 0;
  for (int i = 1; i < OCCPROF_NUM_LIMITERS; i++)
    if (s->limiters[i] > s->limiters[best]) best = i;
  return (occprof_limiter)best;
}

/* ---- kernel table: fixed-size open addressing, linear probing, no deletion ---- */

static uint64_t fnv1a(const char *s) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for (; *s; s++) h = (h ^ (unsigned char)*s) * 0x100000001b3ULL;
  return h;
}

/* Returns the kernel's accumulator, adding the kernel if there is room, or
 * NULL if the table is full or the profiler ran out of memory. */
static struct acc *kernel_acc(struct occprof *o, const char *name) {
  uint64_t h = fnv1a(name);
  size_t i = (size_t)h & (KTAB_CAP - 1);
  for (; o->ktab[i]; i = (i + 1) & (KTAB_CAP - 1)) {
    struct kernel *k = &o->kernels[o->ktab[i] - 1];
    if (k->hash == h && strcmp(k->name, name) == 0) return &k->acc;
  }
  if (o->n_kernels == MAX_KERNELS) return NULL;
  if (o->n_kernels == o->kernels_cap) {
    int cap = o->kernels_cap ? 2 * o->kernels_cap : 64;
    struct kernel *k = realloc(o->kernels, (size_t)cap * sizeof *k);
    if (!k) {
      o->internal_errors++;
      return NULL;
    }
    o->kernels = k;
    o->kernels_cap = cap;
  }
  char *copy = strdup(name);
  if (!copy) {
    o->internal_errors++;
    return NULL;
  }
  struct kernel *k = &o->kernels[o->n_kernels];
  memset(k, 0, sizeof *k);
  k->name = copy;
  k->hash = h;
  o->ktab[i] = ++o->n_kernels;
  return &k->acc;
}

/* ---- lifecycle ---- */

occprof_t *occprof_create(int num_devices, const occprof_device_limits *limits) {
  if (num_devices < 0 || (num_devices > 0 && !limits)) return NULL;
  for (int i = 0; i < num_devices; i++)
    if (!valid_limits(&limits[i])) return NULL;
  struct occprof *o = calloc(1, sizeof *o);
  if (!o) return NULL;
  size_t n = num_devices ? (size_t)num_devices : 1;
  o->num_devices = num_devices;
  o->limits = calloc(n, sizeof *o->limits);
  o->devices = calloc(n, sizeof *o->devices);
  if (!o->limits || !o->devices || pthread_mutex_init(&o->lock, NULL) != 0) {
    free(o->limits);
    free(o->devices);
    free(o);
    return NULL;
  }
  if (num_devices) memcpy(o->limits, limits, (size_t)num_devices * sizeof *limits);
  return o;
}

void occprof_destroy(occprof_t *o) {
  if (!o) return;
  for (int i = 0; i < o->n_reasons; i++) free(o->reasons[i].text);
  for (int i = 0; i < o->n_kernels; i++) free(o->kernels[i].name);
  pthread_mutex_destroy(&o->lock);
  free(o->kernels);
  free(o->limits);
  free(o->devices);
  free(o);
}

/* ---- events ---- */

void occprof_launch(occprof_t *o, int device, const occprof_launch_desc *l) {
  if (!o) return;
  pthread_mutex_lock(&o->lock);
  occprof_launch_result r;
  int rc = !l || !valid_device(o, device) ? OCCPROF_INVALID
                                          : occprof_compute(&o->limits[device], l, &r);
  if (rc == OCCPROF_INVALID) {
    o->invalid_args++;
  } else if (rc == OCCPROF_UNSCHEDULABLE) {
    o->unschedulable++;
  } else {
    uint64_t blocks = (uint64_t)l->grid[0] * l->grid[1] * l->grid[2];
    acc_add(&o->devices[device], blocks, &r);
    acc_add(&o->total, blocks, &r);
    struct acc *k = kernel_acc(o, l->kernel ? l->kernel : "(unnamed)");
    if (k)
      acc_add(k, blocks, &r);
    else
      o->untracked_launches++;
  }
  pthread_mutex_unlock(&o->lock);
}

void occprof_mark_incomplete(occprof_t *o, const char *reason) {
  if (!o) return;
  if (!reason) reason = "(unspecified)";
  pthread_mutex_lock(&o->lock);
  int i = 0;
  while (i < o->n_reasons && strcmp(o->reasons[i].text, reason) != 0) i++;
  if (i < o->n_reasons) {
    o->reasons[i].count++;
  } else if (o->n_reasons == MAX_REASONS) {
    o->reasons_dropped++;
  } else {
    char *text = strdup(reason);
    if (text)
      o->reasons[o->n_reasons++] = (struct reason){text, 1};
    else
      o->internal_errors++;
  }
  pthread_mutex_unlock(&o->lock);
}

/* ---- queries ---- */

static int incomplete_locked(const struct occprof *o) {
  return o->n_reasons > 0 || o->reasons_dropped > 0 || o->internal_errors > 0;
}

static void summary_locked(const struct occprof *o, occprof_summary *s) {
  *s = (occprof_summary){
      .num_devices = o->num_devices,
      .total = acc_stats(&o->total),
      .num_kernels = o->n_kernels,
      .untracked_launches = o->untracked_launches,
      .invalid_args = o->invalid_args,
      .unschedulable = o->unschedulable,
      .internal_errors = o->internal_errors,
      .incomplete = incomplete_locked(o),
  };
}

int occprof_get_device_stats(const occprof_t *o, int device, occprof_stats *out) {
  if (!o || !out || !valid_device(o, device)) return -1;
  pthread_mutex_lock(lock_of(o));
  *out = acc_stats(&o->devices[device]);
  pthread_mutex_unlock(lock_of(o));
  return 0;
}

int occprof_get_kernel_stats(const occprof_t *o, int index, occprof_kernel_stats *out) {
  if (!o || !out) return -1;
  pthread_mutex_lock(lock_of(o));
  int ok = index >= 0 && index < o->n_kernels;
  if (ok) {
    out->name = o->kernels[index].name;
    out->stats = acc_stats(&o->kernels[index].acc);
  }
  pthread_mutex_unlock(lock_of(o));
  return ok ? 0 : -1;
}

void occprof_get_summary(const occprof_t *o, occprof_summary *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!o) return;
  pthread_mutex_lock(lock_of(o));
  summary_locked(o, out);
  pthread_mutex_unlock(lock_of(o));
}

/* ---- reports ---- */

/* Kernel indices ordered by SM-time, largest first. Returns NULL (callers then
 * use first-seen order) when there are no kernels or on out of memory. */
static const struct occprof *sort_ctx;
static pthread_mutex_t sort_lock = PTHREAD_MUTEX_INITIALIZER;

static int by_sm_waves_desc(const void *a, const void *b) {
  double wa = sort_ctx->kernels[*(const int *)a].acc.sum_w;
  double wb = sort_ctx->kernels[*(const int *)b].acc.sum_w;
  if (wa != wb) return wa < wb ? 1 : -1;
  return *(const int *)a - *(const int *)b;
}

static int *kernel_order(const struct occprof *o) {
  if (!o->n_kernels) return NULL;
  int *idx = malloc((size_t)o->n_kernels * sizeof *idx);
  if (!idx) return NULL;
  for (int i = 0; i < o->n_kernels; i++) idx[i] = i;
  pthread_mutex_lock(&sort_lock); /* qsort has no context argument in C11 */
  sort_ctx = o;
  qsort(idx, (size_t)o->n_kernels, sizeof *idx, by_sm_waves_desc);
  pthread_mutex_unlock(&sort_lock);
  return idx;
}

static void json_string(FILE *f, const char *s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\')
      fprintf(f, "\\%c", c);
    else if (c < 0x20)
      fprintf(f, "\\u%04x", c);
    else
      fputc(c, f);
  }
  fputc('"', f);
}

static void json_fraction(FILE *f, const char *key, double v, int present) {
  if (present)
    fprintf(f, "\"%s\": %.6f", key, v);
  else
    fprintf(f, "\"%s\": null", key);
}

/* Writes the stats fields (no braces) shared by total, device and kernel objects. */
static void json_stats(FILE *f, const occprof_stats *s) {
  int any = s->launches > 0;
  fprintf(f, "\"launches\": %" PRIu64 ", \"blocks\": %" PRIu64 ", \"sm_waves\": %.0f, ",
          s->launches, s->blocks, s->sm_waves);
  json_fraction(f, "achieved_occupancy", s->achieved, any);
  fputs(", ", f);
  json_fraction(f, "theoretical_occupancy", s->theoretical, any);
  fputs(", ", f);
  json_fraction(f, "achieved_min", s->achieved_min, any);
  fputs(", ", f);
  json_fraction(f, "achieved_max", s->achieved_max, any);
  fputs(", \"limiters\": {", f);
  for (int i = 0; i < OCCPROF_NUM_LIMITERS; i++)
    fprintf(f, "%s\"%s\": %" PRIu64, i ? ", " : "", limiter_names[i], s->limiters[i]);
  fprintf(f, "}, \"exact_launches\": %" PRIu64 ", \"missing_inputs\": {", s->exact);
  for (int i = 0; i < OCCPROF_NUM_INPUTS; i++)
    fprintf(f, "%s\"%s\": %" PRIu64, i ? ", " : "", input_names[i], s->missing[i]);
  fputc('}', f);
}

int occprof_write_json(const occprof_t *o, FILE *f) {
  if (!o || !f) return -1;
  pthread_mutex_lock(lock_of(o));
  occprof_summary s;
  summary_locked(o, &s);
  int *order = kernel_order(o);

  fprintf(f, "{\n");
  fprintf(f, "  \"format_version\": 2,\n");
  fprintf(f, "  \"complete\": %s,\n", s.incomplete ? "false" : "true");
  fprintf(f, "  \"num_devices\": %d,\n", s.num_devices);
  fprintf(f, "  \"total\": {");
  json_stats(f, &s.total);
  fprintf(f, "},\n");

  fprintf(f, "  \"devices\": [");
  for (int i = 0; i < o->num_devices; i++) {
    const occprof_device_limits *lim = &o->limits[i];
    occprof_stats d = acc_stats(&o->devices[i]);
    fprintf(f,
            "%s\n    {\"device\": %d, \"compute_capability\": \"%d.%d\", \"sm_count\": %d, "
            "\"max_warps_per_sm\": %d, \"gpc_layout_known\": %s, ",
            i ? "," : "", i, lim->cc_major, lim->cc_minor, lim->sm_count, lim->max_warps_per_sm,
            lim->num_gpcs ? "true" : "false");
    json_stats(f, &d);
    fputc('}', f);
  }
  fprintf(f, "%s],\n", o->num_devices ? "\n  " : "");

  fprintf(f, "  \"kernels\": [");
  for (int j = 0; j < o->n_kernels; j++) {
    const struct kernel *k = &o->kernels[order ? order[j] : j];
    occprof_stats ks = acc_stats(&k->acc);
    fprintf(f, "%s\n    {\"name\": ", j ? "," : "");
    json_string(f, k->name);
    fputs(", ", f);
    json_stats(f, &ks);
    fputc('}', f);
  }
  fprintf(f, "%s],\n", o->n_kernels ? "\n  " : "");
  fprintf(f, "  \"untracked_kernel_launches\": %" PRIu64 ",\n", s.untracked_launches);

  fprintf(f, "  \"incomplete_reasons\": [");
  for (int i = 0; i < o->n_reasons; i++) {
    fprintf(f, "%s\n    {\"reason\": ", i ? "," : "");
    json_string(f, o->reasons[i].text);
    fprintf(f, ", \"count\": %" PRIu64 "}", o->reasons[i].count);
  }
  fprintf(f, "%s],\n", o->n_reasons ? "\n  " : "");
  fprintf(f, "  \"incomplete_reasons_dropped\": %" PRIu64 ",\n", o->reasons_dropped);

  fprintf(f,
          "  \"anomalies\": {\"invalid_args\": %" PRIu64 ", \"unschedulable_launches\": %" PRIu64
          ", \"internal_errors\": %" PRIu64 "}\n",
          s.invalid_args, s.unschedulable, s.internal_errors);
  fprintf(f, "}\n");

  free(order);
  pthread_mutex_unlock(lock_of(o));
  return ferror(f) ? -1 : 0;
}

static const char *fmt_pct(char *buf, size_t len, double v, int present) {
  if (present)
    snprintf(buf, len, "%.1f%%", 100 * v);
  else
    snprintf(buf, len, "-");
  return buf;
}

/* Prints "<label>: name (n), ..." for inputs in [from, to) that any launch was missing. */
static void text_missing(FILE *f, const occprof_stats *s, const char *label, int from, int to) {
  int any = 0;
  for (int i = from; i < to; i++) {
    if (!s->missing[i]) continue;
    fprintf(f, "%s%s (%" PRIu64 ")", any ? ", " : label, input_names[i], s->missing[i]);
    any = 1;
  }
  if (any) fputc('\n', f);
}

int occprof_write_text(const occprof_t *o, FILE *f) {
  if (!o || !f) return -1;
  pthread_mutex_lock(lock_of(o));
  occprof_summary s;
  summary_locked(o, &s);
  int *order = kernel_order(o);
  char a[16], b[16], c[16], d[16];
  int any = s.total.launches > 0;

  fprintf(f, "occprof: %d device%s, %" PRIu64 " launch%s, achieved %s, theoretical %s%s\n",
          s.num_devices, s.num_devices == 1 ? "" : "s", s.total.launches,
          s.total.launches == 1 ? "" : "es", fmt_pct(a, sizeof a, s.total.achieved, any),
          fmt_pct(b, sizeof b, s.total.theoretical, any),
          s.incomplete ? "  [INCOMPLETE: some launches not seen]" : "");
  fprintf(f, "  (modeled; means weighted by SM-time; inputs complete for %" PRIu64 " of %" PRIu64
             " launches, the rest are upper bounds)\n",
          s.total.exact, s.total.launches);

  if (o->num_devices > 0)
    fprintf(f, "  %6s  %4s  %9s  %14s  %8s  %11s  %7s  %7s  %s\n", "device", "cc", "launches",
            "blocks", "achieved", "theoretical", "min", "max",
            "limited by warps/regs/smem/blocks/barriers/cluster");
  for (int i = 0; i < o->num_devices; i++) {
    occprof_stats st = acc_stats(&o->devices[i]);
    int has = st.launches > 0;
    char cc[16];
    snprintf(cc, sizeof cc, "%d.%d", o->limits[i].cc_major, o->limits[i].cc_minor);
    fprintf(f, "  %6d  %4s  %9" PRIu64 "  %14" PRIu64 "  %8s  %11s  %7s  %7s  ", i, cc,
            st.launches, st.blocks, fmt_pct(a, sizeof a, st.achieved, has),
            fmt_pct(b, sizeof b, st.theoretical, has), fmt_pct(c, sizeof c, st.achieved_min, has),
            fmt_pct(d, sizeof d, st.achieved_max, has));
    if (has) {
      for (int j = 0; j < OCCPROF_NUM_LIMITERS; j++)
        fprintf(f, "%s%" PRIu64, j ? "/" : "", st.limiters[j]);
      fputc('\n', f);
    } else {
      fprintf(f, "-\n");
    }
  }

  if (o->n_kernels > 0) {
    int shown = o->n_kernels < TEXT_TOP_KERNELS ? o->n_kernels : TEXT_TOP_KERNELS;
    fprintf(f, "  kernels by SM-time (top %d of %d):\n", shown, o->n_kernels);
    fprintf(f, "    %8s  %9s  %8s  %11s  %5s  %-13s  %s\n", "sm-time", "launches", "achieved",
            "theoretical", "exact", "limiter", "name");
    for (int j = 0; j < shown; j++) {
      const struct kernel *k = &o->kernels[order ? order[j] : j];
      occprof_stats ks = acc_stats(&k->acc);
      double share = s.total.sm_waves > 0 ? ks.sm_waves / s.total.sm_waves : 0;
      int long_name = strlen(k->name) > TEXT_NAME_WIDTH;
      const char *exact = ks.exact == ks.launches ? "yes" : ks.exact ? "some" : "no";
      fprintf(f, "    %8s  %9" PRIu64 "  %8s  %11s  %5s  %-13s  %.*s%s\n",
              fmt_pct(a, sizeof a, share, 1), ks.launches, fmt_pct(b, sizeof b, ks.achieved, 1),
              fmt_pct(c, sizeof c, ks.theoretical, 1), exact, limiter_names[main_limiter(&ks)],
              long_name ? TEXT_NAME_WIDTH - 3 : TEXT_NAME_WIDTH, k->name, long_name ? "..." : "");
    }
  }
  if (s.untracked_launches)
    fprintf(f, "  %" PRIu64 " launches of kernels beyond the first %d names are not broken out\n",
            s.untracked_launches, MAX_KERNELS);
  text_missing(f, &s.total, "  missing inputs (upper bounds), launches: ", 0,
               OCCPROF_NUM_OCCUPANCY_INPUTS);
  text_missing(f, &s.total, "  unchecked limits, launches: ", OCCPROF_NUM_OCCUPANCY_INPUTS,
               OCCPROF_NUM_INPUTS);

  for (int i = 0; i < o->n_reasons; i++)
    fprintf(f, "  incomplete: %s (x%" PRIu64 ")\n", o->reasons[i].text, o->reasons[i].count);
  if (o->reasons_dropped)
    fprintf(f, "  incomplete: %" PRIu64 " more reasons not recorded\n", o->reasons_dropped);
  if (s.internal_errors)
    fprintf(f, "  incomplete: profiler ran out of memory %" PRIu64 " times\n", s.internal_errors);

  if (s.invalid_args || s.unschedulable)
    fprintf(f, "  anomalies: %" PRIu64 " invalid args, %" PRIu64 " unschedulable launches\n",
            s.invalid_args, s.unschedulable);
  else
    fprintf(f, "  anomalies: none\n");

  free(order);
  pthread_mutex_unlock(lock_of(o));
  return ferror(f) ? -1 : 0;
}
